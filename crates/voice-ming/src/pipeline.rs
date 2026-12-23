use super::{
    backbone::{Backbone, State},
    wave::{Fragment, Wave},
    *,
};
use voice_models::{
    audio_boundary::{AudioBoundaryAssembler, NoopBoundaryObserver},
    factory::{OutputMode, TtsFactory},
    text_frontend::{split_with_ranges_budget, ChunkBudget},
    PipelineDiagnostics, PipelineExecutionInfo, VoicePipeline,
};
use std::{
    any::Any,
    path::PathBuf,
    sync::{
        atomic::{AtomicU8, Ordering},
        mpsc, Mutex,
    },
    time::Instant,
};
use voice_contract::{SynthesisRequest, ThermalLevel, VoiceInfo};
use voice_hal::{adpf::query_thermal_headroom, ClusterRole, ClusterThreadPool, DeviceProfile};
use voice_nn::{PoolCpuBackend, SplitMix64};
use voice_runtime::{
    stream::{StreamItem, StreamSender, WorkerPermit, STREAM_CHANNEL_CAPACITY},
    thermal::thermal_max_threads,
    *,
};

/// Default Perf-cluster thread cap for one-shot 40-position FP32 prefix prefill and wave/ISTFT.
const MING_LM_MAX_THREADS: usize = 4;
/// Park background workers immediately after each parallel dispatch since the next phase runs
/// on HTP where post-dispatch spinning only inflates Android EAS/schedutil frequency votes.
const MING_NORMAL_SPIN_ITERS: usize = 0;

/// Stage 1 validated `low_balanced` (`PerfHint::Eco`) sweet spot for W8A16 HTP decode while
/// keeping auxiliary subgraphs (`dit`, `feedback`, `prefill`, `wave`) at `base_hint` (`Balanced`).
fn decode_perf_hint(base_hint: PerfHint) -> PerfHint {
    match base_hint {
        PerfHint::Burst => PerfHint::Burst,
        PerfHint::Sustained | PerfHint::Balanced | PerfHint::Eco => PerfHint::Eco,
    }
}

fn parse_bool_flag(raw: Option<&str>) -> Option<bool> {
    let s = raw?.trim().to_ascii_lowercase();
    match s.as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

fn resolve_ming_decode_perf_hint(
    base_hint: PerfHint,
    eco: bool,
    override_raw: Option<&str>,
) -> PerfHint {
    if eco {
        return PerfHint::Eco;
    }
    if let Some(raw) = override_raw {
        match raw.trim().to_ascii_lowercase().as_str() {
            "eco" => return PerfHint::Eco,
            "balanced" => return PerfHint::Balanced,
            "sustained" => return PerfHint::Sustained,
            "burst" => return PerfHint::Burst,
            _ => {}
        }
    }
    decode_perf_hint(base_hint)
}

fn detect_ming_waveform_anomaly(
    frames: usize,
    sample_count: u64,
    peak_abs: f32,
    hard_jumps: u64,
) -> Option<&'static str> {
    if frames >= 12 && peak_abs < 1e-4 {
        return Some("silent_output");
    }
    if sample_count > 0
        && (peak_abs > 4.0 || (hard_jumps >= 64 && hard_jumps.saturating_mul(200) >= sample_count))
    {
        return Some("waveform_explosion");
    }
    None
}

#[derive(Default)]
struct PieceStats {
    frames: usize,
    stopped_by_head: bool,
    used_npu_lm: bool,
    fallback_triggered: bool,
    fallback_reason: Option<String>,
    prefill_ms: f64,
    lm_ms: f64,
    dit_ms: f64,
    wave_ms: f64,
    peak_abs: f32,
    sum_sq: f64,
    sample_count: u64,
    hard_jumps: u64,
    prev_sample: Option<f32>,
}

impl PieceStats {
    fn record_pcm(&mut self, samples: &[f32]) {
        for &s in samples {
            let a = s.abs();
            if a.is_finite() {
                if a > self.peak_abs {
                    self.peak_abs = a;
                }
                self.sum_sq += (s as f64) * (s as f64);
                self.sample_count += 1;
                if let Some(prev) = self.prev_sample {
                    if (s - prev).abs() >= 0.5 {
                        self.hard_jumps += 1;
                    }
                }
                self.prev_sample = Some(s);
            }
        }
    }

    fn merge(&mut self, other: &PieceStats) {
        self.frames += other.frames;
        self.stopped_by_head |= other.stopped_by_head;
        self.used_npu_lm |= other.used_npu_lm;
        self.fallback_triggered |= other.fallback_triggered;
        if self.fallback_reason.is_none() {
            self.fallback_reason = other.fallback_reason.clone();
        }
        self.prefill_ms += other.prefill_ms;
        self.lm_ms += other.lm_ms;
        self.dit_ms += other.dit_ms;
        self.wave_ms += other.wave_ms;
        self.peak_abs = self.peak_abs.max(other.peak_abs);
        self.sum_sq += other.sum_sq;
        self.sample_count += other.sample_count;
        self.hard_jumps += other.hard_jumps;
        self.prev_sample = other.prev_sample;
    }

    fn rms_dbfs(&self) -> f64 {
        if self.sample_count == 0 || self.sum_sq <= 0.0 {
            return -120.0;
        }
        let rms = (self.sum_sq / self.sample_count as f64).sqrt();
        20.0 * rms.max(1e-6).log10()
    }
}

fn is_htp_active_for_state(residency: ResidencyState, healthy: bool) -> bool {
    residency == ResidencyState::Active && healthy
}

fn build_public_self_check_request(
    voices: &[voice_runtime::package::QttsVoiceMeta],
) -> Result<SynthesisRequest, TtsError> {
    let voice = voices
        .first()
        .filter(|v| !v.voice_id.is_empty())
        .ok_or_else(|| {
            TtsError::InvalidModel("Ming self-check requires a built-in voice".into())
        })?;
    Ok(SynthesisRequest {
        text: voice_models::PUBLIC_SELF_CHECK_TEXT.into(),
        voice_id: voice.voice_id.clone(),
        speech_rate: 1.0,
    })
}

self_cell::self_cell!(
    struct CpuWeights {
        owner: Arc<WeightPackage>,
        #[covariant]
        dependent: Backbone,
    }
);

struct ScratchSlot {
    idle: Option<State>,
    leased_bytes: u64,
}

impl ScratchSlot {
    fn new() -> Self {
        Self {
            idle: None,
            leased_bytes: 0,
        }
    }
}

struct Resident {
    step: AcousticStep,
    prefill: prefill::Prefill,
    decode: decode::Decode,
    wave: Arc<Wave>,
    /// Single source of truth for Ming LM NPU shard health (`ming.prefill*` / `ming.dec*`).
    /// Poisoning this falls back cleanly to CPU `Backbone` without touching `dit`/`wave` health.
    lm_health: Arc<AccelBackendHealth>,
    /// Reusable per-stream CPU/NPU scratch & KV state paired with the active leased byte count
    /// under a single mutex so `memory_footprint()` never observes stale pre-growth sizes.
    scratch: Mutex<ScratchSlot>,
}

impl Resident {
    fn open(
        pkg: &WeightPackage,
        backend: &dyn AccelBackend,
        graphs: &Path,
        hint: PerfHint,
    ) -> Result<Self, TtsError> {
        let step = {
            let _phase = observation::enter(observation::Phase::OpenMingDit);
            AcousticStep::open(backend, graphs, pkg.model_fingerprint, hint)?
        };
        let wave = {
            let _phase = observation::enter(observation::Phase::OpenMingWave);
            Arc::new(Wave::open(pkg, backend, graphs, hint)?)
        };
        let lm_health = Arc::new(AccelBackendHealth::new());
        let prefill = {
            let _phase = observation::enter(observation::Phase::OpenMingPrefill);
            prefill::Prefill::open_with_health(
                backend,
                graphs,
                pkg.model_fingerprint,
                hint,
                lm_health.clone(),
            )?
        };
        let decode = {
            let _phase = observation::enter(observation::Phase::OpenMingDecode);
            decode::Decode::open_with_health(
                backend,
                graphs,
                pkg.model_fingerprint,
                decode_perf_hint(hint),
                decode::CAPACITY,
                lm_health.clone(),
            )?
        };
        Ok(Self {
            step,
            prefill,
            decode,
            wave,
            lm_health,
            scratch: Mutex::new(ScratchSlot::new()),
        })
    }

    fn scratch_heap_bytes(&self) -> u64 {
        let guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .idle
            .as_ref()
            .map_or(guard.leased_bytes, State::heap_bytes)
    }

    fn mutate_scratch<R>(&self, state: &mut State, f: impl FnOnce(&mut State) -> R) -> R {
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let out = f(state);
        guard.leased_bytes = state.heap_bytes();
        out
    }

    fn sync_leased_scratch_bytes(&self, state: &State) {
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        guard.leased_bytes = state.heap_bytes();
    }
}

struct ScratchLease<'a> {
    slot: &'a Mutex<ScratchSlot>,
    state: Option<State>,
}

impl<'a> ScratchLease<'a> {
    fn acquire(resident: &'a Resident) -> Self {
        let mut guard = resident.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = guard.idle.take().unwrap_or_default();
        state.reset();
        guard.leased_bytes = state.heap_bytes();
        drop(guard);
        Self {
            slot: &resident.scratch,
            state: Some(state),
        }
    }

    fn state_mut(&mut self) -> &mut State {
        self.state.as_mut().expect("active ScratchLease holds State")
    }
}

impl Drop for ScratchLease<'_> {
    fn drop(&mut self) {
        if let Some(mut state) = self.state.take() {
            state.reset();
            let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            guard.idle = Some(state);
            guard.leased_bytes = 0;
        }
    }
}

pub struct MingPipeline {
    weights: Arc<CpuWeights>,
    backend: PluginAccelBackend,
    graphs: PathBuf,
    profile: DeviceProfile,
    pool: Arc<ClusterThreadPool>,
    thermal: Arc<AtomicU8>,
    hint: PerfHint,
    resident: Mutex<Option<Arc<Resident>>>,
    rate: u32,
}

pub struct MingFactory(pub OutputMode);
impl TtsFactory for MingFactory {
    type Pipeline = MingPipeline;
}
impl ModelFactory for MingFactory {
    fn supports_arch(&self, arch: &str) -> bool {
        arch == "ming_dense"
    }
    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::ExclusiveNpu
    }
    fn load(&self, req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
        let pkg = match &req.package {
            Some(p) => p.clone(),
            None => Arc::new(WeightPackage::open(req.source)?),
        };
        if pkg.metadata.voices.is_empty()
            || pkg.metadata.sample_rate != 44100
            || pkg.metadata.voices.iter().any(|v| v.voice_id.is_empty())
        {
            return Err(TtsError::InvalidModel(
                "Ming dense expects at least one named IP voice and 44100 Hz".into(),
            ));
        }
        let (backend, graphs) = {
            let _phase = observation::enter(observation::Phase::InitPlugin);
            PluginAccelBackend::required_any(
                &req.device.npu,
                &req.config.accel,
                req.cache_dir,
                voice_hal::plugin_abi::DEFAULT_PLUGIN_BACKENDS,
            )?
        };
        let pool = ClusterThreadPool::for_role(
            req.device,
            ClusterRole::PerfSteady,
            Some(MING_LM_MAX_THREADS),
        );
        pool.set_spin_iters(MING_NORMAL_SPIN_ITERS);
        let model = MingPipeline {
            weights: Arc::new(CpuWeights::try_new(pkg, |p| Backbone::load(p))?),
            backend,
            graphs,
            profile: req.device.clone(),
            pool: Arc::new(pool),
            thermal: req.thermal.clone(),
            hint: req.config.accel.initial_perf_hint,
            resident: Mutex::new(None),
            rate: if self.0 == OutputMode::Native {
                44100
            } else {
                voice_contract::AUDIO_SAMPLE_RATE
            },
        };
        model.activate_npu()?;
        Ok(Arc::new(model))
    }
}

impl LoadedModel for MingPipeline {
    fn model_id(&self) -> &str {
        &self.weights.borrow_owner().metadata.model_id
    }
    fn arch(&self) -> &str {
        "ming_dense"
    }
    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::ExclusiveNpu
    }
    fn residency(&self) -> ResidencyState {
        if self
            .resident
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
        {
            ResidencyState::Active
        } else {
            ResidencyState::Parked
        }
    }
    fn memory_footprint(&self) -> MemoryFootprint {
        let resident_heap = self
            .resident
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |r| {
                r.wave.heap_bytes() + r.prefill.cached_prefix_bytes() + r.scratch_heap_bytes()
            });
        MemoryFootprint {
            mmap_bytes: self.weights.borrow_owner().file_size_bytes() as u64,
            cpu_ram_bytes: self.weights.borrow_dependent().heap_bytes() + resident_heap,
            ..Default::default()
        }
    }
    fn park_npu(&self) -> Result<(), TtsError> {
        let mut slot = self.resident.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_some_and(|r| Arc::strong_count(r) > 1) {
            return Err(TtsError::InvalidArgument("Ming stream active".into()));
        }
        slot.take();
        Ok(())
    }
    fn activate_npu(&self) -> Result<(), TtsError> {
        let mut slot = self.resident.lock().unwrap_or_else(|e| e.into_inner());
        if !self.is_healthy() {
            return Err(TtsError::Internal("reload failed Ming backend".into()));
        }
        if slot.is_none() {
            let pkg = self.weights.borrow_owner();
            *slot = Some(Arc::new(Resident::open(
                pkg,
                &self.backend,
                &self.graphs,
                self.hint,
            )?));
        }
        // Clear any stale VoxCPM2 operator inventory so Ming diagnostics never report foreign subgraphs.
        observation::Catalog::default().publish();
        Ok(())
    }
    fn is_healthy(&self) -> bool {
        !self.backend.health().is_poisoned()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

/// Canonical BCP-47 primary language codes natively supported by Ming 3.0 (7 languages; no Thai).
pub const MING_SUPPORTED_LANGUAGES: &[&str] = &["zh", "en", "de", "es", "fr", "ko", "ja"];

impl VoicePipeline for MingPipeline {
    fn pipeline_name(&self) -> &'static str {
        "ming_dense"
    }
    fn output_sample_rate(&self) -> u32 {
        self.rate
    }
    fn supported_languages(&self) -> &'static [&'static str] {
        MING_SUPPORTED_LANGUAGES
    }
    fn list_voices(&self) -> Vec<VoiceInfo> {
        self.weights.borrow_owner().voices()
    }
    fn stream_chunk_budget(&self) -> ChunkBudget {
        READING_BUDGET
    }
    fn diagnostics(&self) -> Option<&dyn PipelineDiagnostics> {
        Some(self)
    }
    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if req.text.trim().is_empty() {
            return Err(TtsError::InvalidArgument("empty input text".into()));
        }
        if !self
            .weights
            .borrow_owner()
            .metadata
            .voices
            .iter()
            .any(|v| v.voice_id == req.voice_id)
        {
            return Err(TtsError::UnknownVoice(req.voice_id));
        }
        let permit = WorkerPermit::acquire_with_cap(&self.thermal, 1)?;
        let resident = self
            .resident
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| TtsError::Internal("parked Ming model".into()))?;
        let weights = self.weights.clone();
        let profile = self.profile.clone();
        let pool = self.pool.clone();
        let thermal_state = self.thermal.clone();
        let base_hint = self.hint;
        let rate = self.rate;
        let (tx, rx) = mpsc::sync_channel(STREAM_CHANNEL_CAPACITY);
        let tx = StreamSender::new(tx, rate)?;
        let budget = tx.budget();
        let token = cancel.clone();
        let started = Instant::now();
        let trace = observation::Observation::default();
        let trace_worker = trace.clone();
        let backend_label = self
            .execution_info()
            .map(|i| i.loc_dit_backend)
            .unwrap_or_else(|| "cpu".into());
        let force_cpu_lm =
            parse_bool_flag(std::env::var("VOICE_MING_CPU_LM").ok().as_deref()).unwrap_or(false);
        let steady_wave = parse_bool_flag(std::env::var("VOICE_MING_STEADY_WAVE").ok().as_deref())
            .unwrap_or(false);
        let decode_perf_override = std::env::var("VOICE_MING_DECODE_PERF").ok();
        let worker = std::thread::Builder::new()
            .name("ming".into())
            .spawn(move || {
                let _permit = permit;
                let _scope = trace_worker.attach();
                let clamped_rate = req.clamped_rate();
                trace_worker.update(|s| {
                    s.setup_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                    s.speed = (clamped_rate * 100.0).round() as u32;
                    s.scaler = (clamped_rate - 1.0).abs() >= 1e-3;
                });
                let mut total_stats = PieceStats::default();
                let mut last_decode_hint = decode_perf_hint(base_hint);
                let mut last_early_wave = !steady_wave;
                let mut first_emit_recorded = false;
                let mut run = || -> Result<(), TtsError> {
                    let cpu = PoolCpuBackend::new(&pool);
                    let mut boundary = AudioBoundaryAssembler::new(44100, rate, clamped_rate);
                    let mut obs = NoopBoundaryObserver;
                    let mut wave_frag = Fragment::new(resident.wave.clone(), base_hint);
                    let lm = weights.borrow_dependent();
                    let mut state_lease = ScratchLease::acquire(&resident);
                    let mut rng = SplitMix64::new(lm.default_seed());
                    for (piece_idx, piece) in
                        split_with_ranges_budget(req.text.trim(), READING_BUDGET)
                            .into_iter()
                            .enumerate()
                    {
                        if token.is_cancelled() {
                            return Err(TtsError::Cancelled);
                        }
                        // Re-probe live OS-allowed cores and thermal/ADPF headroom on every chunk
                        // boundary so both mid-stream heat buildup and thermal recovery (Severe ->
                        // None) are honored using the shared `thermal_max_threads` policy.
                        let mut live_mask = profile.cooperative_mask(true);
                        live_mask.truncate(MING_LM_MAX_THREADS);
                        if !live_mask.is_empty() {
                            pool.update_affinity_mask(&live_mask);
                        }
                        let _ = pool.pin_caller_slot();
                        let live_thermal =
                            ThermalLevel::from(thermal_state.load(Ordering::Acquire));
                        let effective_thermal = if piece_idx == 0 {
                            thermal.max(live_thermal)
                        } else {
                            live_thermal
                        };
                        let headroom = query_thermal_headroom(10);
                        let hot = headroom.is_some_and(|h| h.is_hot());
                        let eco = effective_thermal >= ThermalLevel::Moderate
                            || headroom.is_some_and(|h| h.should_prefer_eco());
                        pool.set_spin_iters(MING_NORMAL_SPIN_ITERS);
                        let thread_cap = thermal_max_threads(effective_thermal, hot)
                            .min(MING_LM_MAX_THREADS)
                            .min(live_mask.len().max(1));
                        let _cap = if thread_cap < MING_LM_MAX_THREADS {
                            Some(pool.scoped_worker_cap(thread_cap))
                        } else {
                            None
                        };
                        let active_hint = if eco { PerfHint::Eco } else { base_hint };
                        let decode_hint = resolve_ming_decode_perf_hint(
                            base_hint,
                            eco,
                            decode_perf_override.as_deref(),
                        );
                        last_decode_hint = decode_hint;
                        let early_wave = piece_idx == 0 && !steady_wave;
                        last_early_wave = early_wave;
                        wave_frag.reset();
                        wave_frag.set_perf_hint(active_hint);
                        wave_frag.set_early_first_window(early_wave);
                        let mut piece_stats = PieceStats::default();
                        let mut emit_bytes = |bytes: Vec<u8>| {
                            if !first_emit_recorded && !bytes.is_empty() {
                                first_emit_recorded = true;
                                trace_worker.update(|s| {
                                    s.first_emit_ms =
                                        Some(started.elapsed().as_secs_f64() * 1000.0);
                                });
                            }
                            tx.send(StreamItem::PcmBytes(bytes), &token)
                        };
                        let mut emit_pcm = |samples_44k: &[f32]| -> Result<(), TtsError> {
                            boundary.push_native(samples_44k, 0.0, &mut obs, &mut emit_bytes)
                        };
                        let mut on_first_frame = || {
                            trace_worker.update(|s| {
                                if s.first_patch_ms.is_none() {
                                    s.first_patch_ms =
                                        Some(started.elapsed().as_secs_f64() * 1000.0);
                                }
                            });
                        };
                        resident.generate_streaming_with_stats(
                            lm,
                            &cpu,
                            state_lease.state_mut(),
                            &mut wave_frag,
                            &req.voice_id,
                            &piece.spoken,
                            &mut rng,
                            active_hint,
                            decode_hint,
                            force_cpu_lm,
                            &token,
                            &mut piece_stats,
                            &mut on_first_frame,
                            &mut emit_pcm,
                        )?;
                        boundary.finish_chunk(
                            piece.break_after,
                            clamped_rate,
                            0.0,
                            &mut obs,
                            &mut emit_bytes,
                        )?;
                        if piece_stats.used_npu_lm {
                            if let Some(anomaly) = detect_ming_waveform_anomaly(
                                piece_stats.frames,
                                piece_stats.sample_count,
                                piece_stats.peak_abs,
                                piece_stats.hard_jumps,
                            ) {
                                resident.lm_health.poison();
                                piece_stats.fallback_triggered = true;
                                piece_stats.fallback_reason = Some(anomaly.into());
                                let peak = piece_stats.peak_abs;
                                let rms = piece_stats.rms_dbfs();
                                let jumps = piece_stats.hard_jumps;
                                let frames = piece_stats.frames;
                                diagnostics::log(|| {
                                    format!(
                                        "stage=ming_anomaly piece={piece_idx} reason={anomaly} frames={frames} peak_abs={peak:.4} rms_dbfs={rms:.1} hard_jumps={jumps} switching_lm_to_cpu=true"
                                    )
                                });
                            }
                        }
                        total_stats.merge(&piece_stats);
                    }
                    Ok(())
                };
                let result = run();
                let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
                let audio_ms = (total_stats.sample_count as f64) * 1000.0 / 44_100.0;
                let rtf = if audio_ms > 0.0 {
                    wall_ms / audio_ms
                } else {
                    0.0
                };
                let ttfa_ms = trace_worker.update(|s| {
                    s.total = Some(wall_ms);
                    s.prefill = total_stats.prefill_ms;
                    s.lm = total_stats.lm_ms;
                    s.dit = total_stats.dit_ms;
                    s.vae = total_stats.wave_ms;
                    s.eos = total_stats.stopped_by_head;
                    s.limit = !total_stats.stopped_by_head && total_stats.frames >= 639;
                    s.first_emit_ms.unwrap_or(-1.0)
                });
                let lm_backend = if force_cpu_lm
                    || resident.lm_health.is_poisoned()
                    || !total_stats.used_npu_lm
                {
                    "cpu"
                } else {
                    "npu"
                };
                let fallback_reason = total_stats.fallback_reason.as_deref().unwrap_or("none");
                diagnostics::log(|| {
                    format!(
                        "stage=ming_stream backend={backend_label} lm_backend={lm_backend} early_wave={last_early_wave} decode_hint={last_decode_hint:?} frames={} eos={} ttfa_ms={ttfa_ms:.1} wall_ms={wall_ms:.1} audio_ms={audio_ms:.1} rtf={rtf:.3} peak_abs={:.4} rms_dbfs={:.1} hard_jumps={} fallback_triggered={} fallback_reason={fallback_reason}",
                        total_stats.frames,
                        total_stats.stopped_by_head,
                        total_stats.peak_abs,
                        total_stats.rms_dbfs(),
                        total_stats.hard_jumps,
                        total_stats.fallback_triggered,
                    )
                });
                let end = match result {
                    Ok(()) => StreamItem::Done,
                    Err(e) => StreamItem::Error(e),
                };
                let _ = tx.send(end, &token);
            })
            .map_err(|e| TtsError::Internal(e.to_string()))?;
        Ok(Box::new(
            WorkerPcmStream::new(rx, cancel, worker, budget).observed(trace),
        ))
    }
}

impl PipelineDiagnostics for MingPipeline {
    fn is_htp_active(&self) -> bool {
        is_htp_active_for_state(self.residency(), self.is_healthy())
    }

    fn execution_info(&self) -> Option<PipelineExecutionInfo> {
        if !self.is_htp_active() {
            return Some(PipelineExecutionInfo {
                execution_profile: "CpuOnly".into(),
                loc_dit_backend: "cpu".into(),
            });
        }
        let target = self.backend.target();
        let tag = target.as_str();
        let backend_label = if let Some(sub) = tag.strip_prefix("qnn:") {
            format!("qnn-htp-{sub}")
        } else {
            tag.replace(':', "-")
        };
        Some(PipelineExecutionInfo {
            execution_profile: format!("HybridAccel({tag})"),
            loc_dit_backend: backend_label,
        })
    }

    fn public_self_check(&self, thermal: ThermalLevel) -> Result<Box<dyn PcmStream>, TtsError> {
        let req = build_public_self_check_request(&self.weights.borrow_owner().metadata.voices)?;
        self.synthesize_stream(req, CancelToken::new(), thermal)
    }
}

impl Resident {
    /// Advance one autoregressive token using the HTP decode shards while `pos < capacity`,
    /// exporting KV once into `state.cache` and falling back to safe sequential CPU decode
    /// only if an ultra-long chunk reaches `decode.capacity()`.
    #[allow(clippy::too_many_arguments)]
    fn step_lm(
        &self,
        lm: &Backbone<'_>,
        cpu: &PoolCpuBackend<'_>,
        state: &mut State,
        x: Hidden,
        on_npu: &mut bool,
        decode_hint: PerfHint,
        token: &CancelToken,
    ) -> Result<Hidden, TtsError> {
        let cap = self.decode.capacity();
        if *on_npu {
            let pos = state.decode.len();
            if pos < cap && !self.lm_health.is_poisoned() {
                match self
                    .decode
                    .step(&mut state.decode, x, pos, decode_hint, token)
                {
                    Ok(hidden) => return Ok(hidden),
                    Err(TtsError::Cancelled) => return Err(TtsError::Cancelled),
                    Err(err) => {
                        self.lm_health.poison();
                        diagnostics::log(|| {
                            format!(
                                "stage=ming_fallback component=decode pos={pos} reason={err}"
                            )
                        });
                    }
                }
            }
            self.mutate_scratch(state, |s| -> Result<(), TtsError> {
                s.decode.export_to_cache(&mut s.cache)?;
                if s.cache.len() < super::backbone::CONTEXT {
                    s.cache.ensure_capacity(s.cache.len() + 1);
                }
                Ok(())
            })?;
            *on_npu = false;
        }
        let next_len = state.cache.len() + 1;
        if next_len <= super::backbone::CONTEXT && next_len > state.cache.capacity() {
            self.mutate_scratch(state, |s| s.cache.ensure_capacity(next_len));
        }
        let hidden = lm.step(cpu, state, x, token)?;
        self.sync_leased_scratch_bytes(state);
        Ok(hidden)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn generate_streaming(
        &self,
        lm: &Backbone<'_>,
        cpu: &PoolCpuBackend<'_>,
        state: &mut State,
        wave_frag: &mut Fragment,
        voice_id: &str,
        text: &str,
        rng: &mut SplitMix64,
        hint: PerfHint,
        decode_hint: PerfHint,
        token: &CancelToken,
        on_pcm: &mut impl FnMut(&[f32]) -> Result<(), TtsError>,
    ) -> Result<(), TtsError> {
        let mut stats = PieceStats::default();
        self.generate_streaming_with_stats(
            lm,
            cpu,
            state,
            wave_frag,
            voice_id,
            text,
            rng,
            hint,
            decode_hint,
            false,
            token,
            &mut stats,
            &mut || {},
            on_pcm,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_streaming_with_stats(
        &self,
        lm: &Backbone<'_>,
        cpu: &PoolCpuBackend<'_>,
        state: &mut State,
        wave_frag: &mut Fragment,
        voice_id: &str,
        text: &str,
        rng: &mut SplitMix64,
        hint: PerfHint,
        decode_hint: PerfHint,
        force_cpu_lm: bool,
        token: &CancelToken,
        stats: &mut PieceStats,
        on_first_frame: &mut impl FnMut(),
        on_pcm: &mut impl FnMut(&[f32]) -> Result<(), TtsError>,
    ) -> Result<(), TtsError> {
        let prompt = lm.prompt_for(voice_id, text)?;
        let cap = self.decode.capacity();
        let use_npu_lm = !force_cpu_lm && !self.lm_health.is_poisoned();
        let t_prefill = Instant::now();
        let mut hidden = if use_npu_lm {
            let need_prefix_batch = !self.prefill.has_cached_prefix(voice_id);
            self.mutate_scratch(state, |s| {
                if need_prefix_batch {
                    s.reserve_batch(prefill::PREFIX_LEN);
                }
                s.reserve_prefill(
                    prefill::PREFIX_LEN,
                    prompt
                        .len()
                        .saturating_sub(prefill::PREFIX_LEN)
                        .min(prefill::WINDOW_LEN),
                );
            });
            match self
                .prefill
                .run(voice_id, &prompt, lm, cpu, state, hint, token)
            {
                Ok(h) => {
                    stats.used_npu_lm = true;
                    h
                }
                Err(TtsError::Cancelled) => return Err(TtsError::Cancelled),
                Err(err) => {
                    self.lm_health.poison();
                    stats.fallback_triggered = true;
                    stats.fallback_reason = Some(err.to_string());
                    diagnostics::log(|| {
                        format!("stage=ming_fallback component=prefill reason={err}")
                    });
                    self.mutate_scratch(state, |s| {
                        s.cache.reset();
                        s.cache.ensure_capacity(prompt.len());
                        s.reserve_batch(prompt.len());
                    });
                    lm.prefill_batch(cpu, state, &prompt, token)?
                }
            }
        } else {
            self.mutate_scratch(state, |s| {
                s.cache.reset();
                s.cache.ensure_capacity(prompt.len());
                s.reserve_batch(prompt.len());
            });
            lm.prefill_batch(cpu, state, &prompt, token)?
        };
        self.sync_leased_scratch_bytes(state);
        let processed = state.cache.len();
        if processed < prompt.len() {
            self.mutate_scratch(state, |s| {
                s.cache.ensure_capacity(prompt.len());
                s.reserve_batch(prompt.len() - processed);
            });
            hidden = lm.prefill_batch(cpu, state, &prompt[processed..], token)?;
            self.sync_leased_scratch_bytes(state);
        }
        stats.prefill_ms += t_prefill.elapsed().as_secs_f64() * 1000.0;
        let prompt_len = state.cache.len();
        let mut on_npu = if !force_cpu_lm
            && !self.lm_health.is_poisoned()
            && prompt_len <= cap
        {
            self.mutate_scratch(state, |s| s.decode.ensure_capacity(cap));
            state.decode.import_from_cache(&state.cache, prompt_len)?;
            self.sync_leased_scratch_bytes(state);
            true
        } else {
            false
        };
        let params = AccelRunParams::new(1, hint.to_abi());
        let mut prev = [0.; 64];
        for i in 0..640 {
            let (cond, stop) = lm.condition(cpu, hidden)?;
            let mut noise = [0.; 64];
            rng.fill_normal_f32(&mut noise);
            let t_dit = Instant::now();
            let z = self
                .step
                .advance_flow_with_params(&cond, &prev, noise, &params, token)?;
            stats.dit_ms += t_dit.elapsed().as_secs_f64() * 1000.0;
            observation::record(|s| s.patch(&z));
            if i == 0 {
                on_first_frame();
            }
            stats.frames += 1;
            let t_wave = Instant::now();
            let ready_pcm = wave_frag.push_frame(z, cpu.pool(), token)?;
            stats.wave_ms += t_wave.elapsed().as_secs_f64() * 1000.0;
            if !ready_pcm.is_empty() {
                stats.record_pcm(&ready_pcm);
                on_pcm(&ready_pcm)?;
            }
            if stop && i > 3 {
                stats.stopped_by_head = true;
                break;
            }
            if i == 639 {
                return Err(TtsError::Internal("Ming stop not reached".into()));
            }
            let t_fb = Instant::now();
            let next = self
                .step
                .advance_feedback_with_params(&z, &params, token)?;
            stats.dit_ms += t_fb.elapsed().as_secs_f64() * 1000.0;
            prev = z;
            let was_on_npu = on_npu;
            let t_lm = Instant::now();
            hidden = self.step_lm(lm, cpu, state, next, &mut on_npu, decode_hint, token)?;
            stats.lm_ms += t_lm.elapsed().as_secs_f64() * 1000.0;
            if was_on_npu && !on_npu && self.lm_health.is_poisoned() {
                stats.fallback_triggered = true;
                if stats.fallback_reason.is_none() {
                    stats.fallback_reason = Some("decode_shard_error".into());
                }
            }
        }
        let t_wave = Instant::now();
        let tail_pcm = wave_frag.finish(cpu.pool(), token)?;
        stats.wave_ms += t_wave.elapsed().as_secs_f64() * 1000.0;
        if !tail_pcm.is_empty() {
            stats.record_pcm(&tail_pcm);
            on_pcm(&tail_pcm)?;
        }
        self.sync_leased_scratch_bytes(state);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_runtime::package::QttsVoiceMeta;

    fn voice(id: &str, name: &str) -> QttsVoiceMeta {
        QttsVoiceMeta {
            voice_id: id.into(),
            display_name: name.into(),
            language_tag: "zh".into(),
            preview_text: "预览".into(),
        }
    }

    #[test]
    fn ming_pipeline_implements_diagnostics_trait() {
        fn assert_diag<T: VoicePipeline + PipelineDiagnostics>(
            _: fn(&T) -> Option<&dyn PipelineDiagnostics>,
        ) {
        }
        assert_diag::<MingPipeline>(<MingPipeline as VoicePipeline>::diagnostics);
    }

    #[test]
    fn htp_active_requires_active_residency_and_healthy_backend() {
        assert!(is_htp_active_for_state(ResidencyState::Active, true));
        assert!(!is_htp_active_for_state(ResidencyState::Active, false));
        assert!(!is_htp_active_for_state(ResidencyState::Parked, true));
        assert!(!is_htp_active_for_state(ResidencyState::Parked, false));
    }

    #[test]
    fn public_self_check_request_uses_fixed_phrase_and_first_voice() {
        let voices = vec![voice("lingxiaorou", "灵小柔"), voice("lingkai", "灵楷")];
        let req = build_public_self_check_request(&voices).expect("valid first voice");
        assert_eq!(req.text, voice_models::PUBLIC_SELF_CHECK_TEXT);
        assert_eq!(req.voice_id, "lingxiaorou");
        assert!((req.speech_rate - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn public_self_check_request_rejects_empty_or_nameless_voices() {
        assert!(matches!(
            build_public_self_check_request(&[]),
            Err(TtsError::InvalidModel(_))
        ));
        assert!(matches!(
            build_public_self_check_request(&[voice("", "空")]),
            Err(TtsError::InvalidModel(_))
        ));
    }

    #[test]
    fn decode_perf_hint_selects_eco_for_default_modes() {
        assert_eq!(decode_perf_hint(PerfHint::Balanced), PerfHint::Eco);
        assert_eq!(decode_perf_hint(PerfHint::Sustained), PerfHint::Eco);
        assert_eq!(decode_perf_hint(PerfHint::Eco), PerfHint::Eco);
        assert_eq!(decode_perf_hint(PerfHint::Burst), PerfHint::Burst);
    }

    struct MockBackend {
        health: Arc<AccelBackendHealth>,
        opened: Mutex<Vec<(String, PerfHint)>>,
    }

    struct DummySubgraph {
        id: String,
        health: Arc<AccelBackendHealth>,
    }

    impl CompiledSubgraph for DummySubgraph {
        fn subgraph_id(&self) -> &str {
            &self.id
        }
        fn backend_name(&self) -> &str {
            "mock"
        }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo {
            unreachable!()
        }
        fn health(&self) -> &Arc<AccelBackendHealth> {
            &self.health
        }
        fn run_raw(
            &self,
            _inputs: &[TensorIn],
            _outputs: &mut [TensorOut],
            _params: &AccelRunParams,
        ) -> Result<(), String> {
            Ok(())
        }
    }

    impl AccelBackend for MockBackend {
        fn backend_id(&self) -> &str {
            "qnn"
        }
        fn target(&self) -> AccelTarget {
            AccelTarget::from_tag("qnn:v79").unwrap()
        }
        fn health(&self) -> &Arc<AccelBackendHealth> {
            &self.health
        }
        fn open_subgraph(
            &self,
            subgraph_id: &str,
            _graph_dir: &Path,
            _model_fp: [u8; 16],
            initial_perf_hint: PerfHint,
        ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.opened
                .lock()
                .unwrap()
                .push((subgraph_id.to_string(), initial_perf_hint));
            Ok(Arc::new(DummySubgraph {
                id: subgraph_id.to_string(),
                health: self.health.clone(),
            }))
        }
    }

    #[test]
    fn canonical_20_graph_open_rejects_partial_manifests_and_tracks_scratch_bytes() {
        let base = std::env::temp_dir().join(format!("ming-open-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let write_manifest = |names: &[String]| {
            let obj = serde_json::json!({ "subgraphs": names });
            std::fs::write(base.join("accel_bundle_manifest.json"), obj.to_string()).unwrap();
        };

        let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
        full.extend((0..6).map(|i| format!("ming.wave{i}")));
        full.extend((0..6).map(|i| format!("ming.prefill{i}")));
        full.extend((0..6).map(|i| format!("ming.dec{i}")));
        assert_eq!(full.len(), 20);

        let backend = MockBackend {
            health: Arc::new(AccelBackendHealth::new()),
            opened: Mutex::default(),
        };

        // Missing prefill shard fails closed.
        let no_prefill: Vec<String> = full
            .iter()
            .filter(|s| *s != "ming.prefill5")
            .cloned()
            .collect();
        write_manifest(&no_prefill);
        assert!(matches!(
            prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced),
            Err(TtsError::InvalidModel(msg)) if msg.contains("ming.prefill5")
        ));

        // Missing decode shard fails closed.
        let no_decode: Vec<String> = full.iter().filter(|s| *s != "ming.dec3").cloned().collect();
        write_manifest(&no_decode);
        assert!(matches!(
            decode::Decode::open(&backend, &base, [0; 16], PerfHint::Eco),
            Err(TtsError::InvalidModel(msg)) if msg.contains("ming.dec3")
        ));

        // Full 20-graph manifest opens prefill (Balanced) and decode (Eco).
        write_manifest(&full);
        backend.opened.lock().unwrap().clear();
        let _pre = prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        let dec =
            decode::Decode::open(&backend, &base, [0; 16], decode_perf_hint(PerfHint::Balanced))
                .unwrap();
        assert_eq!(dec.capacity(), decode::CAPACITY);
        let opened = backend.opened.lock().unwrap();
        assert_eq!(opened.len(), 12);
        assert!(opened[..6]
            .iter()
            .all(|(n, h)| n.starts_with("ming.prefill") && *h == PerfHint::Balanced));
        assert!(opened[6..]
            .iter()
            .all(|(n, h)| n.starts_with("ming.dec") && *h == PerfHint::Eco));

        // State::heap_bytes includes DecodeScratch past buffer (~9 MiB for cap=383).
        let st = State::default();
        assert!(st.heap_bytes() >= (6 * 16 * decode::CAPACITY * 64 * 4) as u64);
        assert!(st.decode.heap_bytes() >= (6 * 16 * decode::CAPACITY * 64 * 4) as u64);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn resident_tracks_active_leased_scratch_bytes_and_growth() {
        let base = std::env::temp_dir().join(format!("ming-lease-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
        full.extend((0..6).map(|i| format!("ming.wave{i}")));
        full.extend((0..6).map(|i| format!("ming.prefill{i}")));
        full.extend((0..6).map(|i| format!("ming.dec{i}")));
        std::fs::write(
            base.join("accel_bundle_manifest.json"),
            serde_json::json!({ "subgraphs": full }).to_string(),
        )
        .unwrap();

        let backend = MockBackend {
            health: Arc::new(AccelBackendHealth::new()),
            opened: Mutex::default(),
        };
        let step = AcousticStep::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        let prefill = prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        let decode = decode::Decode::open(&backend, &base, [0; 16], PerfHint::Eco).unwrap();
        let wave_dir = base.join("wave");
        std::fs::create_dir_all(&wave_dir).unwrap();
        let qtts_path = wave_dir.join("ming.qtts");
        write_minimal_ming_qtts(&qtts_path);
        let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
            qtts_path.to_str().unwrap().into(),
        ))
        .unwrap();
        let wave = Arc::new(Wave::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap());
        let resident = Resident {
            step,
            prefill,
            decode,
            wave,
            lm_health: Arc::new(AccelBackendHealth::new()),
            scratch: Mutex::new(ScratchSlot::new()),
        };

        assert_eq!(resident.scratch_heap_bytes(), 0);
        let min_expected = (6 * 16 * decode::CAPACITY * 64 * 4) as u64;
        let initial_bytes;
        let grown_bytes;
        {
            let mut lease = ScratchLease::acquire(&resident);
            initial_bytes = lease.state_mut().heap_bytes();
            assert!(initial_bytes >= min_expected);
            assert_eq!(resident.scratch_heap_bytes(), initial_bytes);
            assert_eq!(resident.scratch.lock().unwrap().leased_bytes, initial_bytes);

            grown_bytes = resident.mutate_scratch(lease.state_mut(), |s| {
                s.decode.ensure_capacity(decode::CAPACITY + 16);
                s.heap_bytes()
            });
            assert!(grown_bytes > initial_bytes);
            assert_eq!(resident.scratch_heap_bytes(), grown_bytes);
        }
        assert_eq!(resident.scratch.lock().unwrap().leased_bytes, 0);
        assert_eq!(resident.scratch_heap_bytes(), grown_bytes);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[derive(Default)]
    struct RecordedCalls {
        prefill_ids: Vec<String>,
        dec_calls: Vec<(String, usize)>,
    }

    struct RecordingBackend {
        health: Arc<AccelBackendHealth>,
        calls: Arc<Mutex<RecordedCalls>>,
    }

    struct RecordingSubgraph {
        id: String,
        health: Arc<AccelBackendHealth>,
        calls: Arc<Mutex<RecordedCalls>>,
    }

    impl CompiledSubgraph for RecordingSubgraph {
        fn subgraph_id(&self) -> &str {
            &self.id
        }
        fn backend_name(&self) -> &str {
            "mock-rec"
        }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo {
            unreachable!()
        }
        fn health(&self) -> &Arc<AccelBackendHealth> {
            &self.health
        }
        fn run_raw(
            &self,
            inputs: &[TensorIn],
            outputs: &mut [TensorOut],
            _params: &AccelRunParams,
        ) -> Result<(), String> {
            if self.id.starts_with("ming.prefill") {
                self.calls.lock().unwrap().prefill_ids.push(self.id.clone());
                outputs[0].data.fill(0.0);
                outputs[1].data.fill(0.0);
            } else if self.id.starts_with("ming.dec") {
                let mask = inputs[4].data;
                let cap = mask.len() - 1;
                let pos = mask[..cap].iter().take_while(|&&v| v == 0.0).count();
                assert!(mask[pos..cap].iter().all(|&v| v == -10_000.0));
                assert_eq!(mask[cap], 0.0);
                self.calls
                    .lock()
                    .unwrap()
                    .dec_calls
                    .push((self.id.clone(), pos));
                outputs[0].data.fill(0.0);
                outputs[1].data.fill(0.0);
            } else {
                for out in outputs {
                    out.data.fill(0.0);
                }
            }
            Ok(())
        }
    }

    impl AccelBackend for RecordingBackend {
        fn backend_id(&self) -> &str {
            "qnn"
        }
        fn target(&self) -> AccelTarget {
            AccelTarget::from_tag("qnn:v79").unwrap()
        }
        fn health(&self) -> &Arc<AccelBackendHealth> {
            &self.health
        }
        fn open_subgraph(
            &self,
            subgraph_id: &str,
            _graph_dir: &Path,
            _model_fp: [u8; 16],
            _initial_perf_hint: PerfHint,
        ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            Ok(Arc::new(RecordingSubgraph {
                id: subgraph_id.to_string(),
                health: self.health.clone(),
                calls: self.calls.clone(),
            }))
        }
    }

    fn write_minimal_ming_qtts(qtts_path: &Path) {
        let fc1_w = vec![0u8; 896 * 64 * 4];
        let fc1_b = vec![0u8; 896 * 4];
        let meta = serde_json::json!({
            "model_arch": "ming_dense",
            "model_id": "test",
            "preset": "ming_dense",
            "sample_rate": 44100,
            "frame_rate_hz": 12.5,
            "voices": [{ "voice_id": "v", "display_name": "V", "language_tag": "zh", "preview_text": "p" }]
        });
        let meta_bytes = meta.to_string().into_bytes();
        let align = |n: usize| (n + 63) & !63;
        let meta_off = 128usize;
        let tidx_off = align(meta_off + meta_bytes.len());
        let name_w = b"audio.decoder.fc1.weight";
        let name_b = b"audio.decoder.fc1.bias";
        let tidx_len = (4 + name_w.len() + 56) + (4 + name_b.len() + 56);
        let w_off = align(tidx_off + tidx_len);
        let b_off = align(w_off + fc1_w.len());
        let mut buf = vec![0u8; b_off + fc1_b.len()];
        let mut hdr = Vec::with_capacity(100);
        hdr.extend_from_slice(b"QTTS0001");
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&[0u8; 16]);
        for v in [
            meta_off as u64,
            meta_bytes.len() as u64,
            0,
            0,
            0,
            0,
            tidx_off as u64,
            tidx_len as u64,
        ] {
            hdr.extend_from_slice(&v.to_le_bytes());
        }
        hdr.extend_from_slice(&2u32.to_le_bytes());
        let crc = voice_runtime::package::crc32_ieee(&hdr);
        buf[..100].copy_from_slice(&hdr);
        buf[100..104].copy_from_slice(&crc.to_le_bytes());
        buf[meta_off..meta_off + meta_bytes.len()].copy_from_slice(&meta_bytes);
        let mut cur = tidx_off;
        for (name, shape0, shape1, off, len) in [
            (name_w.as_slice(), 896u64, 64u64, w_off as u64, fc1_w.len() as u64),
            (name_b.as_slice(), 896u64, 0u64, b_off as u64, fc1_b.len() as u64),
        ] {
            buf[cur..cur + 4].copy_from_slice(&(name.len() as u32).to_le_bytes());
            cur += 4;
            buf[cur..cur + name.len()].copy_from_slice(name);
            cur += name.len();
            let ndim: u16 = if shape1 == 0 { 1 } else { 2 };
            for h in [1u16, 0u16, 0u16, ndim] {
                buf[cur..cur + 2].copy_from_slice(&h.to_le_bytes());
                cur += 2;
            }
            for q in [shape0, shape1, 0u64, 0u64, off, len] {
                buf[cur..cur + 8].copy_from_slice(&q.to_le_bytes());
                cur += 8;
            }
        }
        buf[w_off..w_off + fc1_w.len()].copy_from_slice(&fc1_w);
        buf[b_off..b_off + fc1_b.len()].copy_from_slice(&fc1_b);
        std::fs::write(qtts_path, buf).unwrap();
    }

    #[test]
    fn long_prompt_tail_stays_on_cpu_and_tracks_scratch_reservations() {
        let base = std::env::temp_dir().join(format!("ming-tail-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
        full.extend((0..6).map(|i| format!("ming.wave{i}")));
        full.extend((0..6).map(|i| format!("ming.prefill{i}")));
        full.extend((0..6).map(|i| format!("ming.dec{i}")));
        std::fs::write(
            base.join("accel_bundle_manifest.json"),
            serde_json::json!({ "subgraphs": full }).to_string(),
        )
        .unwrap();
        let qtts_path = base.join("ming.qtts");
        write_minimal_ming_qtts(&qtts_path);
        let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
            qtts_path.to_str().unwrap().into(),
        ))
        .unwrap();

        let calls = Arc::new(Mutex::new(RecordedCalls::default()));
        let backend = RecordingBackend {
            health: Arc::new(AccelBackendHealth::new()),
            calls: calls.clone(),
        };
        let payloads = super::backbone::tests::make_zero_row_q8_payloads();
        let embed_bytes = vec![0u8; 256 * 896 * 2];
        // prefix(40) + 134 ASCII bytes + suffix(1) = 175 tokens (> 168 prefill window).
        let lm = super::backbone::tests::make_synthetic_backbone_shared(
            24,
            &payloads,
            &embed_bytes,
            "v",
            prefill::PREFIX_LEN,
            1,
            [0.0, 1.0],
        );
        let text = "a".repeat(134);
        assert_eq!(lm.prompt_for("v", &text).unwrap().len(), 175);

        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
        let cpu = PoolCpuBackend::new(&pool);
        let cancel = CancelToken::new();

        // Case 1: prompt.len() == 175 <= cap == 383.
        // Tokens 168..175 must run on CPU prefill_batch, NOT ming.dec*; first dec call is at pos=175.
        {
            let step = AcousticStep::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
            let prefill =
                prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
            assert!(!prefill.has_cached_prefix("v"));
            prefill.seed_prefix_for_test("v", vec![0.0; 6 * 16 * prefill::PREFIX_LEN * 64]);
            assert!(prefill.has_cached_prefix("v"));
            let decode = decode::Decode::open(&backend, &base, [0; 16], PerfHint::Eco).unwrap();
            let wave = Arc::new(Wave::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap());
            let resident = Resident {
                step,
                prefill,
                decode,
                wave: wave.clone(),
                lm_health: Arc::new(AccelBackendHealth::new()),
                scratch: Mutex::new(ScratchSlot::new()),
            };
            let mut lease = ScratchLease::acquire(&resident);
            let before = resident.scratch_heap_bytes();
            let mut frag = Fragment::new(wave, PerfHint::Balanced);
            let mut rng = SplitMix64::new(1);
            resident
                .generate_streaming(
                    &lm,
                    &cpu,
                    lease.state_mut(),
                    &mut frag,
                    "v",
                    &text,
                    &mut rng,
                    PerfHint::Balanced,
                    PerfHint::Eco,
                    &cancel,
                    &mut |_| Ok(()),
                )
                .unwrap();
            // Prefill + tail batch reservations increased tracked leased scratch bytes immediately.
            assert!(resident.scratch_heap_bytes() > before);
            assert_eq!(resident.scratch_heap_bytes(), lease.state_mut().heap_bytes());
            assert_eq!(lease.state_mut().cache.len(), 175);
            // stop_head bias [0.0, 1.0] stops at i=4 -> 4 autoregressive step_lm calls (pos 175..=178).
            assert_eq!(lease.state_mut().decode.len(), 179);

            let rec = calls.lock().unwrap();
            assert_eq!(rec.prefill_ids.len(), 6);
            assert_eq!(rec.dec_calls.len(), 4 * 6);
            let positions: Vec<usize> = rec.dec_calls.iter().map(|(_, p)| *p).collect();
            for (step_idx, pos) in (175..=178).enumerate() {
                assert_eq!(&positions[step_idx * 6..(step_idx + 1) * 6], &[pos; 6]);
            }
        }

        // Case 2: prompt.len() == 175 > cap == 174 -> ming.dec* is NEVER called; CPU handles everything.
        {
            calls.lock().unwrap().prefill_ids.clear();
            calls.lock().unwrap().dec_calls.clear();
            let step = AcousticStep::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
            let prefill =
                prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
            prefill.seed_prefix_for_test("v", vec![0.0; 6 * 16 * prefill::PREFIX_LEN * 64]);
            let decode =
                decode::Decode::open_with_capacity(&backend, &base, [0; 16], PerfHint::Eco, 174)
                    .unwrap();
            let wave = Arc::new(Wave::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap());
            let resident = Resident {
                step,
                prefill,
                decode,
                wave: wave.clone(),
                lm_health: Arc::new(AccelBackendHealth::new()),
                scratch: Mutex::new(ScratchSlot::new()),
            };
            let mut lease = ScratchLease::acquire(&resident);
            let mut frag = Fragment::new(wave, PerfHint::Balanced);
            let mut rng = SplitMix64::new(1);
            resident
                .generate_streaming(
                    &lm,
                    &cpu,
                    lease.state_mut(),
                    &mut frag,
                    "v",
                    &text,
                    &mut rng,
                    PerfHint::Balanced,
                    PerfHint::Eco,
                    &cancel,
                    &mut |_| Ok(()),
                )
                .unwrap();
            assert_eq!(lease.state_mut().cache.len(), 179);
            assert_eq!(lease.state_mut().decode.len(), 0);
            assert_eq!(resident.scratch_heap_bytes(), lease.state_mut().heap_bytes());

            let rec = calls.lock().unwrap();
            assert_eq!(rec.prefill_ids.len(), 6);
            assert!(
                rec.dec_calls.is_empty(),
                "ming.dec* must not run when prompt.len() > cap"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn scratch_lease_tracks_prefill_batch_and_cpu_fallback_kv_doubling() {
        let base = std::env::temp_dir().join(format!("ming-kvgrow-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
        full.extend((0..6).map(|i| format!("ming.wave{i}")));
        full.extend((0..6).map(|i| format!("ming.prefill{i}")));
        full.extend((0..6).map(|i| format!("ming.dec{i}")));
        std::fs::write(
            base.join("accel_bundle_manifest.json"),
            serde_json::json!({ "subgraphs": full }).to_string(),
        )
        .unwrap();
        let qtts_path = base.join("ming.qtts");
        write_minimal_ming_qtts(&qtts_path);
        let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
            qtts_path.to_str().unwrap().into(),
        ))
        .unwrap();

        let backend = MockBackend {
            health: Arc::new(AccelBackendHealth::new()),
            opened: Mutex::default(),
        };
        let step = AcousticStep::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        let prefill = prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        let decode =
            decode::Decode::open_with_capacity(&backend, &base, [0; 16], PerfHint::Eco, 256)
                .unwrap();
        let wave = Arc::new(Wave::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap());
        let resident = Resident {
            step,
            prefill,
            decode,
            wave,
            lm_health: Arc::new(AccelBackendHealth::new()),
            scratch: Mutex::new(ScratchSlot::new()),
        };

        let payloads = super::backbone::tests::make_zero_row_q8_payloads();
        let embed_bytes = vec![0u8; 896 * 2];
        let lm = super::backbone::tests::make_synthetic_backbone_shared(
            24,
            &payloads,
            &embed_bytes,
            "v",
            prefill::PREFIX_LEN,
            1,
            [0.0, 1.0],
        );
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
        let cpu = PoolCpuBackend::new(&pool);

        let mut lease = ScratchLease::acquire(&resident);
        let bytes_init = lease.state_mut().heap_bytes();
        assert_eq!(lease.state_mut().cache.capacity(), 256);

        // Reservation helpers grow State before prefill/batch execution.
        let bytes_reserved = resident.mutate_scratch(lease.state_mut(), |s| {
            s.reserve_prefill(prefill::PREFIX_LEN, prefill::WINDOW_LEN);
            s.reserve_batch(prefill::PREFIX_LEN);
            s.heap_bytes()
        });
        assert!(bytes_reserved > bytes_init);
        assert_eq!(resident.scratch_heap_bytes(), bytes_reserved);

        // Simulate pos == cap transition (256 -> 512) with a pre-cancelled token so we prove
        // leased_bytes updates BEFORE lm.step returns.
        let bytes_before_256_to_512 = resident.mutate_scratch(lease.state_mut(), |s| {
            s.cache.set_len(256);
            s.decode.ensure_capacity(256);
            s.decode.import_from_cache(&s.cache, 256).unwrap();
            s.heap_bytes()
        });
        let mut on_npu = true;
        let cancel_now = CancelToken::new();
        cancel_now.cancel();
        let err = resident.step_lm(
            &lm,
            &cpu,
            lease.state_mut(),
            [0.0; 896],
            &mut on_npu,
            PerfHint::Eco,
            &cancel_now,
        );
        assert!(matches!(err, Err(TtsError::Cancelled)));
        assert!(!on_npu);
        assert_eq!(lease.state_mut().cache.capacity(), 512);
        let bytes_512 = lease.state_mut().heap_bytes();
        assert_eq!(resident.scratch_heap_bytes(), bytes_512);
        assert_eq!(
            bytes_512 - bytes_before_256_to_512,
            (24 * 256 * 128 * 2 * std::mem::size_of::<f32>()) as u64
        );

        // CPU fallback step crossing 512 -> 1024 also updates leased_bytes BEFORE lm.step.
        lease.state_mut().cache.set_len(512);
        let err2 = resident.step_lm(
            &lm,
            &cpu,
            lease.state_mut(),
            [0.0; 896],
            &mut on_npu,
            PerfHint::Eco,
            &cancel_now,
        );
        assert!(matches!(err2, Err(TtsError::Cancelled)));
        assert_eq!(lease.state_mut().cache.capacity(), 1024);
        let bytes_1024 = lease.state_mut().heap_bytes();
        assert_eq!(resident.scratch_heap_bytes(), bytes_1024);
        assert_eq!(
            bytes_1024 - bytes_512,
            (24 * 512 * 128 * 2 * std::mem::size_of::<f32>()) as u64
        );

        // Normal (non-cancelled) CPU fallback step completes and keeps leased bytes exact.
        lease.state_mut().cache.set_len(512);
        resident
            .step_lm(
                &lm,
                &cpu,
                lease.state_mut(),
                [0.0; 896],
                &mut on_npu,
                PerfHint::Eco,
                &CancelToken::new(),
            )
            .unwrap();
        assert_eq!(lease.state_mut().cache.len(), 513);
        assert_eq!(resident.scratch_heap_bytes(), lease.state_mut().heap_bytes());

        // Dropping the lease preserves the tracked grown heap size on Resident.
        drop(lease);
        assert_eq!(resident.scratch.lock().unwrap().leased_bytes, 0);
        assert_eq!(resident.scratch_heap_bytes(), bytes_1024);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn scratch_heap_bytes_blocks_during_concurrent_mutate_scratch_growth() {
        let base = std::env::temp_dir().join(format!("ming-scratch-race-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
        full.extend((0..6).map(|i| format!("ming.wave{i}")));
        full.extend((0..6).map(|i| format!("ming.prefill{i}")));
        full.extend((0..6).map(|i| format!("ming.dec{i}")));
        std::fs::write(
            base.join("accel_bundle_manifest.json"),
            serde_json::json!({ "subgraphs": full }).to_string(),
        )
        .unwrap();
        let qtts_path = base.join("ming.qtts");
        write_minimal_ming_qtts(&qtts_path);
        let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
            qtts_path.to_str().unwrap().into(),
        ))
        .unwrap();

        let backend = MockBackend {
            health: Arc::new(AccelBackendHealth::new()),
            opened: Mutex::default(),
        };
        let step = AcousticStep::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        let prefill = prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        let decode = decode::Decode::open(&backend, &base, [0; 16], PerfHint::Eco).unwrap();
        let wave = Arc::new(Wave::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap());
        let resident = Arc::new(Resident {
            step,
            prefill,
            decode,
            wave,
            lm_health: Arc::new(AccelBackendHealth::new()),
            scratch: Mutex::new(ScratchSlot::new()),
        });

        let mut lease = ScratchLease::acquire(&resident);
        let pre_growth = lease.state_mut().heap_bytes();
        assert_eq!(lease.state_mut().cache.capacity(), 256);
        let expected_post_growth =
            pre_growth + (24 * 256 * 128 * 2 * std::mem::size_of::<f32>()) as u64;

        let (entered_tx, entered_rx) = mpsc::channel();
        let (blocked_tx, blocked_rx) = mpsc::channel();
        let growth_published = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let growth_published_reader = growth_published.clone();
        let resident_reader = resident.clone();

        let reader = std::thread::spawn(move || {
            entered_rx.recv().unwrap();
            // Deterministically verify that the exact ScratchSlot mutex read by
            // `scratch_heap_bytes()` is exclusively held while KV growth is in flight.
            assert!(
                matches!(
                    resident_reader.scratch.try_lock(),
                    Err(std::sync::TryLockError::WouldBlock)
                ),
                "ScratchSlot mutex was not held during mutate_scratch KV growth"
            );
            blocked_tx.send(()).unwrap();
            let observed = resident_reader.scratch_heap_bytes();
            let published = growth_published_reader.load(Ordering::Acquire);
            (observed, published)
        });

        resident.mutate_scratch(lease.state_mut(), |s| {
            s.cache.ensure_capacity(512);
            assert_eq!(s.cache.capacity(), 512);
            assert!(s.heap_bytes() >= expected_post_growth);
            // Signal reader after KV capacity has grown but before `mutate_scratch`
            // publishes `guard.leased_bytes` and drops the lock.
            entered_tx.send(()).unwrap();
            blocked_rx.recv().unwrap();
            growth_published.store(true, Ordering::Release);
        });

        let (observed, published) = reader.join().unwrap();
        assert!(
            published,
            "concurrent reader bypassed ScratchSlot mutex before mutate_scratch finished"
        );
        assert!(
            observed >= expected_post_growth,
            "observed stale pre-growth scratch bytes: {observed} < {expected_post_growth}"
        );

        drop(lease);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn waveform_anomaly_detector_and_env_overrides() {
        assert_eq!(detect_ming_waveform_anomaly(11, 40_000, 0.0, 0), None);
        assert_eq!(
            detect_ming_waveform_anomaly(12, 44_100, 0.0, 0),
            Some("silent_output")
        );
        assert_eq!(
            detect_ming_waveform_anomaly(40, 140_000, 1e-5, 0),
            Some("silent_output")
        );
        // Normal bright speech (e.g. sibilants/plosives) with sporadic |delta|>=0.5 must NOT kill NPU LM.
        assert_eq!(detect_ming_waveform_anomaly(40, 140_000, 0.95, 25), None);
        assert_eq!(detect_ming_waveform_anomaly(80, 280_000, 1.25, 100), None);
        // Catastrophic peak overflow or high-density rail-to-rail static trips waveform_explosion.
        assert_eq!(
            detect_ming_waveform_anomaly(40, 140_000, 4.5, 0),
            Some("waveform_explosion")
        );
        assert_eq!(
            detect_ming_waveform_anomaly(40, 10_000, 0.95, 64),
            Some("waveform_explosion")
        );

        assert_eq!(parse_bool_flag(None), None);
        assert_eq!(parse_bool_flag(Some("")), None);
        assert_eq!(parse_bool_flag(Some("maybe")), None);
        for t in ["1", "true", "TRUE", "on", "Yes"] {
            assert_eq!(parse_bool_flag(Some(t)), Some(true));
        }
        for f in ["0", "false", "FALSE", "off", "No"] {
            assert_eq!(parse_bool_flag(Some(f)), Some(false));
        }

        assert_eq!(
            resolve_ming_decode_perf_hint(PerfHint::Balanced, false, None),
            PerfHint::Eco
        );
        assert_eq!(
            resolve_ming_decode_perf_hint(PerfHint::Balanced, false, Some("balanced")),
            PerfHint::Balanced
        );
        assert_eq!(
            resolve_ming_decode_perf_hint(PerfHint::Balanced, false, Some("sustained")),
            PerfHint::Sustained
        );
        // Thermal Eco always overrides env preference.
        assert_eq!(
            resolve_ming_decode_perf_hint(PerfHint::Balanced, true, Some("burst")),
            PerfHint::Eco
        );
        // Unknown override falls back safely to default decode_perf_hint.
        assert_eq!(
            resolve_ming_decode_perf_hint(PerfHint::Balanced, false, Some("invalid")),
            PerfHint::Eco
        );
    }

    struct FailingShardBackend {
        health: Arc<AccelBackendHealth>,
        fail_id: String,
        fail_at_pos: Option<usize>,
    }

    struct FailingShardSubgraph {
        id: String,
        health: Arc<AccelBackendHealth>,
        fail_id: String,
        fail_at_pos: Option<usize>,
    }

    impl CompiledSubgraph for FailingShardSubgraph {
        fn subgraph_id(&self) -> &str {
            &self.id
        }
        fn backend_name(&self) -> &str {
            "mock-fail"
        }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo {
            unreachable!()
        }
        fn health(&self) -> &Arc<AccelBackendHealth> {
            &self.health
        }
        fn run_raw(
            &self,
            inputs: &[TensorIn],
            outputs: &mut [TensorOut],
            _params: &AccelRunParams,
        ) -> Result<(), String> {
            if self.id == self.fail_id {
                let should_fail = match self.fail_at_pos {
                    None => true,
                    Some(target_pos) if self.id.starts_with("ming.dec") => {
                        let mask = inputs[4].data;
                        let cap = mask.len() - 1;
                        let pos = mask[..cap].iter().take_while(|&&v| v == 0.0).count();
                        pos == target_pos
                    }
                    Some(_) => false,
                };
                if should_fail {
                    return Err(format!("simulated failure on {}", self.id));
                }
            }
            for out in outputs {
                out.data.fill(0.0);
            }
            Ok(())
        }
    }

    impl AccelBackend for FailingShardBackend {
        fn backend_id(&self) -> &str {
            "qnn"
        }
        fn target(&self) -> AccelTarget {
            AccelTarget::from_tag("qnn:v85").unwrap()
        }
        fn health(&self) -> &Arc<AccelBackendHealth> {
            &self.health
        }
        fn open_subgraph(
            &self,
            subgraph_id: &str,
            _graph_dir: &Path,
            _model_fp: [u8; 16],
            _initial_perf_hint: PerfHint,
        ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            Ok(Arc::new(FailingShardSubgraph {
                id: subgraph_id.to_string(),
                health: self.health.clone(),
                fail_id: self.fail_id.clone(),
                fail_at_pos: self.fail_at_pos,
            }))
        }
    }

    fn write_full_ming_manifest(base: &Path) {
        let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
        full.extend((0..6).map(|i| format!("ming.wave{i}")));
        full.extend((0..6).map(|i| format!("ming.prefill{i}")));
        full.extend((0..6).map(|i| format!("ming.dec{i}")));
        std::fs::write(
            base.join("accel_bundle_manifest.json"),
            serde_json::json!({ "subgraphs": full }).to_string(),
        )
        .unwrap();
    }

    #[test]
    fn prefill_failure_falls_back_to_cpu_without_poisoning_backend() {
        let base =
            std::env::temp_dir().join(format!("ming-prefill-fb-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        write_full_ming_manifest(&base);
        let qtts_path = base.join("ming.qtts");
        write_minimal_ming_qtts(&qtts_path);
        let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
            qtts_path.to_str().unwrap().into(),
        ))
        .unwrap();

        let shared_health = Arc::new(AccelBackendHealth::new());
        let backend = FailingShardBackend {
            health: shared_health.clone(),
            fail_id: "ming.prefill2".into(),
            fail_at_pos: None,
        };
        let resident = Resident::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap();
        resident
            .prefill
            .seed_prefix_for_test("v", vec![0.0; 6 * 16 * prefill::PREFIX_LEN * 64]);

        let payloads = super::backbone::tests::make_zero_row_q8_payloads();
        let embed_bytes = vec![0u8; 256 * 896 * 2];
        let lm = super::backbone::tests::make_synthetic_backbone_shared(
            24,
            &payloads,
            &embed_bytes,
            "v",
            prefill::PREFIX_LEN,
            1,
            [0.0, 1.0],
        );
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
        let cpu = PoolCpuBackend::new(&pool);
        let mut lease = ScratchLease::acquire(&resident);
        let mut frag = Fragment::new(resident.wave.clone(), PerfHint::Balanced);
        let mut rng = SplitMix64::new(7);
        let mut stats = PieceStats::default();

        resident
            .generate_streaming_with_stats(
                &lm,
                &cpu,
                lease.state_mut(),
                &mut frag,
                "v",
                "a",
                &mut rng,
                PerfHint::Balanced,
                PerfHint::Eco,
                false,
                &CancelToken::new(),
                &mut stats,
                &mut || {},
                &mut |_| Ok(()),
            )
            .expect("prefill failure must fall back cleanly to CPU LM");

        assert!(resident.lm_health.is_poisoned());
        assert!(stats.fallback_triggered);
        assert!(!stats.used_npu_lm);
        assert!(stats.stopped_by_head);
        assert!(!shared_health.is_poisoned(), "shared dit/wave health must stay unpoisoned");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn decode_failure_exports_kv_and_falls_back_to_cpu_without_poisoning_backend() {
        let base =
            std::env::temp_dir().join(format!("ming-decode-fb-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        write_full_ming_manifest(&base);
        let qtts_path = base.join("ming.qtts");
        write_minimal_ming_qtts(&qtts_path);
        let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
            qtts_path.to_str().unwrap().into(),
        ))
        .unwrap();

        let text = "hi";
        let payloads = super::backbone::tests::make_zero_row_q8_payloads();
        let embed_bytes = vec![0u8; 256 * 896 * 2];
        let lm = super::backbone::tests::make_synthetic_backbone_shared(
            24,
            &payloads,
            &embed_bytes,
            "v",
            prefill::PREFIX_LEN,
            1,
            [0.0, 1.0],
        );
        let prompt_len = lm.prompt_for("v", text).unwrap().len();
        let fail_pos = prompt_len + 1;

        let shared_health = Arc::new(AccelBackendHealth::new());
        let backend = FailingShardBackend {
            health: shared_health.clone(),
            fail_id: "ming.dec3".into(),
            fail_at_pos: Some(fail_pos),
        };
        let resident = Resident::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap();
        resident
            .prefill
            .seed_prefix_for_test("v", vec![0.0; 6 * 16 * prefill::PREFIX_LEN * 64]);

        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
        let cpu = PoolCpuBackend::new(&pool);
        let mut lease = ScratchLease::acquire(&resident);
        let mut frag = Fragment::new(resident.wave.clone(), PerfHint::Balanced);
        let mut rng = SplitMix64::new(7);
        let mut stats = PieceStats::default();

        resident
            .generate_streaming_with_stats(
                &lm,
                &cpu,
                lease.state_mut(),
                &mut frag,
                "v",
                text,
                &mut rng,
                PerfHint::Balanced,
                PerfHint::Eco,
                false,
                &CancelToken::new(),
                &mut stats,
                &mut || {},
                &mut |_| Ok(()),
            )
            .expect("decode shard failure must export KV and fall back cleanly to CPU LM");

        assert!(resident.lm_health.is_poisoned());
        assert!(stats.fallback_triggered);
        assert!(stats.stopped_by_head);
        assert_eq!(lease.state_mut().cache.len(), prompt_len + 4);
        assert!(!shared_health.is_poisoned(), "shared dit/wave health must stay unpoisoned");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn ming_supported_languages_are_all_registered_and_exclude_thai() {
        use std::collections::BTreeSet;

        assert_eq!(MING_SUPPORTED_LANGUAGES.len(), 7);
        assert!(!MING_SUPPORTED_LANGUAGES.contains(&"th"));
        let mut seen = BTreeSet::new();
        for &code in MING_SUPPORTED_LANGUAGES {
            assert!(seen.insert(code), "duplicate Ming language `{code}`");
            assert!(
                voice_models::language_registry::is_registered_language(code),
                "Ming declares unregistered language `{code}`"
            );
        }
    }
}
