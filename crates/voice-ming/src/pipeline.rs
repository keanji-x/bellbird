use super::{
    backbone::{Backbone, State},
    wave::{Fragment, Wave},
    *,
};
use voice_models::{
    audio_boundary::{AudioBoundaryAssembler, LoudnessMode, NoopBoundaryObserver},
    factory::{OutputMode, TtsFactory},
    text_frontend::{split_with_ranges_budget, ChunkBudget},
    PipelineDiagnostics, PipelineExecutionInfo, VoicePipeline,
};
use std::{
    any::Any,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, AtomicU8, Ordering},
        mpsc, Mutex,
    },
    time::Instant,
};
use voice_contract::{SynthesisRequest, ThermalLevel, VoiceInfo};
use voice_hal::{ClusterRole, ClusterThreadPool, DeviceProfile};
use voice_nn::{PoolCpuBackend, SplitMix64};
use voice_runtime::{
    stream::{StreamItem, StreamSender, WorkerPermit, STREAM_CHANNEL_CAPACITY},
    thermal::{
        compute_rtf, native_audio_ms, sample_shared_with_floor, thermal_max_threads,
        ThermalGovernor,
    },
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

fn resolve_ming_decode_perf_hint(
    base_hint: PerfHint,
    eco: bool,
    override_raw: Option<&str>,
) -> PerfHint {
    if eco {
        return PerfHint::Eco;
    }
    if let Some(hint) = override_raw.and_then(PerfHint::from_str_name) {
        return hint;
    }
    decode_perf_hint(base_hint)
}

fn check_ming_bundle_caps(graphs: &Path, npu: &voice_hal::NpuCapability) -> Result<(), TtsError> {
    match voice_runtime::accel::read_bundle_manifest_catalog(
        graphs,
        &mut observation::Catalog::default(),
        &[],
    ) {
        voice_runtime::accel::BundleManifestStatus::Absent => Ok(()),
        voice_runtime::accel::BundleManifestStatus::Invalid => Err(TtsError::InvalidModel(
            format!("invalid accel_bundle_manifest.json in {}", graphs.display()),
        )),
        voice_runtime::accel::BundleManifestStatus::Valid(meta) => meta
            .requirements
            .check_device(npu)
            .map_err(|r| TtsError::InvalidModel(format!("device capability mismatch: {r}"))),
    }
}

fn check_ming_pcm(pcm: &[f32]) -> Result<(), TtsError> {
    if pcm.iter().any(|s| !s.is_finite()) {
        diagnostics::emit_pcm_anomaly("ming", "non_finite", observation::FaultKind::NonFinite);
        return Err(TtsError::Internal("non-finite Ming waveform".into()));
    }
    Ok(())
}

fn is_reclaimable_cpu_lm_matrix(name: &str, dtype: voice_hal::QuantDType) -> bool {
    dtype == voice_hal::QuantDType::Q8Row && name.starts_with("layers.")
}

fn reclaim_cpu_lm_matrices(pkg: &WeightPackage) -> usize {
    pkg.tensors()
        .iter()
        .filter(|t| is_reclaimable_cpu_lm_matrix(&t.name, t.dtype))
        .fold(0usize, |acc, t| {
            acc.saturating_add(pkg.advise_dontneed_tensor(&t.name))
        })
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
    used_cpu_tail: bool,
    fallback_triggered: bool,
    fallback_fault: u8,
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
        self.used_cpu_tail |= other.used_cpu_tail;
        self.fallback_triggered |= other.fallback_triggered;
        if self.fallback_fault == 0 {
            self.fallback_fault = other.fallback_fault;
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

fn finalize_stream_lm_observation(
    s: &mut observation::Facts,
    stats: &PieceStats,
    force_cpu_lm: bool,
    lm_poisoned: bool,
) -> (bool, bool) {
    let fault_fallback = stats.fallback_triggered || lm_poisoned;
    let used_accel_lm = !force_cpu_lm && !fault_fallback && stats.used_npu_lm;
    s.stream_lm_backend = if used_accel_lm {
        observation::StreamLmBackend::Accel
    } else {
        observation::StreamLmBackend::Cpu
    };
    s.stream_fallback_triggered = fault_fallback;
    (used_accel_lm, fault_fallback)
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
        flow_steps: usize,
    ) -> Result<Self, TtsError> {
        let step = {
            let _phase = observation::enter(observation::Phase::OpenMingDit);
            AcousticStep::open_with_flow_steps(
                backend,
                graphs,
                pkg.model_fingerprint,
                hint,
                flow_steps,
            )?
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

fn validate_ming_package(pkg: &WeightPackage) -> Result<(), TtsError> {
    if pkg.metadata.voices.is_empty()
        || pkg.metadata.sample_rate != 44100
        || pkg.metadata.voices.iter().any(|v| v.voice_id.is_empty())
    {
        return Err(TtsError::InvalidModel(
            "Ming dense expects at least one named IP voice and 44100 Hz".into(),
        ));
    }
    Ok(())
}

pub struct MingPipeline {
    weights: Arc<CpuWeights>,
    backend: Arc<dyn AccelBackend>,
    graphs: PathBuf,
    profile: DeviceProfile,
    pool: Arc<ClusterThreadPool>,
    thermal: Arc<AtomicU8>,
    thermal_governor: Arc<Mutex<ThermalGovernor>>,
    hint: PerfHint,
    flow_steps: usize,
    resident: Mutex<Option<Arc<Resident>>>,
    residency_epoch: AtomicU64,
    rate: u32,
}

impl MingPipeline {
    /// Number of linear Euler steps configured for the DiT flow matcher.
    pub fn flow_steps(&self) -> usize {
        self.flow_steps
    }

    /// Construct a [`MingPipeline`] backed by an arbitrary [`AccelBackend`] implementation
    /// (such as a dynamic plugin backend or a platform-native accelerator backend) using
    /// [`DEFAULT_FLOW_STEPS`].
    pub fn load_with_backend(
        pkg: Arc<WeightPackage>,
        backend: Arc<dyn AccelBackend>,
        graphs: PathBuf,
        profile: DeviceProfile,
        thermal: Arc<AtomicU8>,
        hint: PerfHint,
        output: OutputMode,
    ) -> Result<Self, TtsError> {
        Self::load_with_backend_and_flow_steps(
            pkg,
            backend,
            graphs,
            profile,
            thermal,
            hint,
            output,
            DEFAULT_FLOW_STEPS,
        )
    }

    /// Construct a [`MingPipeline`] backed by an arbitrary [`AccelBackend`] implementation
    /// with an explicit DiT Euler step count in `1..=MAX_FLOW_STEPS`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_backend_and_flow_steps(
        pkg: Arc<WeightPackage>,
        backend: Arc<dyn AccelBackend>,
        graphs: PathBuf,
        profile: DeviceProfile,
        thermal: Arc<AtomicU8>,
        hint: PerfHint,
        output: OutputMode,
        flow_steps: usize,
    ) -> Result<Self, TtsError> {
        let flow_steps = validate_flow_steps(flow_steps)?;
        validate_ming_package(&pkg)?;
        let pool = ClusterThreadPool::for_role(
            &profile,
            ClusterRole::PerfSteady,
            Some(MING_LM_MAX_THREADS),
        );
        pool.set_spin_iters(MING_NORMAL_SPIN_ITERS);
        let model = Self {
            weights: Arc::new(CpuWeights::try_new(pkg, |p| Backbone::load(p))?),
            backend,
            graphs,
            profile,
            pool: Arc::new(pool),
            thermal,
            thermal_governor: Arc::new(Mutex::new(ThermalGovernor::new())),
            hint,
            flow_steps,
            resident: Mutex::new(None),
            residency_epoch: AtomicU64::new(0),
            rate: if output == OutputMode::Native {
                44100
            } else {
                voice_contract::AUDIO_SAMPLE_RATE
            },
        };
        model.activate_npu()?;
        Ok(model)
    }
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
        validate_ming_package(&pkg)?;
        let (backend, graphs) = {
            let _phase = observation::enter(observation::Phase::InitPlugin);
            PluginAccelBackend::required_any(
                &req.device.npu,
                &req.config.accel,
                req.cache_dir,
                voice_hal::plugin_abi::DEFAULT_PLUGIN_BACKENDS,
            )?
        };
        Ok(Arc::new(MingPipeline::load_with_backend(
            pkg,
            Arc::new(backend),
            graphs,
            req.device.clone(),
            req.thermal.clone(),
            req.config.accel.initial_perf_hint,
            self.0,
        )?))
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
        let detached = {
            let mut slot = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_some_and(|r| Arc::strong_count(r) > 1) {
                return Err(TtsError::InvalidArgument("Ming stream active".into()));
            }
            let old = slot.take();
            self.residency_epoch.fetch_add(1, Ordering::AcqRel);
            old
        };
        drop(detached);
        Ok(())
    }
    fn activate_npu(&self) -> Result<(), TtsError> {
        if !self.is_healthy() {
            return Err(TtsError::Internal("reload failed Ming backend".into()));
        }
        check_ming_bundle_caps(&self.graphs, &self.profile.npu)?;
        let epoch = {
            let slot = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_some() {
                observation::Catalog::default().publish();
                return Ok(());
            }
            self.residency_epoch.load(Ordering::Acquire)
        };
        let pkg = self.weights.borrow_owner();
        let opened = Arc::new(Resident::open(
            pkg,
            self.backend.as_ref(),
            &self.graphs,
            self.hint,
            self.flow_steps,
        )?);
        let mut rejected: Option<TtsError> = None;
        let discarded = {
            let mut slot = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            if !self.is_healthy() {
                rejected = Some(TtsError::Internal("reload failed Ming backend".into()));
                Some(opened)
            } else if self.residency_epoch.load(Ordering::Acquire) != epoch {
                rejected = Some(TtsError::Internal(
                    "engine parked concurrently during activate_npu".into(),
                ));
                Some(opened)
            } else if slot.is_some() {
                Some(opened)
            } else {
                *slot = Some(opened);
                None
            }
        };
        drop(discarded);
        if let Some(err) = rejected {
            return Err(err);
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

fn plan_ming_stream_boundary(
    text: &str,
    output_hz: u32,
    speech_rate: f32,
    is_self_check: bool,
) -> (Vec<voice_models::text_frontend::Sentence>, AudioBoundaryAssembler) {
    let pieces = split_with_ranges_budget(text.trim(), READING_BUDGET);
    let loudness_mode = LoudnessMode::for_stream_plan(pieces.len(), is_self_check);
    let boundary =
        AudioBoundaryAssembler::new(44100, output_hz, speech_rate).with_loudness_mode(loudness_mode);
    (pieces, boundary)
}

impl MingPipeline {
    fn synthesize_stream_inner(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        thermal: ThermalLevel,
        is_self_check: bool,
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
        let thermal_governor = self.thermal_governor.clone();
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
            voice_runtime::parse_bool_flag(std::env::var("VOICE_MING_CPU_LM").ok().as_deref())
                .unwrap_or(false);
        let steady_wave =
            voice_runtime::parse_bool_flag(std::env::var("VOICE_MING_STEADY_WAVE").ok().as_deref())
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
                    let (pieces, mut boundary) =
                        plan_ming_stream_boundary(&req.text, rate, clamped_rate, is_self_check);
                    let mut obs = NoopBoundaryObserver;
                    let mut wave_frag = Fragment::new(resident.wave.clone(), base_hint);
                    let lm = weights.borrow_dependent();
                    let mut state_lease = ScratchLease::acquire(&resident);
                    let mut rng = SplitMix64::new(lm.default_seed());
                    for (piece_idx, piece) in pieces.into_iter().enumerate() {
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
                        let min_floor = if piece_idx == 0 {
                            thermal
                        } else {
                            ThermalLevel::None
                        };
                        let decision = sample_shared_with_floor(
                            Some(&thermal_governor),
                            Some(&thermal_state),
                            min_floor,
                        )
                        .expect("thermal status provided");
                        let effective_thermal = decision.level;
                        let hot = decision.headroom_hot;
                        let eco = decision.prefer_eco;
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
                        if let Err(err) = resident.generate_streaming_with_stats(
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
                        ) {
                            total_stats.merge(&piece_stats);
                            return Err(err);
                        }
                        if let Err(err) = boundary.finish_chunk(
                            piece.break_after,
                            clamped_rate,
                            0.0,
                            &mut obs,
                            &mut emit_bytes,
                        ) {
                            total_stats.merge(&piece_stats);
                            return Err(err);
                        }
                        if piece_stats.used_npu_lm {
                            if let Some(anomaly) = detect_ming_waveform_anomaly(
                                piece_stats.frames,
                                piece_stats.sample_count,
                                piece_stats.peak_abs,
                                piece_stats.hard_jumps,
                            ) {
                                resident.lm_health.poison();
                                piece_stats.fallback_triggered = true;
                                let fault = if piece_stats.fallback_fault != 0 {
                                    piece_stats.fallback_fault
                                } else {
                                    let f = observation::FaultKind::Internal as u8;
                                    piece_stats.fallback_fault = f;
                                    f
                                };
                                let peak = piece_stats.peak_abs;
                                let rms = piece_stats.rms_dbfs();
                                let jumps = piece_stats.hard_jumps;
                                let frames = piece_stats.frames;
                                diagnostics::emit_kv(|| {
                                    format!(
                                        "ev=fallback t_ms={} stage=ming_anomaly kind={anomaly} fault={fault} rc=0 vendor=0 piece={piece_idx} frames={frames} peak_abs={peak:.4} rms_dbfs={rms:.1} hard_jumps={jumps} lm_cpu=1",
                                        diagnostics::mono_ms(),
                                    )
                                });
                            }
                        }
                        total_stats.merge(&piece_stats);
                    }
                    Ok(())
                };
                let result = run();
                if !force_cpu_lm
                    && result.is_ok()
                    && total_stats.used_npu_lm
                    && !total_stats.used_cpu_tail
                    && !resident.lm_health.is_poisoned()
                {
                    reclaim_cpu_lm_matrices(weights.borrow_owner());
                }
                let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
                let audio_ms = native_audio_ms(total_stats.sample_count, 44_100);
                let rtf = compute_rtf(wall_ms, audio_ms);
                let (used_accel_lm, ttfa_ms) = trace_worker.update(|s| {
                    s.total = Some(wall_ms);
                    s.prefill = total_stats.prefill_ms;
                    s.lm = total_stats.lm_ms;
                    s.dit = total_stats.dit_ms;
                    s.vae = total_stats.wave_ms;
                    s.eos = total_stats.stopped_by_head;
                    s.limit = !total_stats.stopped_by_head && total_stats.frames >= 639;
                    let (used_accel_lm, _) = finalize_stream_lm_observation(
                        s,
                        &total_stats,
                        force_cpu_lm,
                        resident.lm_health.is_poisoned(),
                    );
                    (used_accel_lm, s.first_emit_ms.unwrap_or(-1.0))
                });
                let lm_backend = if used_accel_lm { "npu" } else { "cpu" };
                let fallback_fault = total_stats.fallback_fault;
                let backend_safe = diagnostics::sanitize_label(&backend_label);
                diagnostics::emit_kv(|| {
                    format!(
                        "ev=stage t_ms={} stage=ming_stream backend={backend_safe} lm_backend={lm_backend} early_wave={} decode_hint={last_decode_hint:?} frames={} eos={} ttfa_ms={ttfa_ms:.1} wall_ms={wall_ms:.1} audio_ms={audio_ms:.1} rtf={rtf:.3} peak_abs={:.4} rms_dbfs={:.1} hard_jumps={} fallback={} fault={fallback_fault}",
                        diagnostics::mono_ms(),
                        u8::from(last_early_wave),
                        total_stats.frames,
                        u8::from(total_stats.stopped_by_head),
                        total_stats.peak_abs,
                        total_stats.rms_dbfs(),
                        total_stats.hard_jumps,
                        u8::from(total_stats.fallback_triggered),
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
        self.synthesize_stream_inner(req, cancel, thermal, false)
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
        self.synthesize_stream_inner(req, CancelToken::new(), thermal, true)
    }
}

impl Resident {
    /// Advance one autoregressive token using the HTP decode shards while `pos < capacity`,
    /// exporting KV once into `state.cache` and falling back to safe sequential CPU decode
    /// only if an ultra-long chunk reaches `decode.capacity()`.
    #[cfg(test)]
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
        self.step_lm_tracked(lm, cpu, state, x, on_npu, decode_hint, None, token)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_lm_tracked(
        &self,
        lm: &Backbone<'_>,
        cpu: &PoolCpuBackend<'_>,
        state: &mut State,
        x: Hidden,
        on_npu: &mut bool,
        decode_hint: PerfHint,
        fallback_fault: Option<&mut u8>,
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
                        let parsed = observation::Fault::from_tts_error(None, &err);
                        let fault = parsed.kind as u8;
                        if let Some(slot) = fallback_fault {
                            *slot = fault;
                        }
                        diagnostics::emit_kv(|| {
                            format!(
                                "ev=fallback t_ms={} stage=ming_fallback component=decode pos={pos} fault={fault} rc={} vendor={}",
                                diagnostics::mono_ms(),
                                parsed.rc_abs,
                                parsed.vendor_code,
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
                    let parsed = observation::Fault::from_tts_error(None, &err);
                    let fault = parsed.kind as u8;
                    stats.fallback_triggered = true;
                    stats.fallback_fault = fault;
                    diagnostics::emit_kv(|| {
                        format!(
                            "ev=fallback t_ms={} stage=ming_fallback component=prefill fault={fault} rc={} vendor={}",
                            diagnostics::mono_ms(),
                            parsed.rc_abs,
                            parsed.vendor_code,
                        )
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
            stats.used_cpu_tail = true;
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
            stats.used_cpu_tail = true;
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
                check_ming_pcm(&ready_pcm)?;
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
            let mut step_fault = 0u8;
            let t_lm = Instant::now();
            hidden = self.step_lm_tracked(
                lm,
                cpu,
                state,
                next,
                &mut on_npu,
                decode_hint,
                Some(&mut step_fault),
                token,
            )?;
            stats.lm_ms += t_lm.elapsed().as_secs_f64() * 1000.0;
            if !on_npu {
                stats.used_cpu_tail = true;
            }
            if was_on_npu && !on_npu && self.lm_health.is_poisoned() {
                stats.fallback_triggered = true;
                if stats.fallback_fault == 0 {
                    stats.fallback_fault = if step_fault != 0 {
                        step_fault
                    } else {
                        observation::FaultKind::Internal as u8
                    };
                }
            }
        }
        let t_wave = Instant::now();
        let tail_pcm = wave_frag.finish(cpu.pool(), token)?;
        stats.wave_ms += t_wave.elapsed().as_secs_f64() * 1000.0;
        if !tail_pcm.is_empty() {
            check_ming_pcm(&tail_pcm)?;
            stats.record_pcm(&tail_pcm);
            on_pcm(&tail_pcm)?;
        }
        self.sync_leased_scratch_bytes(state);
        Ok(())
    }
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
