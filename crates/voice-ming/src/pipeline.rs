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
        observation::set_graphs_progress(0, 20);
        let step = {
            let _phase = observation::enter(observation::Phase::OpenMingDit);
            AcousticStep::open(backend, graphs, pkg.model_fingerprint, hint)?
        };
        let wave = {
            let _phase = observation::enter(observation::Phase::OpenMingWave);
            Arc::new(Wave::open(pkg, backend, graphs, hint)?)
        };
        let prefill = {
            let _phase = observation::enter(observation::Phase::OpenMingPrefill);
            prefill::Prefill::open(backend, graphs, pkg.model_fingerprint, hint)?
        };
        let decode = {
            let _phase = observation::enter(observation::Phase::OpenMingDecode);
            decode::Decode::open(
                backend,
                graphs,
                pkg.model_fingerprint,
                decode_perf_hint(hint),
            )?
        };
        observation::set_graphs_progress(20, 20);
        Ok(Self {
            step,
            prefill,
            decode,
            wave,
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
        let worker = std::thread::Builder::new()
            .name("ming".into())
            .spawn(move || {
                let _permit = permit;
                let run = || -> Result<(), TtsError> {
                    let cpu = PoolCpuBackend::new(&pool);
                    let clamped_rate = req.clamped_rate();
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
                        let decode_hint = if eco {
                            PerfHint::Eco
                        } else {
                            decode_perf_hint(base_hint)
                        };
                        wave_frag.reset();
                        wave_frag.set_perf_hint(active_hint);
                        wave_frag.set_early_first_window(piece_idx == 0);
                        let mut emit_bytes =
                            |bytes: Vec<u8>| tx.send(StreamItem::PcmBytes(bytes), &token);
                        let mut emit_pcm = |samples_44k: &[f32]| -> Result<(), TtsError> {
                            boundary.push_native(samples_44k, 0.0, &mut obs, &mut emit_bytes)
                        };
                        resident.generate_streaming(
                            lm,
                            &cpu,
                            state_lease.state_mut(),
                            &mut wave_frag,
                            &req.voice_id,
                            &piece.spoken,
                            &mut rng,
                            active_hint,
                            decode_hint,
                            &token,
                            &mut emit_pcm,
                        )?;
                        boundary.finish_chunk(
                            piece.break_after,
                            clamped_rate,
                            0.0,
                            &mut obs,
                            &mut emit_bytes,
                        )?;
                    }
                    Ok(())
                };
                let end = match run() {
                    Ok(()) => StreamItem::Done,
                    Err(e) => StreamItem::Error(e),
                };
                let _ = tx.send(end, &token);
            })
            .map_err(|e| TtsError::Internal(e.to_string()))?;
        Ok(Box::new(WorkerPcmStream::new(rx, cancel, worker, budget)))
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
            if pos < cap {
                return self
                    .decode
                    .step(&mut state.decode, x, pos, decode_hint, token);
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
        let prompt = lm.prompt_for(voice_id, text)?;
        let cap = self.decode.capacity();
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
        let mut hidden = self
            .prefill
            .run(voice_id, &prompt, lm, cpu, state, hint, token)?;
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
        let prompt_len = state.cache.len();
        let mut on_npu = if prompt_len <= cap {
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
            let z = self
                .step
                .advance_flow_with_params(&cond, &prev, noise, &params, token)?;
            let ready_pcm = wave_frag.push_frame(z, cpu.pool(), token)?;
            if !ready_pcm.is_empty() {
                on_pcm(&ready_pcm)?;
            }
            if stop && i > 3 {
                break;
            }
            if i == 639 {
                return Err(TtsError::Internal("Ming stop not reached".into()));
            }
            let next = self
                .step
                .advance_feedback_with_params(&z, &params, token)?;
            prev = z;
            hidden = self.step_lm(lm, cpu, state, next, &mut on_npu, decode_hint, token)?;
        }
        let tail_pcm = wave_frag.finish(cpu.pool(), token)?;
        if !tail_pcm.is_empty() {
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
