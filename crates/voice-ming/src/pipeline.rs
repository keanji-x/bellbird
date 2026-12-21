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
        atomic::{AtomicU64, AtomicU8, Ordering},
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

struct Resident {
    step: AcousticStep,
    prefill: prefill::Prefill,
    decode: decode::Decode,
    wave: Arc<Wave>,
    /// Reusable per-stream CPU/NPU scratch & KV state so consecutive System TTS requests avoid
    /// reallocating ~22 MB of buffers; automatically freed when `Resident` is dropped on park.
    scratch: Mutex<Option<State>>,
    /// Heap bytes of the currently leased `State` while `scratch` is `None` so
    /// `memory_footprint()` never under-reports active synthesis working buffers.
    leased_scratch_bytes: AtomicU64,
}

impl Resident {
    fn open(
        pkg: &WeightPackage,
        backend: &dyn AccelBackend,
        graphs: &Path,
        hint: PerfHint,
    ) -> Result<Self, TtsError> {
        let step = AcousticStep::open(backend, graphs, pkg.model_fingerprint, hint)?;
        let wave = Arc::new(Wave::open(pkg, backend, graphs, hint)?);
        let prefill = prefill::Prefill::open(backend, graphs, pkg.model_fingerprint, hint)?;
        let decode = decode::Decode::open(
            backend,
            graphs,
            pkg.model_fingerprint,
            decode_perf_hint(hint),
        )?;
        Ok(Self {
            step,
            prefill,
            decode,
            wave,
            scratch: Mutex::new(None),
            leased_scratch_bytes: AtomicU64::new(0),
        })
    }

    fn scratch_heap_bytes(&self) -> u64 {
        let guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map_or_else(
            || self.leased_scratch_bytes.load(Ordering::Acquire),
            State::heap_bytes,
        )
    }

    fn update_leased_scratch_bytes(&self, state: &State) {
        self.leased_scratch_bytes
            .store(state.heap_bytes(), Ordering::Release);
    }
}

struct ScratchLease<'a> {
    slot: &'a Mutex<Option<State>>,
    leased_bytes: &'a AtomicU64,
    state: Option<State>,
}

impl<'a> ScratchLease<'a> {
    fn acquire(resident: &'a Resident) -> Self {
        let mut guard = resident.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = guard.take().unwrap_or_default();
        state.reset();
        resident
            .leased_scratch_bytes
            .store(state.heap_bytes(), Ordering::Release);
        drop(guard);
        Self {
            slot: &resident.scratch,
            leased_bytes: &resident.leased_scratch_bytes,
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
            *guard = Some(state);
            self.leased_bytes.store(0, Ordering::Release);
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
        let (backend, graphs) = PluginAccelBackend::required_any(
            &req.device.npu,
            &req.config.accel,
            req.cache_dir,
            voice_hal::plugin_abi::DEFAULT_PLUGIN_BACKENDS,
        )?;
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

impl VoicePipeline for MingPipeline {
    fn pipeline_name(&self) -> &'static str {
        "ming_dense"
    }
    fn output_sample_rate(&self) -> u32 {
        self.rate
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
            state.decode.export_to_cache(&mut state.cache)?;
            self.update_leased_scratch_bytes(state);
            *on_npu = false;
        }
        lm.step(cpu, state, x, token)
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
        let mut hidden = self
            .prefill
            .run(voice_id, &prompt, lm, cpu, state, hint, token)?;
        let processed = state.cache.len();
        state.decode.ensure_capacity(cap);
        self.update_leased_scratch_bytes(state);
        let mut on_npu = if processed <= cap {
            state.decode.import_from_cache(&state.cache, processed)?;
            true
        } else {
            false
        };
        for &tok in &prompt[processed..] {
            hidden = self.step_lm(lm, cpu, state, tok, &mut on_npu, decode_hint, token)?;
        }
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
        self.update_leased_scratch_bytes(state);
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
        assert_eq!(hdr.len(), 100);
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
        std::fs::write(&qtts_path, buf).unwrap();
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
            scratch: Mutex::new(None),
            leased_scratch_bytes: AtomicU64::new(0),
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
            assert_eq!(
                resident.leased_scratch_bytes.load(Ordering::Acquire),
                initial_bytes
            );

            lease.state_mut().decode.ensure_capacity(decode::CAPACITY + 16);
            grown_bytes = lease.state_mut().heap_bytes();
            assert!(grown_bytes > initial_bytes);
            resident.update_leased_scratch_bytes(lease.state_mut());
            assert_eq!(resident.scratch_heap_bytes(), grown_bytes);
        }
        assert_eq!(resident.leased_scratch_bytes.load(Ordering::Acquire), 0);
        assert_eq!(resident.scratch_heap_bytes(), grown_bytes);

        let _ = std::fs::remove_dir_all(&base);
    }
}
