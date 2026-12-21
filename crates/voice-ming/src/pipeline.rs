use super::{
    backbone::{Backbone, State},
    wave::{Fragment, Wave},
    *,
};
use voice_models::{
    factory::{OutputMode, TtsFactory},
    text_frontend::{split_with_ranges_budget, ChunkBudget},
    PipelineDiagnostics, VoicePipeline,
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
use voice_hal::{
    adpf::query_thermal_headroom, dsp::SonicStreamScaler, f32_to_pcm16_le, ClusterRole,
    ClusterThreadPool, DeviceProfile,
};
use voice_nn::{resample::StreamingResampler, CpuBackend, SplitMix64};
use voice_runtime::{
    stream::{StreamItem, StreamSender, WorkerPermit, STREAM_CHANNEL_CAPACITY},
    thermal::thermal_max_threads,
    *,
};

/// Default Perf-cluster thread cap for the B=1 dense backbone (matching `ClusterThreadPool`
/// steady-state defaults while staying within the live OS `cpuset` / `core_ctl` core count).
const MING_LM_MAX_THREADS: usize = 6;
/// Standard short spin budget (~25–50 µs, matching `ClusterThreadPool` default) so layer
/// barriers stay lock-free without burning CPU during the ~18 ms NPU acoustic phase.
const MING_NORMAL_SPIN_ITERS: usize = 12_000;
/// Fixed public self-check phrase shared with VoxCPM2 diagnostics (never accepts user text).
const PUBLIC_SELF_CHECK_TEXT: &str = "清晨的阳光照进窗台，小鸟在树上轻轻歌唱。";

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
        text: PUBLIC_SELF_CHECK_TEXT.into(),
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
    prefill: Option<prefill::Prefill>,
    wave: Arc<Wave>,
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
                r.wave.heap_bytes() + r.prefill.as_ref().map_or(0, |p| p.cached_prefix_bytes())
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
            let step = AcousticStep::open(
                &self.backend,
                &self.graphs,
                pkg.model_fingerprint,
                self.hint,
            )?;
            let wave = Arc::new(Wave::open(pkg, &self.backend, &self.graphs, self.hint)?);
            let prefill = prefill::Prefill::open(
                &self.backend,
                &self.graphs,
                pkg.model_fingerprint,
                self.hint,
            )?;
            *slot = Some(Arc::new(Resident {
                step,
                wave,
                prefill,
            }));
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
                    let cpu = CpuBackend::pool_only(&pool);
                    let mut resampler = StreamingResampler::new(44100, rate);
                    let mut wave_frag = Fragment::new(resident.wave.clone(), base_hint);
                    let lm = weights.borrow_dependent();
                    let mut state = State::default();
                    let mut rng = SplitMix64::new(lm.default_seed());
                    let clamped_rate = req.clamped_rate();
                    let use_scaler = (clamped_rate - 1.0).abs() >= 1e-3;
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
                        pool.set_spin_iters(if eco { 0 } else { MING_NORMAL_SPIN_ITERS });
                        let thread_cap = thermal_max_threads(effective_thermal, hot)
                            .min(MING_LM_MAX_THREADS)
                            .min(live_mask.len().max(1));
                        let _cap = if thread_cap < MING_LM_MAX_THREADS {
                            Some(pool.scoped_worker_cap(thread_cap))
                        } else {
                            None
                        };
                        let active_hint = if eco { PerfHint::Eco } else { base_hint };
                        wave_frag.reset();
                        wave_frag.set_perf_hint(active_hint);
                        let mut scaler = SonicStreamScaler::new(rate as usize);
                        let mut emit_pcm = |samples_44k: &[f32], is_final: bool| -> Result<(), TtsError> {
                            if samples_44k.is_empty() && !is_final {
                                return Ok(());
                            }
                            let pcm = resampler.convert(samples_44k, is_final);
                            let scaled: std::borrow::Cow<'_, [f32]> = if use_scaler {
                                let mut s = scaler.push(&pcm, clamped_rate);
                                if is_final {
                                    s.extend_from_slice(&scaler.flush(clamped_rate));
                                }
                                std::borrow::Cow::Owned(s)
                            } else {
                                pcm
                            };
                            if !scaled.is_empty() {
                                let mut bytes = vec![0; scaled.len() * 2];
                                f32_to_pcm16_le(&scaled, &mut bytes);
                                tx.send(StreamItem::PcmBytes(bytes), &token)?;
                            }
                            Ok(())
                        };
                        resident.generate_streaming(
                            lm,
                            &cpu,
                            &mut state,
                            &mut wave_frag,
                            &req.voice_id,
                            &piece.spoken,
                            &mut rng,
                            active_hint,
                            &token,
                            &mut emit_pcm,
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

    fn public_self_check(&self, thermal: ThermalLevel) -> Result<Box<dyn PcmStream>, TtsError> {
        let req = build_public_self_check_request(&self.weights.borrow_owner().metadata.voices)?;
        self.synthesize_stream(req, CancelToken::new(), thermal)
    }
}

impl Resident {
    #[allow(clippy::too_many_arguments)]
    fn generate_streaming(
        &self,
        lm: &Backbone<'_>,
        cpu: &CpuBackend<'_>,
        state: &mut State,
        wave_frag: &mut Fragment,
        voice_id: &str,
        text: &str,
        rng: &mut SplitMix64,
        hint: PerfHint,
        token: &CancelToken,
        on_pcm: &mut impl FnMut(&[f32], bool) -> Result<(), TtsError>,
    ) -> Result<(), TtsError> {
        let prompt = lm.prompt_for(voice_id, text)?;
        let mut hidden = if let Some(pre) = &self.prefill {
            pre.run(voice_id, &prompt, lm, cpu, state, hint, token)?
        } else {
            // CPU-only prefill can retain the fixed prefix of this stream's IP voice.
            state.cache.truncate(lm.prefix_len_for(voice_id)?);
            [0.; 896]
        };
        // Prompts longer than the fixed window (or CPU-only 8-graph bundles) use batched GEMM
        // prefill so weights are read once across the remaining tokens instead of per token.
        let processed = state.cache.len();
        if processed < prompt.len() {
            hidden = lm.prefill_batch(cpu, state, &prompt[processed..], token)?;
        }
        let params = AccelRunParams::new(1, hint.to_abi());
        let mut prev = [0.; 64];
        for i in 0..640 {
            let (cond, stop) = lm.condition(cpu, hidden)?;
            let mut noise = [0.; 64];
            for pair in noise.as_chunks_mut::<2>().0 {
                let r = (-2. * rng.next_uniform_open().ln()).sqrt();
                let (s, c) = (std::f64::consts::TAU * rng.next_uniform_open()).sin_cos();
                pair[0] = (r * c) as f32;
                pair[1] = (r * s) as f32;
            }
            let z = self
                .step
                .advance_flow_with_params(&cond, &prev, noise, &params, token)?;
            let ready_pcm = wave_frag.push_frame(z, cpu.pool(), token)?;
            if !ready_pcm.is_empty() {
                on_pcm(&ready_pcm, false)?;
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
            hidden = lm.step(cpu, state, next, token)?;
        }
        let tail_pcm = wave_frag.finish(cpu.pool(), token)?;
        on_pcm(&tail_pcm, true)?;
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
        assert_eq!(req.text, "清晨的阳光照进窗台，小鸟在树上轻轻歌唱。");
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
}
