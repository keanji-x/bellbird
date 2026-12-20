use super::{
    backbone::{Backbone, State},
    wave::{Fragment, Wave},
    *,
};
use crate::{
    factory::{OutputMode, TtsFactory},
    text_frontend::{split_with_ranges_budget, ChunkBudget},
    VoicePipeline,
};
use std::{
    any::Any,
    path::PathBuf,
    sync::{atomic::AtomicU8, mpsc, Mutex},
    time::{Duration, Instant},
};
use voice_contract::{SynthesisRequest, ThermalLevel, VoiceInfo};
use voice_hal::{
    adpf::AdpfHintSession, f32_to_pcm16_le, ClusterRole, ClusterThreadPool, SonicTimeScaler,
};
use voice_nn::{resample::StreamingResampler, CpuBackend, SplitMix64};
use voice_runtime::{
    profile::Stage,
    stream::{StreamItem, StreamSender, WorkerPermit, STREAM_CHANNEL_CAPACITY},
    *,
};

/// Maximum steady-state Perf-cluster threads for the 24-layer B=1 dense backbone.
const MING_LM_MAX_THREADS: usize = 6;
/// Intra-step spin window (~120–200 µs) keeping workers lock-free across layer barriers
/// while still parking cleanly during the ~20 ms NPU acoustic phase.
const MING_INTRA_STEP_SPIN_ITERS: usize = 60_000;
/// ADPF per-step CPU target duration to keep the Perf cluster clocked up between NPU calls.
const MING_ADPF_STEP_TARGET: Duration = Duration::from_millis(8);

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
        if pkg.metadata.voices.len() != 1
            || pkg.metadata.sample_rate != 44100
            || pkg.metadata.voices[0].voice_id.is_empty()
        {
            return Err(TtsError::InvalidModel(
                "Ming dense expects one IP voice and 44100 Hz".into(),
            ));
        }
        let (backend, graphs) =
            PluginAccelBackend::required(&req.device.npu, &req.config.accel, req.cache_dir, "qnn")?;
        let pool = ClusterThreadPool::for_role(
            req.device,
            ClusterRole::PerfSteady,
            Some(MING_LM_MAX_THREADS),
        );
        pool.set_spin_iters(MING_INTRA_STEP_SPIN_ITERS);
        let model = MingPipeline {
            weights: Arc::new(CpuWeights::try_new(pkg, |p| Backbone::load(p))?),
            backend,
            graphs,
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
        MemoryFootprint {
            mmap_bytes: self.weights.borrow_owner().file_size_bytes() as u64,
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
    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        _: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if req.voice_id != self.weights.borrow_owner().metadata.voices[0].voice_id {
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
        let pool = self.pool.clone();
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
                    let _ = pool.pin_caller_slot();
                    let adpf = AdpfHintSession::try_new(
                        &pool.worker_tids_with_caller(),
                        MING_ADPF_STEP_TARGET,
                    );
                    let cpu = CpuBackend::pool_only(&pool);
                    let sonic = SonicTimeScaler::new(rate as usize);
                    let mut resampler = StreamingResampler::new(44100, rate);
                    let mut wave = DecoderSession::new(
                        None,
                        || Box::new(Fragment(resident.wave.clone())),
                        3528,
                        Stage::AudioVae,
                    )?;
                    let lm = weights.borrow_dependent();
                    let mut state = State::default();
                    let mut rng = SplitMix64::new(1234);
                    let clamped_rate = req.clamped_rate();
                    for piece in split_with_ranges_budget(req.text.trim(), READING_BUDGET) {
                        if token.is_cancelled() {
                            return Err(TtsError::Cancelled);
                        }
                        let frames = resident.generate(
                            lm,
                            &cpu,
                            &mut state,
                            &piece.spoken,
                            &mut rng,
                            adpf.as_ref(),
                            &token,
                        )?;
                        wave.reset();
                        let samples = wave.decode(&frames, frames.len(), &pool, &token)?;
                        let pcm = resampler.convert(&samples, true);
                        let scaled = sonic.process(&pcm, clamped_rate);
                        let mut bytes = vec![0; scaled.len() * 2];
                        f32_to_pcm16_le(&scaled, &mut bytes);
                        tx.send(StreamItem::PcmBytes(bytes), &token)?;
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

impl Resident {
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &self,
        lm: &Backbone<'_>,
        cpu: &CpuBackend<'_>,
        state: &mut State,
        text: &str,
        rng: &mut SplitMix64,
        adpf: Option<&AdpfHintSession>,
        token: &CancelToken,
    ) -> Result<Vec<Latent>, TtsError> {
        let prompt = lm.prompt(text)?;
        let mut hidden = if let Some(pre) = &self.prefill {
            pre.run(&prompt, lm, cpu, state, token)?
        } else {
            // CPU-only prefill can retain the fixed prefix of this stream's IP voice.
            state.cache.truncate(lm.prefix_len());
            [0.; 896]
        };
        // Prompts longer than the fixed window continue at the first unprocessed token.
        for x in prompt.into_iter().skip(state.cache.len()) {
            hidden = lm.step(cpu, state, x, token)?;
        }
        let mut frames = Vec::new();
        let mut prev = [0.; 64];
        for i in 0..640 {
            let (cond, stop) = lm.condition(cpu, hidden);
            let mut noise = [0.; 64];
            for pair in noise.as_chunks_mut::<2>().0 {
                let r = (-2. * rng.next_uniform_open().ln()).sqrt();
                let (s, c) = (std::f64::consts::TAU * rng.next_uniform_open()).sin_cos();
                pair[0] = (r * c) as f32;
                pair[1] = (r * s) as f32;
            }
            let z = self.step.advance_flow(&cond, &prev, noise, token)?;
            frames.push(z);
            if stop && i > 3 {
                break;
            }
            if i == 639 {
                return Err(TtsError::Internal("Ming stop not reached".into()));
            }
            let next = self.step.advance_feedback(&z, token)?;
            prev = z;
            let step_start = Instant::now();
            hidden = lm.step(cpu, state, next, token)?;
            if let Some(session) = adpf {
                session.report_actual(step_start.elapsed());
            }
        }
        Ok(frames)
    }
}
