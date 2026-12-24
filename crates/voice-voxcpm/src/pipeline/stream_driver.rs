//! Pull-mode streaming synthesis worker orchestration extracted from `pipeline::mod`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use voice_contract::{CancelToken, ThermalLevel, TtsError, VoiceInfo};
use voice_hal::{ClusterThreadPool, DeviceProfile};
use voice_models::text_frontend::{split_with_ranges_budget, ChunkBudget, Sentence};
use voice_models::voice_store::AnchorOrigin;
use voice_models::INTER_SENTENCE_PAUSE_MS;
use voice_runtime::accel::{AccelOffloadConfig, PerfHint};
use voice_runtime::decoder::DecoderFactory;
use voice_runtime::diagnostics;
use voice_runtime::observation::{self, enter, Phase};
use voice_runtime::package::QttsContainer;
use voice_runtime::stream::{StreamItem, StreamSender, WorkerPermit};
use crate::scheduler::stream::{current_level, StreamPolicy, StreamPools, ThermalBackoff};
use voice_runtime::VocoderPrecision;

use super::anchor::{prepare_design_anchor, ColdAnchorEnv, VoiceAnchorMode};
use super::custom_voices::{resolve_custom_voice_prompt, CustomVoiceResolveCtx};
use super::pause_policy::{effective_pause_scale_rate, select_sentence_control_for_mode};
use super::recovery::{can_retry_cpu, has_cpu_modules, join_stages, FailureStage};
use super::resident::{
    ensure_prompt_embeds_cached, recover_prepared_resident, BuiltinAnchorGate, EmbedCacheCtx,
    PreparedVox, ResidentRecoveryCtx,
};
use super::vocoder_worker::{run_vocoder_worker, VocMsg, VocoderError, VocoderWorkerCtx};
use super::{send_item_cancellable, BuiltinAnchorCtx, VoxCpm15Pipeline};
use crate::profile::{Stage, StageTimer};
use crate::{VoxCpm15Engine, VoxCpmGenerateConfig, VoxCpmSharedCache, VoxCpmVoicePrompt, VOCODER_JOB_QUEUE_CAPACITY};

pub(super) struct StreamJob {
    pub(super) permit: WorkerPermit,
    pub(super) tx: StreamSender,
    pub(super) cancel: CancelToken,
    pub(super) started: Instant,
    pub(super) checking: bool,
    pub(super) text: String,
    pub(super) fallback_control: Option<String>,
    pub(super) speech_rate: f32,
    pub(super) voice_id: String,
    pub(super) is_custom_voice: bool,
    pub(super) anchor_mode: VoiceAnchorMode,
    pub(super) builtin_voice_info: Option<VoiceInfo>,
    pub(super) prompt_key: String,
    pub(super) initial_prompt: Option<(u64, VoxCpmVoicePrompt)>,
    pub(super) decoder_factory: Option<DecoderFactory<[f32]>>,
    pub(super) prepared: Arc<std::sync::RwLock<Option<Arc<PreparedVox>>>>,
    pub(super) residency_lock: Arc<std::sync::Mutex<()>>,
    pub(super) npu_only: bool,
    pub(super) cache_dir: PathBuf,
    pub(super) accel_cfg: AccelOffloadConfig,
    pub(super) staged_backends: Option<Vec<(String, PathBuf)>>,
    pub(super) npu_reinit_attempts: Arc<AtomicUsize>,
    pub(super) htp_perf_hint: PerfHint,
    pub(super) vocoder_precision: VocoderPrecision,
    pub(super) shared: Arc<VoxCpmSharedCache>,
    pub(super) voices_dir: Arc<std::sync::RwLock<Option<PathBuf>>>,
    pub(super) custom_digests: Arc<std::sync::RwLock<HashMap<String, [u8; 16]>>>,
    pub(super) builtin_anchor_lock: Arc<BuiltinAnchorGate>,
    pub(super) encode_gate: Arc<BuiltinAnchorGate>,
    pub(super) has_audio_encoder: bool,
    pub(super) profile: DeviceProfile,
    pub(super) status: Arc<AtomicU8>,
    pub(super) output_hz: u32,
    pub(super) trace: observation::Observation,
}

type PromptAndAudit = (Option<(u64, VoxCpmVoicePrompt)>, Option<(u64, Vec<Vec<f32>>)>);

impl StreamJob {
    pub(super) fn run(mut self) {
        let _permit = &self.permit;
        if self.cancel.is_cancelled() {
            return;
        }
        let mut initial_prompt_backup = self.initial_prompt.clone();
        let mut fallback_triggered = false;
        let mut fallback_fault: u8 = 0;
        let mut fallback_stage = None;
        let mut last_backend_label = String::from("cpu");
        let mut last_profile_label = String::from("CpuOnly");
        let mut last_ar_threads = 0usize;
        let mut last_voc_threads = 0usize;
        let mut last_perf_hint = self.htp_perf_hint;
        let mut last_prefill_pulse = false;
        let total_pcm_samples = Arc::new(AtomicUsize::new(0));
        let _check = self.checking.then(observation::public_check);
        let _scope = self.trace.attach();

        let final_res: Result<(), TtsError> = 'attempt: {
            for attempt in 0..2 {
                if self.cancel.is_cancelled() {
                    break 'attempt Err(TtsError::Cancelled);
                }
                last_prefill_pulse = false;
                let bind_start = Instant::now();
                let (resident, reused) = match recover_prepared_resident(&ResidentRecoveryCtx {
                    prepared: &self.prepared,
                    residency_lock: &self.residency_lock,
                    npu_only: self.npu_only,
                    cache_dir: &self.cache_dir,
                    accel_cfg: &self.accel_cfg,
                    staged_backends: self.staged_backends.as_deref(),
                    npu_reinit_attempts: &self.npu_reinit_attempts,
                    profile: &self.profile,
                    shared: &self.shared,
                    vocoder_precision: self.vocoder_precision,
                }) {
                    Ok(pair) => pair,
                    Err(e) => {
                        self.trace.update(|s| {
                            s.catalog = observation::Catalog::latest();
                            s.speed = (self.speech_rate * 100.0).round() as u32;
                            s.scaler = (self.speech_rate - 1.0).abs() >= 1e-3;
                        });
                        break 'attempt Err(e);
                    }
                };
                let bind_us = bind_start.elapsed().as_micros();
                let container = &resident.borrow_owner().0;
                let eng = resident.borrow_dependent();
                let exec_profile = eng.execution_profile();
                if attempt > 0 && exec_profile.uses_accel() {
                    break 'attempt Err(TtsError::Internal(
                        "VoxCPM resident changed during CPU recovery".into(),
                    ));
                }
                let uses_accel = exec_profile.uses_accel();
                let policy = StreamPolicy::new(&self.profile, exec_profile, eng.dims.is_v2);
                let mut heat = ThermalBackoff::default();
                last_backend_label = eng.loc_dit_backend_name().to_string();
                last_profile_label = format!("{exec_profile:?}");

                let mut pools = StreamPools::new(&self.profile, policy, self.thermal_level(), false);
                last_ar_threads = pools.ar.num_threads();
                last_voc_threads = pools.voc_threads();

                let chunk_budget = ChunkBudget::for_lm_max_seq(eng.external_lm_max_seq());
                let sentences = StageTimer::new(Stage::Frontend, "cpu")
                    .measure(|| split_with_ranges_budget(&self.text, chunk_budget));
                diagnostics::log(|| {
                    format!(
                        "stage=vox sentences={} budget={chunk_budget:?} reused={reused} bind_us={bind_us}",
                        sentences.len()
                    )
                });
                if sentences.is_empty() {
                    break 'attempt Ok(());
                }

                let anchor = enter(Phase::AnchorInit);
                let anchor_start = Instant::now();
                let setup_ms = self.started.elapsed().as_secs_f64() * 1000.;
                self.trace.update(|s| {
                    s.catalog = eng.catalog;
                    s.speed = (self.speech_rate * 100.0).round() as u32;
                    s.scaler = (self.speech_rate - 1.0).abs() >= 1e-3;
                });

                let emitted_any_pcm = Arc::new(AtomicBool::new(false));
                let npu_only = self.npu_only;
                let cancel_check = self.cancel.clone();
                let trace = self.trace.clone();
                let mut try_fallback = |stage: FailureStage, err: &TtsError| -> bool {
                    if !exec_profile.uses_accel() || attempt != 0 {
                        return false;
                    }
                    let cpu_available = !npu_only && has_cpu_modules(container);
                    if !can_retry_cpu(
                        stage,
                        err,
                        &resident.borrow_owner().2,
                        &cancel_check,
                        &trace,
                        emitted_any_pcm.load(Ordering::Acquire),
                        cpu_available,
                    ) {
                        return false;
                    }
                    fallback_triggered = true;
                    fallback_stage = Some(stage);
                    let backend_safe = diagnostics::sanitize_label(&last_backend_label);
                    let fault = trace.update(|s| {
                        s.record_fault(observation::Fault::from_tts_error(None, err));
                        s.fault
                    });
                    fallback_fault = fault.kind as u8;
                    let op = fault.op.map_or(0, observation::Op::id);
                    diagnostics::emit_kv(|| {
                        format!(
                            "ev=fallback t_ms={} stage=vox_fallback origin={stage:?} op={op} backend={backend_safe} fault={fallback_fault} action=retry_cpu_only",
                            diagnostics::mono_ms(),
                        )
                    });
                    true
                };

                let (active_prompt, audit) = match self.resolve_active_prompt(
                    container,
                    eng,
                    &pools.ar,
                    policy.hints(self.htp_perf_hint, self.speech_rate, self.thermal_level(), false, &mut heat).0,
                    (anchor, anchor_start, setup_ms),
                ) {
                    Ok(pair) => pair,
                    Err(e) => {
                        if try_fallback(FailureStage::Anchor, &e) {
                            drop(resident);
                            self.initial_prompt = initial_prompt_backup.clone();
                            self.reset_trace_for_retry();
                            continue;
                        }
                        break 'attempt Err(e);
                    }
                };

                // A cold anchor may have just been created. Keep that exact
                // version even if another stream updates the shared cache.
                if attempt == 0 && initial_prompt_backup.is_none() {
                    initial_prompt_backup = active_prompt.clone();
                }
                let (patch_tx, patch_rx) = mpsc::sync_channel::<VocMsg>(VOCODER_JOB_QUEUE_CAPACITY);
                let failed = Arc::new(AtomicBool::new(false));
                let failed_voc = Arc::clone(&failed);
                let ar_done_flag = AtomicBool::new(false);

                let res = std::thread::scope(|s| {
                    let voc_ctx = VocoderWorkerCtx {
                        audio_vae: &eng.audio_vae,
                        factory: self.decoder_factory.as_ref(),
                        voc_pool: Arc::clone(&pools.voc),
                        patch_rx,
                        tx: self.tx.clone(),
                        cancel: self.cancel.clone(),
                        failed: failed_voc,
                        ar_done: &ar_done_flag,
                        profile: &self.profile,
                        status: &self.status,
                        uses_accel,
                        buffer_short_start: policy.tuned
                            && self.htp_perf_hint == PerfHint::Balanced
                            && policy.requested_hint(self.htp_perf_hint, self.speech_rate) == PerfHint::Sustained,
                        p_frames: eng.dims.patch_size,
                        native_sr: eng.dims.sample_rate,
                        output_hz: self.output_hz,
                        speech_rate: self.speech_rate,
                        started: self.started,
                        trace: &self.trace,
                        audit,
                        anchor_cache: &self.shared,
                        anchor_key: &self.prompt_key,
                        emitted_any_pcm: Arc::clone(&emitted_any_pcm),
                        total_pcm_samples: Arc::clone(&total_pcm_samples),
                    };
                    let voc_handle = s.spawn(move || run_vocoder_worker(voc_ctx));

                    let ar_res = self.run_ar_loop(
                        eng,
                        &sentences,
                        active_prompt,
                        &mut pools,
                        &patch_tx,
                        &mut heat,
                        (&mut last_perf_hint, &mut last_prefill_pulse),
                    );
                    last_ar_threads = pools.ar.num_threads();
                    last_voc_threads = pools.voc_threads();
                    if ar_res.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    drop(pools);
                    ar_done_flag.store(true, Ordering::Release);
                    drop(patch_tx);

                    let voc_res = voc_handle.join().unwrap_or_else(|_| {
                        Err(VocoderError::Worker(TtsError::Internal(
                            "AudioVAE thread panicked".into(),
                        )))
                    });
                    join_stages(ar_res, voc_res)
                });

                match res {
                    Ok(()) => break 'attempt Ok(()),
                    Err((stage, e)) => {
                        if try_fallback(stage, &e) {
                            drop(resident);
                            self.initial_prompt = initial_prompt_backup.clone();
                            self.reset_trace_for_retry();
                            continue;
                        }
                        break 'attempt Err(e);
                    }
                }
            }
            Err(TtsError::Internal("VoxCPM stream exceeded fallback retry budget".into()))
        };

        let wall_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        let samples = total_pcm_samples.load(Ordering::Acquire);
        let audio_ms = if self.output_hz > 0 {
            (samples as f64) * 1000.0 / (self.output_hz as f64)
        } else {
            0.0
        };
        let rtf = if audio_ms > 0.0 {
            wall_ms / audio_ms
        } else {
            0.0
        };
        let ttfa_ms = self.trace.update(|s| s.first_emit_ms.unwrap_or(-1.0));
        let backend_safe = diagnostics::sanitize_label(&last_backend_label);
        diagnostics::log(|| {
            format!(
                "stage=vox_stream backend={backend_safe} profile={last_profile_label} ar_threads={last_ar_threads} voc_threads={last_voc_threads} perf_hint={last_perf_hint:?} prefill_pulse={last_prefill_pulse} ttfa_ms={ttfa_ms:.1} wall_ms={wall_ms:.1} audio_ms={audio_ms:.1} rtf={rtf:.3} fallback_triggered={fallback_triggered} fault={fallback_fault} fallback_stage={fallback_stage:?}"
            )
        });

        match final_res {
            Ok(()) => {
                let _ = send_item_cancellable(&self.tx, StreamItem::Done, &self.cancel);
            }
            Err(e) => {
                self.trace.update(|s| {
                    s.record_fault(observation::Fault::from_tts_error(None, &e));
                });
                let _ = send_item_cancellable(&self.tx, StreamItem::Error(e), &self.cancel);
            }
        }
    }

    fn reset_trace_for_retry(&self) {
        self.trace.update(|s| {
            s.prefill = 0.0;
            s.lm = 0.0;
            s.dit = 0.0;
            s.vae = 0.0;
            s.patches = 0;
            s.eos = false;
            s.limit = false;
            s.latent_peak = 0.0;
            s.tail_peak = 0.0;
            s.latent_bad = 0;
            s.anchor_failed = false;
            // The first fault (including its subgraph) survives CPU recovery.
            s.first_patch_ms = None;
            s.first_emit_ms = None;
            s.metrics = Default::default();
        });
    }

    #[inline]
    fn thermal_level(&self) -> ThermalLevel {
        current_level(&self.status)
    }

    fn resolve_active_prompt(
        &mut self,
        container: &QttsContainer,
        eng: &VoxCpm15Engine<'_>,
        ar_pool: &ClusterThreadPool,
        anchor_perf_hint: PerfHint,
        anchor_timing: (observation::Guard, Instant, f64),
    ) -> Result<PromptAndAudit, TtsError> {
        let (anchor, anchor_start, setup_ms) = anchor_timing;
        let is_styled_voice_design = self.anchor_mode == VoiceAnchorMode::VoiceDesignPreview
            && !self.is_custom_voice
            && super::super::is_style_prompt_cache_key(&self.prompt_key);
        let mut active_prompt = self.initial_prompt.take();

        if active_prompt.is_none() && self.is_custom_voice {
            active_prompt = Some(resolve_custom_voice_prompt(
                &self.voice_id,
                &CustomVoiceResolveCtx {
                    cache_dir: &self.cache_dir,
                    container,
                    has_audio_encoder: self.has_audio_encoder,
                    eng,
                    ar_pool,
                    shared: &self.shared,
                    voices_dir: &self.voices_dir,
                    custom_digests: &self.custom_digests,
                    encode_gate: &self.encode_gate,
                    perf_hint: anchor_perf_hint,
                },
                &self.cancel,
            )?);
        } else if active_prompt.is_none() {
            let Some(ref b_voice) = self.builtin_voice_info else {
                return Err(TtsError::UnknownVoice(self.voice_id.clone()));
            };
            // The anchor has its own AR loop. Never attribute its EOS, tensors,
            // or patches to the caller, even if it fails before publication.
            let cold = observation::Observation::default();
            let nested = cold.attach();
            let result = if is_styled_voice_design {
                self.resolve_designed_anchor(
                    b_voice,
                    container,
                    eng,
                    ar_pool,
                    anchor_perf_hint,
                )
            } else {
                VoxCpm15Pipeline::ensure_builtin_prompt_locked(
                    b_voice,
                    &BuiltinAnchorCtx {
                        container,
                        cache_dir: &self.cache_dir,
                        has_audio_encoder: self.has_audio_encoder,
                        eng,
                        ar_pool,
                        shared: &self.shared,
                        voices_dir: &self.voices_dir,
                        builtin_anchor_lock: &self.builtin_anchor_lock,
                        encode_gate: &self.encode_gate,
                        perf_hint: anchor_perf_hint,
                        thermal_status: Some(&self.status),
                    },
                    &self.cancel,
                )
            };
            drop(nested);
            self.trace.update(|s| {
                s.anchor_health = cold.update(|a| a.anchor_health);
                s.anchor_ms = anchor_start.elapsed().as_secs_f64() * 1000.;
                s.anchor_failed = result.is_err();
                if let Err(ref err) = result {
                    let cold_fault = cold.update(|a| a.fault);
                    s.record_fault(if cold_fault.kind != observation::FaultKind::None {
                        cold_fault
                    } else {
                        observation::Fault::from_tts_error(None, err)
                    });
                }
                s.setup_ms = Some(setup_ms);
                s.kind = if is_styled_voice_design {
                    AnchorOrigin::Designed
                } else {
                    AnchorOrigin::ColdGen
                } as u8;
            });
            active_prompt = Some(result?);
        }

        self.trace.update(|s| {
            s.setup_ms = Some(setup_ms);
            s.anchor_ms = anchor_start.elapsed().as_secs_f64() * 1000.;
            if let Some((version, prompt)) = &mut active_prompt {
                if let Some(health) = s.anchor_health {
                    self.shared.store_health(&self.prompt_key, *version, health);
                } else {
                    s.anchor_health = self.shared.health(&self.prompt_key, *version);
                }
                s.anchor_patches = prompt.prompt_patches.len();
                s.kind = prompt.origin as u8;
                if self.checking {
                    prompt.cached_feat_embeds = None;
                }
            }
        });
        drop(anchor);
        if self.checking
            && !matches!(
                active_prompt.as_ref().map(|(_, p)| p.origin),
                Some(AnchorOrigin::Bundled | AnchorOrigin::ColdGen)
            )
        {
            return Err(TtsError::InvalidModel("public anchor unavailable".into()));
        }
        let audit = if self.checking {
            active_prompt
                .as_ref()
                .map(|(version, prompt)| (*version, prompt.prompt_patches.clone()))
        } else {
            None
        };
        Ok((active_prompt, audit))
    }

    fn resolve_designed_anchor(
        &self,
        b_voice: &VoiceInfo,
        container: &QttsContainer,
        eng: &VoxCpm15Engine<'_>,
        ar_pool: &ClusterThreadPool,
        anchor_perf_hint: PerfHint,
    ) -> Result<(u64, VoxCpmVoicePrompt), TtsError> {
        let _anchor_guard = self.builtin_anchor_lock.lock_cancellable(&self.cancel)?;
        if let Some(existing) = self.shared.get_prompt_snapshot(&self.prompt_key) {
            return Ok(existing);
        }
        let control = self
            .fallback_control
            .as_deref()
            .expect("style key requires control");
        let (prompt, audio) = prepare_design_anchor(
            b_voice,
            control,
            &ColdAnchorEnv {
                container,
                has_audio_encoder: self.has_audio_encoder,
                eng,
                ar_pool,
                encode_gate: &self.encode_gate,
                perf_hint: anchor_perf_hint,
                thermal_status: Some(&self.status),
            },
            &self.cancel,
        )?;
        self.shared
            .publish_anchor(&self.prompt_key, prompt, audio)
            .map(|(version, prompt, _)| (version, prompt))
            .ok_or_else(|| TtsError::InvalidArgument("invalid design key".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ar_loop(
        &self,
        eng: &VoxCpm15Engine<'_>,
        sentences: &[Sentence],
        mut active_prompt: Option<(u64, VoxCpmVoicePrompt)>,
        pools: &mut StreamPools,
        patch_tx: &mpsc::SyncSender<VocMsg>,
        heat: &mut ThermalBackoff,
        telemetry: (&mut PerfHint, &mut bool),
    ) -> Result<(), TtsError> {
        let (last_perf_hint, last_prefill_pulse) = telemetry;
        let mut prev_pause_ms = INTER_SENTENCE_PAUSE_MS as u32;
        let mut prev_pause_scale_rate = self.speech_rate;

        for (s_idx, sentence_obj) in sentences.iter().enumerate() {
            if self.cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            if s_idx > 0
                && patch_tx
                    .send(VocMsg::SentenceBreak {
                        pause_ms: prev_pause_ms,
                        scale_rate: prev_pause_scale_rate,
                    })
                    .is_err()
            {
                return Err(TtsError::Cancelled);
            }
            let sentence = &sentence_obj.spoken;
            let lvl = self.thermal_level();
            pools.refresh(&self.profile, lvl);
            let ar_pool = &pools.ar;
            if active_prompt.is_none() && !self.is_custom_voice {
                active_prompt = self.shared.get_prompt_snapshot(&self.prompt_key);
            }
            let (perf_hint, prefill_perf_hint) = pools.policy.hints(
                self.htp_perf_hint, self.speech_rate, lvl, s_idx == 0, heat,
            );
            diagnostics::log(|| format!(
                "stage=vox_schedule sentence={s_idx} tuned={} thermal={lvl:?} decode={perf_hint:?} prefill={prefill_perf_hint:?} ar={:?} voc_threads={}",
                pools.policy.tuned, ar_pool.active_core_ids(), pools.voc_threads(),
            ));
            *last_perf_hint = perf_hint;
            *last_prefill_pulse |= prefill_perf_hint.is_some();

            // Lazily pre-encode `LocEnc` embeddings once for disk-loaded `.bbvoice`
            // anchors/characters so all subsequent sentences skip `LocEnc` and hit KV cache.
            if let Some((prompt_version, ref mut pr)) = active_prompt {
                ensure_prompt_embeds_cached(
                    &self.prompt_key,
                    prompt_version,
                    pr,
                    &EmbedCacheCtx {
                        eng,
                        ar_pool,
                        shared: &self.shared,
                        perf_hint,
                    },
                    &self.cancel,
                )?;
            }

            let sent_pause_ms = sentence_obj.break_after.default_pause_ms();
            let sent_control = select_sentence_control_for_mode(
                self.anchor_mode,
                self.is_custom_voice,
                self.fallback_control.as_deref(),
            );
            self.trace.update(|s| s.style |= sent_control.is_some());
            prev_pause_ms = sent_pause_ms;
            prev_pause_scale_rate = effective_pause_scale_rate(
                self.speech_rate,
                eng.dims.is_v2,
                sent_control.as_deref(),
            );

            let cfg = VoxCpmGenerateConfig {
                text: sentence.clone(),
                retry_badcase: false, // Streaming mode yields immediately
                seed: 42u64.wrapping_add(s_idx as u64),
                prompt: active_prompt.as_ref().map(|(_, p)| p.clone()),
                perf_hint,
                prefill_perf_hint,
                style_control: sent_control,
                ..Default::default()
            };
            let mut emitted_patches = 0usize;
            eng.generate_latents_with_thermal(
                ar_pool,
                &cfg,
                &self.cancel,
                Some(&self.status),
                heat,
                |_idx, patch| {
                    if s_idx == 0 && emitted_patches == 0 {
                        self.trace.update(|s| {
                            s.first_patch_ms = Some(self.started.elapsed().as_secs_f64() * 1000.)
                        });
                    }
                    emitted_patches += 1;
                    if patch_tx.send(VocMsg::Patch(patch.to_vec())).is_err() {
                        return Err(TtsError::Cancelled);
                    }
                    Ok(())
                },
            )?;
        }
        Ok(())
    }
}
