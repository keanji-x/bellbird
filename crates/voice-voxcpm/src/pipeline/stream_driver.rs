//! Pull-mode streaming synthesis worker orchestration extracted from `pipeline::mod`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use voice_contract::{CancelToken, ProsodyRequest, ProsodyResolver, ThermalLevel, TtsError, VoiceInfo};
use voice_hal::{ClusterRole, ClusterThreadPool, DeviceProfile};
use voice_models::text_frontend::{split_with_ranges_budget, BreakKind, ChunkBudget, Sentence};
use voice_models::voice_store::AnchorOrigin;
use voice_models::INTER_SENTENCE_PAUSE_MS;
use voice_runtime::accel::{AccelOffloadConfig, ExecutionProfile, PerfHint};
use voice_runtime::decoder::DecoderFactory;
use voice_runtime::diagnostics;
use voice_runtime::observation::{self, enter, Phase};
use voice_runtime::package::QttsContainer;
use voice_runtime::stream::{StreamItem, StreamSender, WorkerPermit};
use voice_runtime::thermal;
use voice_runtime::VocoderPrecision;

use super::anchor::{prepare_design_anchor, ColdAnchorEnv, VoiceAnchorMode};
use super::custom_voices::{resolve_custom_voice_prompt, CustomVoiceResolveCtx};
use super::pause_policy::{effective_pause_scale_rate, select_sentence_control_for_mode};
use super::resident::{
    ensure_prompt_embeds_cached, recover_prepared_resident, BuiltinAnchorGate, EmbedCacheCtx,
    PreparedVox, ResidentRecoveryCtx,
};
use super::vocoder_worker::{run_vocoder_worker, VocMsg, VocoderWorkerCtx};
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
    pub(super) active_prosody: Option<Arc<dyn ProsodyResolver>>,
    pub(super) stream_id: u64,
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

struct SentenceProsodyCtx<'a> {
    sentence_obj: &'a Sentence,
    raw_slice: &'a str,
    s_idx: usize,
    lm_offloaded: bool,
    active_prompt: Option<&'a (u64, VoxCpmVoicePrompt)>,
}

type PromptAndAudit = (Option<(u64, VoxCpmVoicePrompt)>, Option<(u64, Vec<Vec<f32>>)>);

pub(super) fn parse_bool_env(name: &str) -> bool {
    voice_runtime::parse_bool_flag(std::env::var(name).ok().as_deref()).unwrap_or(false)
}

pub(super) fn htp_vocoder_threads_override() -> Option<usize> {
    std::env::var("VOICE_VOX_HTP_VOC_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 2))
}

/// Select dedicated non-overlapping Perf-cluster cores for AudioVAE under HTP offload.
///
/// - When cool (`< Severe`) and at least 2 idle Perf cores remain outside `ar_core_ids`,
///   assigns up to 2 idle Perf cores (measured -33% to -37% AudioVAE time on SM8950/V85).
/// - Scales down to 1 core on `ThermalLevel::Severe`/`Critical` or smaller Perf clusters,
///   and never steals Prime cores.
pub(super) fn select_htp_vocoder_cores(
    perf_mask: &[usize],
    ar_core_ids: &[usize],
    lvl: ThermalLevel,
    max_override: Option<usize>,
) -> Vec<usize> {
    let target = if lvl >= ThermalLevel::Severe {
        1
    } else {
        max_override.unwrap_or(2).clamp(1, 2)
    };
    let idle: Vec<usize> = perf_mask
        .iter()
        .copied()
        .filter(|core| !ar_core_ids.contains(core))
        .take(target)
        .collect();
    if !idle.is_empty() {
        idle
    } else {
        perf_mask.iter().copied().take(1).collect()
    }
}

/// Elevate `Balanced` to `Sustained` when cool (`< Moderate`, `!headroom_hot`) and playback
/// speed exceeds `1.15x` to eliminate underruns without incurring unnecessary heat at `1.0x`.
/// Under warm thermal (`>= Moderate`) or hot ADPF headroom (`>= 0.95`), always step down to
/// `PerfHint::Eco` so hot devices never get upgraded to `Sustained`.
pub(super) fn select_stream_perf_hint(
    htp_offloaded: bool,
    base_hint: PerfHint,
    speech_rate: f32,
    lvl: ThermalLevel,
    headroom_hot: bool,
    rate_adapt_enabled: bool,
) -> PerfHint {
    if !htp_offloaded {
        return PerfHint::from_thermal(lvl);
    }
    if lvl >= ThermalLevel::Moderate || headroom_hot {
        return PerfHint::Eco;
    }
    if rate_adapt_enabled && speech_rate > 1.15 && base_hint == PerfHint::Balanced {
        PerfHint::Sustained
    } else {
        base_hint
    }
}

/// One-shot cold-state `Sustained` prefill pulse to cut TTFA while decode stays at `Balanced`.
pub(super) fn select_prefill_perf_hint(
    htp_offloaded: bool,
    decode_hint: PerfHint,
    lvl: ThermalLevel,
    headroom_hot: bool,
    pulse_enabled: bool,
) -> Option<PerfHint> {
    if htp_offloaded
        && pulse_enabled
        && lvl == ThermalLevel::None
        && !headroom_hot
        && decode_hint == PerfHint::Balanced
    {
        Some(PerfHint::Sustained)
    } else {
        None
    }
}

impl StreamJob {
    pub(super) fn run(mut self) {
        let _permit = &self.permit;
        if self.cancel.is_cancelled() {
            return;
        }
        let initial_prompt_backup = self.initial_prompt.clone();
        let mut fallback_triggered = false;
        let mut fallback_reason: Option<String> = None;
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
            for _attempt in 0..2 {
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
                let htp_offloaded = exec_profile.uses_accel();
                let lm_offloaded = exec_profile.offloads_lm();
                last_backend_label = eng.loc_dit_backend_name().to_string();
                last_profile_label = format!("{exec_profile:?}");

                let (mut ar_pool, voc_pool) = self.build_pools(exec_profile);
                last_ar_threads = ar_pool.num_threads();
                last_voc_threads = voc_pool.num_threads();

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
                let mut try_fallback = |err: &TtsError| -> bool {
                    if let TtsError::Internal(reason) = err {
                        if htp_offloaded && !cancel_check.is_cancelled() {
                            // Always poison the failing HTP backend latch so subsequent requests
                            // recover cleanly even if PCM was already emitted on this stream.
                            resident.borrow_owner().2.poison();
                            if !npu_only
                                && !fallback_triggered
                                && !emitted_any_pcm.load(Ordering::Acquire)
                            {
                                fallback_triggered = true;
                                fallback_reason = Some(reason.clone());
                                diagnostics::log(|| {
                                    format!(
                                        "stage=vox_fallback backend={last_backend_label} reason={reason} action=retry_cpu_only"
                                    )
                                });
                                return true;
                            }
                        }
                    }
                    false
                };

                let (active_prompt, audit) = match self.resolve_active_prompt(
                    container,
                    eng,
                    &ar_pool,
                    htp_offloaded,
                    (anchor, anchor_start, setup_ms),
                ) {
                    Ok(pair) => pair,
                    Err(e) => {
                        if try_fallback(&e) {
                            drop(resident);
                            self.initial_prompt = initial_prompt_backup.clone();
                            self.reset_trace_for_retry();
                            continue;
                        }
                        break 'attempt Err(e);
                    }
                };

                let (patch_tx, patch_rx) = mpsc::sync_channel::<VocMsg>(VOCODER_JOB_QUEUE_CAPACITY);
                let failed = Arc::new(AtomicBool::new(false));
                let failed_voc = Arc::clone(&failed);
                let ar_done_flag = AtomicBool::new(false);

                let res = std::thread::scope(|s| {
                    let voc_ctx = VocoderWorkerCtx {
                        audio_vae: &eng.audio_vae,
                        factory: self.decoder_factory.as_ref(),
                        voc_pool,
                        patch_rx,
                        tx: self.tx.clone(),
                        cancel: self.cancel.clone(),
                        failed: failed_voc,
                        ar_done: &ar_done_flag,
                        profile: &self.profile,
                        status: &self.status,
                        htp_offloaded,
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
                        &mut ar_pool,
                        &patch_tx,
                        (htp_offloaded, lm_offloaded),
                        (&mut last_perf_hint, &mut last_prefill_pulse),
                    );
                    last_ar_threads = ar_pool.num_threads();
                    if ar_res.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    drop(ar_pool);
                    ar_done_flag.store(true, Ordering::Release);
                    drop(patch_tx);

                    let voc_res = voc_handle
                        .join()
                        .unwrap_or_else(|_| Err(TtsError::Internal("AudioVAE thread panicked".into())));
                    match (ar_res, voc_res) {
                        (Err(TtsError::Cancelled), Err(err)) => Err(err),
                        (ar, voc) => ar.and(voc),
                    }
                });

                match res {
                    Ok(()) => break 'attempt Ok(()),
                    Err(e) => {
                        if try_fallback(&e) {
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
        let fb_reason = fallback_reason.as_deref().unwrap_or("none");
        diagnostics::log(|| {
            format!(
                "stage=vox_stream backend={last_backend_label} profile={last_profile_label} ar_threads={last_ar_threads} voc_threads={last_voc_threads} perf_hint={last_perf_hint:?} prefill_pulse={last_prefill_pulse} ttfa_ms={ttfa_ms:.1} wall_ms={wall_ms:.1} audio_ms={audio_ms:.1} rtf={rtf:.3} fallback_triggered={fallback_triggered} fallback_reason={fb_reason}"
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
            s.fault = Default::default();
            s.first_patch_ms = None;
            s.first_emit_ms = None;
            s.metrics = Default::default();
        });
    }

    #[inline]
    fn thermal_level(&self) -> ThermalLevel {
        ThermalLevel::from(self.status.load(Ordering::Acquire))
    }

    #[inline]
    fn select_ar_threads(&self, htp_offloaded: bool, lm_offloaded: bool, lvl: ThermalLevel) -> usize {
        if lm_offloaded {
            // Full-NPU mode: base_lm + res_lm + LocDiT + LocEnc all execute on HTP;
            // CPU only runs tiny scalar glue (FSQ/fusion/stop_head) -> 1 Perf thread,
            // 0 worker threads, 0 spin barriers!
            1
        } else if htp_offloaded {
            // With LocDiT/LocEnc offloaded to HTP NPU, CPU only runs memory-bound LM
            // layers; cap to the HAL bandwidth sweet spot (<=4 Perf cores) for cool
            // sustained audiobook playback.
            thermal::select_ar_threads_for_batch(&self.profile, lvl, 2)
        } else {
            thermal::select_thermal_threads(&self.profile, lvl).0
        }
    }

    #[inline]
    fn perf_hint_for(&self, htp_offloaded: bool, lvl: ThermalLevel) -> PerfHint {
        let headroom_hot = voice_hal::adpf::query_thermal_headroom(10).is_some_and(|h| h.is_hot());
        let rate_adapt = !parse_bool_env("VOICE_VOX_DISABLE_RATE_ADAPT");
        select_stream_perf_hint(
            htp_offloaded,
            self.htp_perf_hint,
            self.speech_rate,
            lvl,
            headroom_hot,
            rate_adapt,
        )
    }

    fn build_pools(&self, exec_profile: ExecutionProfile) -> (ClusterThreadPool, ClusterThreadPool) {
        let htp_offloaded = exec_profile.uses_accel();
        let lm_offloaded = exec_profile.offloads_lm();
        let lvl = self.thermal_level();
        let ar_threads = self.select_ar_threads(htp_offloaded, lm_offloaded, lvl);
        let ar_pool =
            ClusterThreadPool::for_role(&self.profile, ClusterRole::PerfSteady, Some(ar_threads));
        // Pin caller thread (worker 0) to its exclusive slot `mask[0]` symmetrically with
        // workers `1..N-1` on `mask[1..N-1]`, preventing EAS from colliding worker 0 onto
        // a spinning worker core or migrating it onto high-watt Prime cores.
        let _ = ar_pool.pin_caller_slot();

        let voc_pool = if htp_offloaded {
            // Assign up to 2 idle non-overlapping Perf-cluster cores for AudioVAE when cool,
            // scaling to 1 core on Severe/Critical heat or small Perf clusters (0 Prime heat).
            let perf_mask = self.profile.cooperative_mask(true);
            let voc_cores = select_htp_vocoder_cores(
                &perf_mask,
                ar_pool.core_ids(),
                lvl,
                htp_vocoder_threads_override(),
            );
            ClusterThreadPool::with_cores(ClusterRole::PerfSteady, voc_cores)
        } else {
            let (_, voc_threads) =
                thermal::select_thermal_threads(&self.profile, self.thermal_level());
            ClusterThreadPool::for_role(
                &self.profile,
                ClusterRole::VocoderAsync,
                Some(voc_threads),
            )
        };
        (ar_pool, voc_pool)
    }

    fn resolve_active_prompt(
        &mut self,
        container: &QttsContainer,
        eng: &VoxCpm15Engine<'_>,
        ar_pool: &ClusterThreadPool,
        htp_offloaded: bool,
        anchor_timing: (observation::Guard, Instant, f64),
    ) -> Result<PromptAndAudit, TtsError> {
        let (anchor, anchor_start, setup_ms) = anchor_timing;
        let is_styled_voice_design = self.anchor_mode == VoiceAnchorMode::VoiceDesignPreview
            && !self.is_custom_voice
            && super::super::is_style_prompt_cache_key(&self.prompt_key);
        let mut active_prompt = self.initial_prompt.take();

        if active_prompt.is_none() && self.is_custom_voice {
            let anchor_perf_hint = self.perf_hint_for(htp_offloaded, self.thermal_level());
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
            let anchor_perf_hint = self.perf_hint_for(htp_offloaded, self.thermal_level());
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
        ar_pool: &mut ClusterThreadPool,
        patch_tx: &mpsc::SyncSender<VocMsg>,
        offload: (bool, bool),
        telemetry: (&mut PerfHint, &mut bool),
    ) -> Result<(), TtsError> {
        let (htp_offloaded, lm_offloaded) = offload;
        let (last_perf_hint, last_prefill_pulse) = telemetry;
        let pulse_enabled = !parse_bool_env("VOICE_VOX_DISABLE_PREFILL_PULSE");
        let rate_adapt = !parse_bool_env("VOICE_VOX_DISABLE_RATE_ADAPT");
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
            let raw_slice = self.text.get(sentence_obj.source.clone()).unwrap_or(sentence);
            let lvl = self.thermal_level();
            self.refresh_ar_pool(ar_pool, htp_offloaded, lm_offloaded, lvl);
            if active_prompt.is_none() && !self.is_custom_voice {
                active_prompt = self.shared.get_prompt_snapshot(&self.prompt_key);
            }
            let headroom_hot =
                voice_hal::adpf::query_thermal_headroom(10).is_some_and(|h| h.is_hot());
            let perf_hint = select_stream_perf_hint(
                htp_offloaded,
                self.htp_perf_hint,
                self.speech_rate,
                lvl,
                headroom_hot,
                rate_adapt,
            );
            let prefill_perf_hint = select_prefill_perf_hint(
                htp_offloaded,
                perf_hint,
                lvl,
                headroom_hot,
                pulse_enabled,
            );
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

            let (sent_control, sent_pause_ms, sent_gain_db) = self.resolve_sentence_prosody(
                eng,
                &SentenceProsodyCtx {
                    sentence_obj,
                    raw_slice,
                    s_idx,
                    lm_offloaded,
                    active_prompt: active_prompt.as_ref(),
                },
            );
            self.trace.update(|s| s.style |= sent_control.is_some());
            prev_pause_ms = sent_pause_ms;
            prev_pause_scale_rate = effective_pause_scale_rate(
                self.speech_rate,
                eng.dims.is_v2,
                sent_control.as_deref(),
            );

            self.prefetch_next_sentence(sentences, s_idx, htp_offloaded, lm_offloaded);

            if sent_gain_db.abs() >= 1e-3
                && patch_tx
                    .send(VocMsg::SentenceStart {
                        gain_db: sent_gain_db,
                    })
                    .is_err()
            {
                return Err(TtsError::Cancelled);
            }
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

    fn refresh_ar_pool(
        &self,
        ar_pool: &mut ClusterThreadPool,
        htp_offloaded: bool,
        lm_offloaded: bool,
        lvl: ThermalLevel,
    ) {
        let threads = self.select_ar_threads(htp_offloaded, lm_offloaded, lvl);
        if ar_pool.num_threads() != threads {
            *ar_pool =
                ClusterThreadPool::for_role(&self.profile, ClusterRole::PerfSteady, Some(threads));
            let _ = ar_pool.pin_caller_slot();
        }
    }

    fn resolve_sentence_prosody(
        &self,
        eng: &VoxCpm15Engine<'_>,
        ctx: &SentenceProsodyCtx<'_>,
    ) -> (Option<String>, u32, f32) {
        let SentenceProsodyCtx {
            sentence_obj,
            raw_slice,
            s_idx,
            lm_offloaded,
            active_prompt,
        } = *ctx;
        let sentence = &sentence_obj.spoken;
        let break_pause_ms = sentence_obj.break_after.default_pause_ms();
        let delivery = select_sentence_control_for_mode(
            self.anchor_mode,
            self.is_custom_voice,
            self.fallback_control.as_deref(),
        );
        let (mut sent_control, sent_pause_ms, sent_gain_db, from_auto_prosody) =
            if let Some(resolver) = self.active_prosody.as_ref() {
                let req = ProsodyRequest {
                    raw_text: raw_slice,
                    spoken_text: sentence,
                    stream_id: self.stream_id,
                    sentence_index: s_idx,
                    thermal: self.thermal_level(),
                    cancel: &self.cancel,
                    timeout_ms: 450,
                };
                if let Some(dec) = resolver.resolve(&req) {
                    let effective_pause = match sentence_obj.break_after {
                        BreakKind::Clause => dec.pause_after_ms.min(break_pause_ms),
                        BreakKind::Paragraph => dec.pause_after_ms.max(break_pause_ms),
                        BreakKind::End => 0,
                        _ => dec.pause_after_ms,
                    };
                    (
                        dec.control_prompt
                            .as_deref()
                            .and_then(voice_models::style::sanitize_control_prompt),
                        effective_pause,
                        dec.gain_db,
                        true,
                    )
                } else {
                    (delivery, break_pause_ms, 0.0, false)
                }
            } else {
                (delivery, break_pause_ms, 0.0, false)
            };

        // Drop optional auto-prosody control tag when adding it would leave fewer
        // than 64 HTP decode slots (never altering OFF or ManualOverride paths).
        if from_auto_prosody && lm_offloaded {
            let htp_max_seq = eng.external_lm_max_seq().unwrap_or(256);
            const MIN_HTP_DECODE_HEADROOM: usize = 64;
            if let Some(ref ctrl) = sent_control {
                let ref_patches = active_prompt.map_or(0, |(_, p)| p.prompt_patches.len());
                let exact_prefill = eng.exact_controlled_prefill_len(ref_patches, sentence, ctrl);
                if exact_prefill + MIN_HTP_DECODE_HEADROOM > htp_max_seq {
                    sent_control = None;
                }
            }
        }
        (sent_control, sent_pause_ms, sent_gain_db)
    }

    fn prefetch_next_sentence(
        &self,
        sentences: &[Sentence],
        s_idx: usize,
        htp_offloaded: bool,
        lm_offloaded: bool,
    ) {
        // Intra-paragraph 1-sentence async lookahead while Full-NPU HTP synthesizes
        // sentence `i`. Only prefetch when BOTH LocDiT and LM run on HTP so
        // hybrid/CPU-fallback devices never contend with System 1 CPU threads.
        if htp_offloaded && lm_offloaded {
            if let (Some(resolver), Some(next_sent)) =
                (self.active_prosody.as_ref(), sentences.get(s_idx + 1))
            {
                let next_raw = self
                    .text
                    .get(next_sent.source.clone())
                    .unwrap_or(&next_sent.spoken);
                let next_req = ProsodyRequest {
                    raw_text: next_raw,
                    spoken_text: &next_sent.spoken,
                    stream_id: self.stream_id,
                    sentence_index: s_idx + 1,
                    thermal: self.thermal_level(),
                    cancel: &self.cancel,
                    timeout_ms: 450,
                };
                resolver.prefetch(&next_req);
            }
        }
    }
}
