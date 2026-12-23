//! Scoped AudioVAE vocoder and post-processing consumer worker for streaming VoxCPM synthesis.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use voice_contract::{CancelToken, ThermalLevel, TtsError, AUDIO_BYTES_PER_SAMPLE};
use voice_hal::{ClusterThreadPool, DeviceProfile};
use voice_models::audio_boundary::{AudioBoundaryAssembler, BoundaryObserver};
use voice_models::text_frontend::BreakKind;
use voice_runtime::decoder::{DecoderFactory, DecoderSession};
use voice_runtime::observation::{self, enter, Phase};
use voice_runtime::stream::{StreamItem, StreamSender};
use voice_runtime::thermal;

use super::anchor::assess_anchor_waveform_health;
use super::send_item_cancellable;
use crate::audio_vae::{AudioVaeDecoder, AudioVaeStage};
use crate::profile::{Stage, StageTimer};
use crate::VoxCpmSharedCache;

pub(super) enum VocMsg {
    SentenceStart { gain_db: f32 },
    Patch(Vec<f32>),
    SentenceBreak { pause_ms: u32, scale_rate: f32 },
}

pub(super) struct VocoderWorkerCtx<'a, 'b> {
    pub(super) audio_vae: &'a AudioVaeDecoder<'b>,
    pub(super) factory: Option<&'a DecoderFactory<[f32]>>,
    pub(super) voc_pool: ClusterThreadPool,
    pub(super) patch_rx: mpsc::Receiver<VocMsg>,
    pub(super) tx: StreamSender,
    pub(super) cancel: CancelToken,
    pub(super) failed: Arc<AtomicBool>,
    pub(super) ar_done: &'a AtomicBool,
    pub(super) profile: &'a DeviceProfile,
    pub(super) status: &'a AtomicU8,
    pub(super) htp_offloaded: bool,
    pub(super) p_frames: usize,
    pub(super) native_sr: u32,
    pub(super) output_hz: u32,
    pub(super) speech_rate: f32,
    pub(super) started: Instant,
    pub(super) trace: &'a observation::Observation,
    pub(super) audit: Option<(u64, Vec<Vec<f32>>)>,
    pub(super) anchor_cache: &'a VoxCpmSharedCache,
    pub(super) anchor_key: &'a str,
    pub(super) emitted_any_pcm: Arc<AtomicBool>,
    pub(super) total_pcm_samples: Arc<AtomicUsize>,
}

const DEAD_SILENCE_PEAK_THRESHOLD: f32 = 1e-6;
const DEAD_SILENCE_CONSECUTIVE_PATCHES: usize = 12;
const DEAD_SILENCE_EOF_MIN_PATCHES: usize = 4;

/// Validate a decoded native-rate PCM chunk for finiteness and return its peak absolute amplitude.
pub(super) fn check_pcm_chunk_health(samples: &[f32]) -> Result<f32, &'static str> {
    let mut peak = 0.0f32;
    for &s in samples {
        if !s.is_finite() {
            return Err("AudioVAE produced non-finite PCM");
        }
        let a = s.abs();
        if a > peak {
            peak = a;
        }
    }
    Ok(peak)
}

/// Tracks sustained pure digital silence on accelerated synthesis runs so silent HTP failures
/// trigger automatic graceful fallback to CPU rather than emitting dead air.
#[derive(Default)]
pub(super) struct SilenceWatchdog {
    total_patches: usize,
    consecutive_dead_patches: usize,
    had_voiced_pcm: bool,
}

impl SilenceWatchdog {
    pub(super) fn observe(&mut self, patches: usize, peak_abs: f32) -> Result<(), &'static str> {
        self.total_patches = self.total_patches.saturating_add(patches);
        if peak_abs >= DEAD_SILENCE_PEAK_THRESHOLD {
            self.had_voiced_pcm = true;
            self.consecutive_dead_patches = 0;
            return Ok(());
        }
        self.consecutive_dead_patches = self.consecutive_dead_patches.saturating_add(patches);
        if !self.had_voiced_pcm && self.consecutive_dead_patches >= DEAD_SILENCE_CONSECUTIVE_PATCHES {
            return Err("HTP produced sustained silent audio");
        }
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<(), &'static str> {
        if !self.had_voiced_pcm && self.total_patches >= DEAD_SILENCE_EOF_MIN_PATCHES {
            return Err("HTP produced sustained silent audio");
        }
        Ok(())
    }
}

struct StageObserver {
    resample: StageTimer,
    sonic: StageTimer,
}

impl BoundaryObserver for StageObserver {
    fn measure_resample<R>(&mut self, f: impl FnOnce() -> R) -> R {
        self.resample.measure(f)
    }

    fn measure_sonic<R>(&mut self, f: impl FnOnce() -> R) -> R {
        self.sonic.measure(f)
    }
}

struct PcmEmitter<'a> {
    tx: &'a StreamSender,
    cancel: &'a CancelToken,
    trace: &'a observation::Observation,
    started: Instant,
    send: StageTimer,
    first_send: bool,
    emitted_any_pcm: &'a AtomicBool,
    total_pcm_samples: &'a AtomicUsize,
}

impl PcmEmitter<'_> {
    fn emit(&mut self, bytes: Vec<u8>) -> Result<(), TtsError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let samples = bytes.len() / AUDIO_BYTES_PER_SAMPLE;
        if self.first_send {
            self.first_send = false;
            self.trace
                .update(|s| s.first_emit_ms = Some(self.started.elapsed().as_secs_f64() * 1000.));
        }
        if self.send.measure(|| {
            send_item_cancellable(self.tx, StreamItem::PcmBytes(bytes), self.cancel)
        }) {
            self.emitted_any_pcm.store(true, Ordering::Release);
            self.total_pcm_samples.fetch_add(samples, Ordering::AcqRel);
            Ok(())
        } else {
            Err(TtsError::Cancelled)
        }
    }
}

pub(super) fn run_vocoder_worker(ctx: VocoderWorkerCtx<'_, '_>) -> Result<(), TtsError> {
    let mut voc_pool = ctx.voc_pool;
    let _ = voc_pool.pin_caller_slot();
    let mut decoder = DecoderSession::new(
        ctx.factory,
        || Box::new(AudioVaeStage::new(ctx.audio_vae)),
        ctx.audio_vae.hop_length,
        Stage::AudioVae.key(),
    )?;
    let mut obs = StageObserver {
        resample: StageTimer::new(Stage::Resample, "cpu"),
        sonic: StageTimer::new(Stage::Sonic, "cpu"),
    };
    let mut emitter = PcmEmitter {
        tx: &ctx.tx,
        cancel: &ctx.cancel,
        trace: ctx.trace,
        started: ctx.started,
        send: StageTimer::new(Stage::PcmSend, "cpu"),
        first_send: true,
        emitted_any_pcm: &ctx.emitted_any_pcm,
        total_pcm_samples: &ctx.total_pcm_samples,
    };
    let mut boundary = AudioBoundaryAssembler::new(ctx.native_sr, ctx.output_hz, ctx.speech_rate);
    let mut active_gain_db = 0.0f32;
    let mut emitted_first = false;
    let mut batch_buf: Vec<f32> = Vec::new();
    let mut silence_watchdog = SilenceWatchdog::default();
    let level = || ThermalLevel::from(ctx.status.load(Ordering::Acquire));

    while let Ok(msg) = ctx.patch_rx.recv() {
        if ctx.cancel.is_cancelled() || ctx.failed.load(Ordering::Acquire) {
            return Err(TtsError::Cancelled);
        }
        let mut break_pause: Option<(u32, f32)> = None;
        let mut next_gain_db: Option<f32> = None;
        match msg {
            VocMsg::SentenceStart { gain_db } => {
                active_gain_db = gain_db;
                continue;
            }
            VocMsg::SentenceBreak {
                pause_ms,
                scale_rate,
            } => {
                break_pause = Some((pause_ms, scale_rate));
            }
            VocMsg::Patch(patch) => {
                let batched_patches = coalesce_patches(
                    patch,
                    &ctx.patch_rx,
                    &mut batch_buf,
                    emitted_first,
                    &mut break_pause,
                    &mut next_gain_db,
                );
                let cur_level = level();
                let _voc_thermal_cap = if !ctx.htp_offloaded {
                    thermal::refresh_vocoder_pool(
                        &mut voc_pool,
                        ctx.profile,
                        cur_level,
                        ctx.ar_done.load(Ordering::Acquire),
                        true,
                        None,
                    );
                    None
                } else if voc_pool.num_threads() > 1 && cur_level >= ThermalLevel::Severe {
                    Some(voc_pool.scoped_worker_cap(1))
                } else {
                    None
                };
                let phase = enter(Phase::RunVae);
                let begin = Instant::now();
                let decoded = decoder.decode(
                    &batch_buf,
                    batched_patches * ctx.p_frames,
                    &voc_pool,
                    &ctx.cancel,
                );
                let ms = begin.elapsed().as_secs_f64() * 1000.;
                ctx.trace.update(|s| s.vae += ms);
                drop(phase);
                let pcm_native = decoded?;
                let chunk_peak =
                    check_pcm_chunk_health(&pcm_native).map_err(|m| TtsError::Internal(m.into()))?;
                if ctx.htp_offloaded {
                    silence_watchdog
                        .observe(batched_patches, chunk_peak)
                        .map_err(|m| TtsError::Internal(m.into()))?;
                }
                boundary.push_native(
                    &pcm_native,
                    active_gain_db,
                    &mut obs,
                    &mut |b| emitter.emit(b),
                )?;
                emitted_first = true;
            }
        }
        if let Some((pause_ms, scale_rate)) = break_pause {
            boundary.finish_chunk_with_pause_ms(
                pause_ms,
                scale_rate,
                active_gain_db,
                &mut obs,
                &mut |b| emitter.emit(b),
            )?;
            decoder.reset();
            active_gain_db = 0.0;
        }
        if let Some(g) = next_gain_db {
            active_gain_db = g;
        }
    }

    if ctx.htp_offloaded {
        silence_watchdog
            .finish()
            .map_err(|m| TtsError::Internal(m.into()))?;
    }
    boundary.finish_chunk(
        BreakKind::End,
        ctx.speech_rate,
        active_gain_db,
        &mut obs,
        &mut |b| emitter.emit(b),
    )?;
    ctx.trace
        .update(|s| s.total = Some(ctx.started.elapsed().as_secs_f64() * 1000.));

    // Extra decode is confined to explicit public checks, after the last
    // output. Never forward the anchor waveform to the PCM channel.
    if let Some((version, patches)) = ctx.audit {
        run_anchor_audit(
            ctx.audio_vae,
            &voc_pool,
            ctx.p_frames,
            &ctx.cancel,
            (ctx.anchor_cache, ctx.anchor_key),
            (version, patches),
            ctx.trace,
        );
    }
    Ok(())
}

fn coalesce_patches(
    first_patch: Vec<f32>,
    patch_rx: &mpsc::Receiver<VocMsg>,
    batch_buf: &mut Vec<f32>,
    emitted_first: bool,
    break_pause: &mut Option<(u32, f32)>,
    next_gain_db: &mut Option<f32>,
) -> usize {
    batch_buf.clear();
    batch_buf.extend_from_slice(&first_patch);
    let mut batched_patches = 1usize;
    if emitted_first {
        while batched_patches < 4 {
            match patch_rx.try_recv() {
                Ok(VocMsg::Patch(next_p)) => {
                    batch_buf.extend_from_slice(&next_p);
                    batched_patches += 1;
                }
                Ok(VocMsg::SentenceBreak {
                    pause_ms,
                    scale_rate,
                }) => {
                    *break_pause = Some((pause_ms, scale_rate));
                    break;
                }
                Ok(VocMsg::SentenceStart { gain_db }) => {
                    *next_gain_db = Some(gain_db);
                    break;
                }
                Err(_) => break,
            }
        }
    }
    batched_patches
}

fn run_anchor_audit(
    audio_vae: &AudioVaeDecoder<'_>,
    voc_pool: &ClusterThreadPool,
    p_frames: usize,
    cancel: &CancelToken,
    anchor: (&VoxCpmSharedCache, &str),
    audit: (u64, Vec<Vec<f32>>),
    trace: &observation::Observation,
) {
    let (anchor_cache, anchor_key) = anchor;
    let (version, patches) = audit;
    let _phase = enter(Phase::AnchorInit);
    let begin = Instant::now();
    let frames = patches.len() * p_frames;
    let flat = patches.concat();
    let health = audio_vae
        .decode_full(voc_pool, &flat, frames, cancel)
        .ok()
        .map(|pcm| assess_anchor_waveform_health(&pcm).summary());
    if let Some(summary) = health {
        anchor_cache.store_health(anchor_key, version, summary);
    }
    trace.update(|s| {
        s.anchor_health = health;
        s.audit_ms = begin.elapsed().as_secs_f64() * 1000.;
    });
}
