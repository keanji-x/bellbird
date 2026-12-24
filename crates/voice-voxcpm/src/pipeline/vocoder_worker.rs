//! Scoped AudioVAE vocoder and post-processing consumer worker for streaming VoxCPM synthesis.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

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
use crate::scheduler::stream::{current_level, VocoderPool};
use crate::VoxCpmSharedCache;

pub(super) enum VocMsg {
    Patch(Vec<f32>),
    SentenceBreak { pause_ms: u32, scale_rate: f32 },
}

pub(super) struct VocoderWorkerCtx<'a, 'b> {
    pub(super) audio_vae: &'a AudioVaeDecoder<'b>,
    pub(super) factory: Option<&'a DecoderFactory<[f32]>>,
    pub(super) voc_pool: Arc<Mutex<VocoderPool>>,
    pub(super) patch_rx: mpsc::Receiver<VocMsg>,
    pub(super) tx: StreamSender,
    pub(super) cancel: CancelToken,
    pub(super) failed: Arc<AtomicBool>,
    pub(super) ar_done: &'a AtomicBool,
    pub(super) profile: &'a DeviceProfile,
    pub(super) status: &'a AtomicU8,
    pub(super) uses_accel: bool,
    pub(super) buffer_short_start: bool,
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

/// Check each sentence independently. Deliberate inter-sentence pauses are
/// inserted downstream and must never count as decoded silent patches.
#[derive(Default)]
pub(super) struct SilenceWatchdog {
    total_patches: usize,
    consecutive_dead_patches: usize,
    had_voiced_pcm: bool,
}

impl SilenceWatchdog {
    pub(super) fn validate_pcm(
        &mut self,
        patches: usize,
        pcm: &[f32],
        accelerated: bool,
    ) -> Result<(), &'static str> {
        let peak = check_pcm_chunk_health(pcm)?;
        if accelerated {
            self.observe(patches, peak)?;
        }
        Ok(())
    }

    pub(super) fn finish_sentence(&mut self) -> Result<(), &'static str> {
        std::mem::take(self).finish()
    }

    pub(super) fn observe(&mut self, patches: usize, peak_abs: f32) -> Result<(), &'static str> {
        self.total_patches = self.total_patches.saturating_add(patches);
        if peak_abs >= DEAD_SILENCE_PEAK_THRESHOLD {
            self.had_voiced_pcm = true;
            self.consecutive_dead_patches = 0;
            return Ok(());
        }
        self.consecutive_dead_patches = self.consecutive_dead_patches.saturating_add(patches);
        if !self.had_voiced_pcm && self.consecutive_dead_patches >= DEAD_SILENCE_CONSECUTIVE_PATCHES {
            return Err("accelerated stream produced sustained silent audio");
        }
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<(), &'static str> {
        if !self.had_voiced_pcm && self.total_patches >= DEAD_SILENCE_EOF_MIN_PATCHES {
            return Err("accelerated stream produced sustained silent audio");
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

/// Only a failed PCM check is evidence of bad output. A panic, decoder
/// construction error or send error is not a plugin failure.
pub(super) enum VocoderError {
    Worker(TtsError),
    InvalidOutput(&'static str),
}

impl From<TtsError> for VocoderError {
    fn from(err: TtsError) -> Self {
        Self::Worker(err)
    }
}

pub(super) fn run_vocoder_worker(ctx: VocoderWorkerCtx<'_, '_>) -> Result<(), VocoderError> {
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
    let mut emitted_first = false;
    let mut batch_buf: Vec<f32> = Vec::new();
    let mut silence_watchdog = SilenceWatchdog::default();
    let level = || if ctx.uses_accel {
        current_level(ctx.status)
    } else {
        ThermalLevel::from(ctx.status.load(Ordering::Acquire))
    };

    let mut pending = None;
    while let Some(msg) = pending.take().or_else(|| ctx.patch_rx.recv().ok()) {
        if ctx.cancel.is_cancelled() || ctx.failed.load(Ordering::Acquire) {
            return Err(TtsError::Cancelled.into());
        }
        let mut break_pause: Option<(u32, f32)> = None;
        match msg {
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
                );
                let mut guard = ctx.voc_pool.lock().unwrap_or_else(|e| e.into_inner());
                let voc_pool = guard.acquire();
                let cur_level = level();
                let _voc_thermal_cap = if !ctx.uses_accel {
                    thermal::refresh_vocoder_pool(
                        voc_pool,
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
                    voc_pool,
                    &ctx.cancel,
                );
                drop(_voc_thermal_cap);
                drop(guard);
                let ms = begin.elapsed().as_secs_f64() * 1000.;
                ctx.trace.update(|s| s.vae += ms);
                drop(phase);
                let pcm_native = decoded?;
                if ctx.cancel.is_cancelled() || ctx.failed.load(Ordering::Acquire) {
                    return Err(TtsError::Cancelled.into());
                }
                silence_watchdog
                    .validate_pcm(batched_patches, &pcm_native, ctx.uses_accel)
                    .map_err(VocoderError::InvalidOutput)?;
                boundary.push_native(
                    &pcm_native,
                    0.0,
                    &mut obs,
                    &mut |b| {
                        // Sonic can produce only ~55 ms at startup. If the next
                        // patch is still in flight, allow a short head start.
                        // Preserve the next message (including sentence breaks)
                        // and never hold a decoder/pool lock during this wait.
                        if emitter.first_send && ctx.buffer_short_start && break_pause.is_none()
                            && short_first_chunk(b.len(), ctx.output_hz)
                        {
                            pending = ctx.patch_rx.recv_timeout(Duration::from_millis(52)).ok();
                            if ctx.cancel.is_cancelled() || ctx.failed.load(Ordering::Acquire) {
                                return Err(TtsError::Cancelled);
                            }
                        }
                        emitter.emit(b)
                    },
                )?;
                emitted_first = true;
            }
        }
        if let Some((pause_ms, scale_rate)) = break_pause {
            silence_watchdog.finish_sentence().map_err(VocoderError::InvalidOutput)?;
            boundary.finish_chunk_with_pause_ms(
                pause_ms,
                scale_rate,
                0.0,
                &mut obs,
                &mut |b| emitter.emit(b),
            )?;
            decoder.reset();
        }
    }

    // A failed producer also disconnects the channel. Do not flush its
    // buffered audio (or misclassify a truncated stream as dead silence).
    if ctx.cancel.is_cancelled() || ctx.failed.load(Ordering::Acquire) {
        return Err(TtsError::Cancelled.into());
    }
    silence_watchdog.finish_sentence().map_err(VocoderError::InvalidOutput)?;
    boundary.finish_chunk(
        BreakKind::End,
        ctx.speech_rate,
        0.0,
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
            ctx.voc_pool.lock().unwrap_or_else(|e| e.into_inner()).acquire(),
            ctx.p_frames,
            &ctx.cancel,
            (ctx.anchor_cache, ctx.anchor_key),
            (version, patches),
            ctx.trace,
        );
    }
    Ok(())
}

fn short_first_chunk(bytes: usize, hz: u32) -> bool {
    let samples = bytes / AUDIO_BYTES_PER_SAMPLE;
    samples > 0 && samples * 1000 < hz as usize * 80
}

#[test]
fn startup_buffer_uses_output_rate_and_excludes_empty_sends() {
    for hz in [16000, 24000, 48000] {
        let bytes = (hz / 1000) as usize * AUDIO_BYTES_PER_SAMPLE;
        assert!(!short_first_chunk(0, hz));
        assert!(short_first_chunk(55 * bytes, hz));
        assert!(!short_first_chunk(80 * bytes, hz));
    }
}

fn coalesce_patches(
    first_patch: Vec<f32>,
    patch_rx: &mpsc::Receiver<VocMsg>,
    batch_buf: &mut Vec<f32>,
    emitted_first: bool,
    break_pause: &mut Option<(u32, f32)>,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queued_silence_counts_as_delivered_and_cancel_stops_later_pcm() {
        let (tx, rx) = mpsc::sync_channel(2);
        let sender = StreamSender::new(tx, 24000).unwrap();
        let cancel = CancelToken::new();
        let emitted = AtomicBool::new(false);
        let samples = AtomicUsize::new(0);
        let mut emitter = PcmEmitter {
            tx: &sender,
            cancel: &cancel,
            trace: &observation::Observation::default(),
            started: Instant::now(),
            send: StageTimer::new(Stage::PcmSend, "cpu"),
            first_send: true,
            emitted_any_pcm: &emitted,
            total_pcm_samples: &samples,
        };
        emitter.emit(vec![]).unwrap();
        assert!(!emitted.load(Ordering::Acquire));
        emitter.emit(vec![0, 0]).unwrap();
        assert!(emitted.load(Ordering::Acquire));
        assert!(matches!(rx.try_recv(), Ok(StreamItem::PcmBytes(pcm)) if pcm == [0, 0]));
        cancel.cancel();
        assert!(matches!(emitter.emit(vec![1, 0]), Err(TtsError::Cancelled)));
        assert!(rx.try_recv().is_err());
        assert_eq!(samples.load(Ordering::Acquire), 1);
    }

    #[test]
    fn batch_sentence_watchdog_resets_between_owners_and_rejects_nonfinite() {
        let mut watchdog = SilenceWatchdog::default();
        watchdog.validate_pcm(2, &[0.2], true).unwrap();
        watchdog.validate_pcm(16, &[0.0], true).unwrap();
        watchdog.finish_sentence().unwrap();
        watchdog.validate_pcm(4, &[0.0], true).unwrap();
        assert!(watchdog.finish_sentence().is_err());
        watchdog.finish_sentence().unwrap(); // empty owner
        assert!(watchdog.validate_pcm(1, &[f32::NAN], true).is_err());
        assert!(watchdog.validate_pcm(1, &[f32::INFINITY], false).is_err());
    }
}
