//! Scoped AudioVAE vocoder and post-processing consumer worker for streaming VoxCPM synthesis.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use voice_contract::{CancelToken, ThermalLevel, TtsError, AUDIO_BYTES_PER_SAMPLE};
use voice_hal::{ClusterThreadPool, DeviceProfile};
use voice_models::audio_boundary::{AudioBoundaryAssembler, BoundaryObserver, LoudnessMode};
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
    pub(super) loudness_mode: LoudnessMode,
    pub(super) started: Instant,
    pub(super) trace: &'a observation::Observation,
    pub(super) audit: Option<(u64, Vec<Vec<f32>>)>,
    pub(super) anchor_cache: &'a VoxCpmSharedCache,
    pub(super) anchor_key: &'a str,
    pub(super) emitted_any_pcm: Arc<AtomicBool>,
    pub(super) total_pcm_samples: Arc<AtomicUsize>,
    pub(super) native_pcm_samples: Arc<AtomicU64>,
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

/// Distinguishes AudioVAE worker/cancel failures (must NOT poison NPU) from
/// verified NPU bad outputs (may poison NPU and allow pre-PCM CPU fallback).
#[derive(Debug)]
pub(super) enum VocoderError {
    Worker(TtsError),
    InvalidOutput(&'static str),
}

impl From<TtsError> for VocoderError {
    fn from(err: TtsError) -> Self {
        Self::Worker(err)
    }
}

/// Tracks sustained pure digital silence on accelerated synthesis runs so silent HTP failures
/// trigger automatic graceful fallback to CPU rather than emitting dead air.
/// Tracks whether non-silent NPU latents were observed so a decoder-only zero output
/// never misattributes a decoder fault to the NPU backend.
#[derive(Default)]
pub(super) struct SilenceWatchdog {
    total_patches: usize,
    consecutive_dead_patches: usize,
    had_voiced_pcm: bool,
    had_nonzero_latent: bool,
}

impl SilenceWatchdog {
    pub(super) fn observe_latent(&mut self, latents: &[f32]) -> Result<(), &'static str> {
        let mut peak = 0.0f32;
        for &v in latents {
            if !v.is_finite() {
                return Err("HTP produced non-finite latent");
            }
            let a = v.abs();
            if a > peak {
                peak = a;
            }
        }
        if peak >= DEAD_SILENCE_PEAK_THRESHOLD {
            self.had_nonzero_latent = true;
        }
        Ok(())
    }

    pub(super) fn validate_pcm(
        &mut self,
        patches: usize,
        samples: &[f32],
        accelerated: bool,
    ) -> Result<(), VocoderError> {
        let peak_abs = check_pcm_chunk_health(samples)
            .map_err(|m| VocoderError::Worker(TtsError::Internal(m.into())))?;
        if !accelerated {
            return Ok(());
        }
        self.observe(patches, peak_abs).map_err(|m| {
            if self.had_nonzero_latent {
                VocoderError::Worker(TtsError::Internal(
                    "AudioVAE produced sustained silent audio".into(),
                ))
            } else {
                VocoderError::InvalidOutput(m)
            }
        })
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
            return Err("HTP produced sustained silent audio");
        }
        Ok(())
    }

    pub(super) fn finish_sentence(&mut self, accelerated: bool) -> Result<(), VocoderError> {
        let res = if accelerated
            && !self.had_voiced_pcm
            && self.total_patches >= DEAD_SILENCE_EOF_MIN_PATCHES
        {
            if self.had_nonzero_latent {
                Err(VocoderError::Worker(TtsError::Internal(
                    "AudioVAE produced sustained silent audio".into(),
                )))
            } else {
                Err(VocoderError::InvalidOutput(
                    "HTP produced sustained silent audio",
                ))
            }
        } else {
            Ok(())
        };
        *self = Self::default();
        res
    }

    #[cfg(test)]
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

pub(super) fn run_vocoder_worker(ctx: VocoderWorkerCtx<'_, '_>) -> Result<(), VocoderError> {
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
    let mut boundary = AudioBoundaryAssembler::new(ctx.native_sr, ctx.output_hz, ctx.speech_rate)
        .with_loudness_mode(ctx.loudness_mode);
    let mut emitted_first = false;
    let mut batch_buf: Vec<f32> = Vec::new();
    let mut silence_watchdog = SilenceWatchdog::default();
    let level = || thermal::effective_thermal_level(ctx.status);

    while let Ok(msg) = ctx.patch_rx.recv() {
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
                if ctx.htp_offloaded {
                    silence_watchdog
                        .observe_latent(&batch_buf)
                        .map_err(VocoderError::InvalidOutput)?;
                }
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
                if ctx.cancel.is_cancelled() || ctx.failed.load(Ordering::Acquire) {
                    return Err(TtsError::Cancelled.into());
                }
                silence_watchdog.validate_pcm(
                    batched_patches,
                    &pcm_native,
                    ctx.htp_offloaded,
                )?;
                ctx.native_pcm_samples
                    .fetch_add(pcm_native.len() as u64, Ordering::AcqRel);
                boundary.push_native(
                    &pcm_native,
                    0.0,
                    &mut obs,
                    &mut |b| emitter.emit(b),
                )?;
                emitted_first = true;
            }
        }
        if let Some((pause_ms, scale_rate)) = break_pause {
            silence_watchdog.finish_sentence(ctx.htp_offloaded)?;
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

    // Do not flush buffered audio or misclassify truncation as silence after producer failure.
    if ctx.cancel.is_cancelled() || ctx.failed.load(Ordering::Acquire) {
        return Err(TtsError::Cancelled.into());
    }
    silence_watchdog.finish_sentence(ctx.htp_offloaded)?;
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
    fn watchdog_separates_decoder_silence_from_npu_silence_and_resets_per_sentence() {
        // Non-zero NPU latent + silent PCM => decoder Worker error (must NOT poison NPU).
        let mut wd = SilenceWatchdog::default();
        wd.observe_latent(&[0.25]).unwrap();
        let err = wd.validate_pcm(12, &[0.0], true).unwrap_err();
        assert!(matches!(err, VocoderError::Worker(TtsError::Internal(_))));

        // Zero NPU latent + silent PCM => NPU InvalidOutput, then reset for next sentence.
        let mut wd = SilenceWatchdog::default();
        wd.observe_latent(&[0.0]).unwrap();
        wd.validate_pcm(4, &[0.0], true).unwrap();
        assert!(matches!(wd.finish_sentence(true), Err(VocoderError::InvalidOutput(_))));
        assert!(wd.finish_sentence(true).is_ok()); // empty sentence after reset
        assert!(wd.observe_latent(&[f32::NAN]).is_err());
        assert!(matches!(
            wd.validate_pcm(1, &[f32::INFINITY], true),
            Err(VocoderError::Worker(TtsError::Internal(_)))
        ));
    }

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
    fn vox_stream_boundary_bypasses_short_utterance_and_self_check_but_levels_multi_chunk_reading() {
        use super::super::stream_driver::plan_vox_stream_sentences;
        use voice_models::audio_boundary::NoopBoundaryObserver;
        use voice_models::text_frontend::ChunkBudget;
        use voice_models::PUBLIC_SELF_CHECK_TEXT;

        let native_sr = 24_000u32;
        let budget = ChunkBudget::for_lm_max_seq(Some(256));
        let sine = |ms: usize, rms_dbfs: f32| -> Vec<f32> {
            let amp = 10.0_f32.powf(rms_dbfs / 20.0) * std::f32::consts::SQRT_2;
            let n = (native_sr as usize * ms) / 1000;
            (0..n)
                .map(|i| amp * (std::f32::consts::TAU * 240.0 * i as f32 / native_sr as f32).sin())
                .collect()
        };
        let run_chunks = |mode: LoudnessMode, chunks: &[&[f32]]| -> Vec<Vec<u8>> {
            let mut asm = AudioBoundaryAssembler::new(native_sr, native_sr, 1.0)
                .with_loudness_mode(mode);
            let mut obs = NoopBoundaryObserver;
            chunks
                .iter()
                .enumerate()
                .map(|(idx, samples)| {
                    let mut pcm = Vec::new();
                    asm.push_native(samples, 0.0, &mut obs, &mut |b| {
                        pcm.extend_from_slice(&b);
                        Ok(())
                    })
                    .unwrap();
                    let bk = if idx + 1 == chunks.len() {
                        BreakKind::End
                    } else {
                        BreakKind::Sentence
                    };
                    asm.finish_chunk(bk, 1.0, 0.0, &mut obs, &mut |b| {
                        pcm.extend_from_slice(&b);
                        Ok(())
                    })
                    .unwrap();
                    pcm
                })
                .collect()
        };
        let rms_dbfs_pcm16 = |bytes: &[u8], start_ms: usize, end_ms: usize| -> f32 {
            let samples: Vec<f32> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[lo, hi]| i16::from_le_bytes([lo, hi]) as f32 / i16::MAX as f32)
                .collect();
            let s0 = (native_sr as usize * start_ms) / 1000;
            let s1 = (native_sr as usize * end_ms) / 1000;
            let slice = &samples[s0..s1];
            let msq = slice.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
                / slice.len() as f64;
            (10.0 * msq.max(1e-12).log10()) as f32
        };

        let quiet = sine(1200, -26.0);
        let loud = sine(1200, -16.0);

        // 1. Short single-sentence request: bypasses leveling, bit-exact identical to raw PCM.
        let (short_sents, short_mode) = plan_vox_stream_sentences("你好。", budget, false);
        assert_eq!(short_sents.len(), 1);
        assert_eq!(short_mode, LoudnessMode::Bypass);
        let mut raw_asm = AudioBoundaryAssembler::new(native_sr, native_sr, 1.0);
        let mut raw_pcm = Vec::new();
        let mut obs = NoopBoundaryObserver;
        raw_asm
            .push_native(&quiet, 0.0, &mut obs, &mut |b| {
                raw_pcm.extend_from_slice(&b);
                Ok(())
            })
            .unwrap();
        raw_asm
            .finish_chunk(BreakKind::End, 1.0, 0.0, &mut obs, &mut |b| {
                raw_pcm.extend_from_slice(&b);
                Ok(())
            })
            .unwrap();
        assert_eq!(run_chunks(short_mode, &[&quiet])[0], raw_pcm);

        // 2. Public self-check: always bypasses leveling regardless of chunk count.
        let (_, check_mode) = plan_vox_stream_sentences(PUBLIC_SELF_CHECK_TEXT, budget, true);
        assert_eq!(check_mode, LoudnessMode::Bypass);
        assert_eq!(run_chunks(check_mode, &[&quiet])[0], raw_pcm);

        // 3. Multi-chunk audiobook paragraph: enables bounded leveling and converges chunks.
        let long_text = "夜风吹过寂静的青石长街，远处灯火在薄雾里微微晃动。他推开半掩的木门，听见院子里落叶沙沙作响。";
        let (book_sents, book_mode) = plan_vox_stream_sentences(long_text, budget, false);
        assert!(book_sents.len() > 1, "expected multi-chunk plan, got {}", book_sents.len());
        assert_eq!(book_mode, LoudnessMode::AudiobookBounded);
        let outs = run_chunks(book_mode, &[&quiet, &loud]);
        let q_db = rms_dbfs_pcm16(&outs[0], 750, 1150);
        let l_db = rms_dbfs_pcm16(&outs[1], 750, 1150);
        assert!((q_db - (-21.0)).abs() < 0.8, "quiet chunk {q_db:.2} dBFS");
        assert!((l_db - (-21.0)).abs() < 0.8, "loud chunk {l_db:.2} dBFS");
        assert!((q_db - l_db).abs() < 0.8, "cross-chunk spread {:.2} dB", (q_db - l_db).abs());
    }
}
