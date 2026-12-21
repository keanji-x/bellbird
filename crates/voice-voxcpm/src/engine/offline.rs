//! CLI/benchmark offline synthesis helpers owning scoped AudioVAE worker threads.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use voice_contract::{CancelToken, TtsError};
use voice_hal::{ClusterRole, ClusterThreadPool, DeviceProfile};
use voice_models::INTER_SENTENCE_PAUSE_MS;

use crate::VOCODER_JOB_QUEUE_CAPACITY;

use super::{
    BatchPatchEvent, VoxCpm15Engine, VoxCpmBatchStats, VoxCpmGenerateConfig,
    VoxCpmNativeSynthOutput, VoxCpmSynthStats,
};

fn read_peak_rss_mb_proc() -> f64 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return kb / 1024.0;
                        }
                    }
                }
            }
        }
    }
    0.0
}

impl<'a> VoxCpm15Engine<'a> {
    /// Synthesize native `44.1 kHz` / `48 kHz` mono `f32` audio using dual-cluster async streaming.
    pub fn synthesize_native_44k(
        &self,
        profile: &DeviceProfile,
        cfg: &VoxCpmGenerateConfig,
        ar_threads_override: Option<usize>,
        voc_threads_override: Option<usize>,
        cancel: &CancelToken,
    ) -> Result<(Vec<f32>, VoxCpmSynthStats), TtsError> {
        let out = self.synthesize_native_44k_with_patches(
            profile,
            cfg,
            ar_threads_override,
            voc_threads_override,
            cancel,
        )?;
        Ok((out.pcm, out.stats))
    }

    /// Synthesize native audio and also return generated acoustic patches (`[P][patch_size * feat_dim]`)
    /// so CLI benchmarks can build a voice-locking `VoxCpmVoicePrompt` identical to streaming playback.
    pub fn synthesize_native_44k_with_patches(
        &self,
        profile: &DeviceProfile,
        cfg: &VoxCpmGenerateConfig,
        ar_threads_override: Option<usize>,
        voc_threads_override: Option<usize>,
        cancel: &CancelToken,
    ) -> Result<VoxCpmNativeSynthOutput, TtsError> {
        let ar_threads = ar_threads_override
            .unwrap_or_else(|| profile.ar_worker_cores().len().clamp(1, 6));
        let voc_threads = voc_threads_override
            .unwrap_or_else(|| profile.vocoder_worker_cores().len().clamp(1, 4));
        let ar_pool = ClusterThreadPool::for_role(profile, ClusterRole::PerfSteady, Some(ar_threads));
        let voc_pool =
            ClusterThreadPool::for_role(profile, ClusterRole::VocoderAsync, Some(voc_threads));

        let max_attempts = if cfg.retry_badcase {
            cfg.retry_badcase_max_times.max(1)
        } else {
            1
        };
        let mut attempt_cfg = cfg.clone();

        for attempt in 0..max_attempts {
            let t_wall = Instant::now();
            let (patch_tx, patch_rx) = mpsc::sync_channel::<Vec<f32>>(VOCODER_JOB_QUEUE_CAPACITY);
            let p_frames = self.dims.patch_size;
            let ar_done_flag = AtomicBool::new(false);
            let can_takeover = voc_threads_override.is_none()
                && profile.all_non_little_cores().len() > voc_pool.num_threads();

            let (pcm_result, vae_ms, ttfa_ms) = std::thread::scope(|s| {
                let audio_vae = &self.audio_vae;
                let voc_pool_ref = &voc_pool;
                let ar_done_ref = &ar_done_flag;
                let voc_handle = s.spawn(move || -> Result<(Vec<f32>, f64, f64), TtsError> {
                    let mut state = audio_vae.new_stream_state();
                    let mut pcm = Vec::new();
                    let mut vae_total_ms = 0.0f64;
                    let mut first_audio_ms = 0.0f64;
                    let mut all_cores_pool: Option<ClusterThreadPool> = None;
                    let mut batch_buf: Vec<f32> = Vec::new();
                    while let Ok(patch) = patch_rx.recv() {
                        if cancel.is_cancelled() {
                            return Err(TtsError::Cancelled);
                        }
                        batch_buf.clear();
                        batch_buf.extend_from_slice(&patch);
                        let mut batched_patches = 1usize;
                        // After emitting first patch for <500ms TTFA, coalesce any immediately
                        // queued patches (up to 4) so AudioVAE runs larger M tiles (8..16) on vfmaq_f16!
                        if first_audio_ms > 0.0 {
                            while batched_patches < 4 {
                                match patch_rx.try_recv() {
                                    Ok(next_p) => {
                                        batch_buf.extend_from_slice(&next_p);
                                        batched_patches += 1;
                                    }
                                    Err(_) => break,
                                }
                            }
                        }
                        if can_takeover
                            && all_cores_pool.is_none()
                            && ar_done_ref.load(Ordering::Acquire)
                        {
                            // Eco cool tail: expand onto high-efficiency Perf cluster (6xPerf)
                            // instead of spiking 4.32 GHz Prime cores!
                            let tail_role = if profile.ar_worker_cores().len() > voc_pool_ref.num_threads() {
                                ClusterRole::PerfSteady
                            } else {
                                ClusterRole::AllNonLittle
                            };
                            all_cores_pool = Some(ClusterThreadPool::for_role(
                                profile,
                                tail_role,
                                None,
                            ));
                        }
                        let active_pool = all_cores_pool.as_ref().unwrap_or(voc_pool_ref);

                        let tv = Instant::now();
                        let chunk = audio_vae.decode_chunk_stateful(
                            active_pool,
                            &mut state,
                            &batch_buf,
                            batched_patches * p_frames,
                            cancel,
                        )?;
                        vae_total_ms += tv.elapsed().as_secs_f64() * 1000.0;
                        if first_audio_ms == 0.0 && !chunk.is_empty() {
                            first_audio_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
                        }
                        pcm.extend_from_slice(&chunk);
                    }
                    Ok((pcm, vae_total_ms, first_audio_ms))
                });

                let ar_res = self.generate_latents_streaming_detailed(
                    &ar_pool,
                    &attempt_cfg,
                    cancel,
                    |_idx, patch| {
                        let _ = patch_tx.send(patch.to_vec());
                        Ok(())
                    },
                );
                // Signal AudioVAE that AR+LocDiT is done so tail patches can expand onto all big cores.
                ar_done_ref.store(true, Ordering::Release);
                drop(patch_tx);

                let voc_res = voc_handle
                    .join()
                    .map_err(|_| TtsError::Internal("AudioVAE worker thread panicked".into()))?;
                let (latents, stopped_by_head, text_tokens, brk) = ar_res?;
                let (pcm, vae_ms, ttfa_ms) = voc_res?;
                Ok::<_, TtsError>((
                    (pcm, latents, stopped_by_head, text_tokens, brk),
                    vae_ms,
                    ttfa_ms,
                ))
            })?;

            let (pcm, latents, stopped_by_head, text_tokens, brk) = pcm_result;
            let patches = latents.len() / (self.dims.patch_size * self.dims.feat_dim).max(1);

            let is_badcase = cfg.retry_badcase
                && text_tokens > 0
                && !stopped_by_head
                && (patches as f32) >= (text_tokens as f32) * cfg.retry_badcase_ratio_threshold;
            if is_badcase && attempt + 1 < max_attempts {
                attempt_cfg.seed = attempt_cfg.seed.wrapping_add(1);
                continue;
            }

            let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
            let audio_sec = (pcm.len() as f64) / (self.dims.sample_rate as f64);
            let rtf = if audio_sec > 1e-6 {
                wall_ms / (audio_sec * 1000.0)
            } else {
                0.0
            };

            let pd = (self.dims.patch_size * self.dims.feat_dim).max(1);
            let patch_vecs: Vec<Vec<f32>> = latents.chunks_exact(pd).map(|c| c.to_vec()).collect();
            return Ok(VoxCpmNativeSynthOutput {
                pcm,
                patches: patch_vecs,
                stats: VoxCpmSynthStats {
                    text_tokens,
                    patches_generated: patches,
                    stopped_by_head,
                    prefill_ms: brk.prefill_ms,
                    ar_dit_ms: brk.ar_dit_ms,
                    lm_ms: brk.lm_ms,
                    locdit_ms: brk.locdit_ms,
                    locenc_ms: brk.locenc_ms,
                    vae_ms,
                    ttfa_ms,
                    wall_ms,
                    audio_sec,
                    rtf,
                    ar_threads,
                    vocoder_threads: voc_threads,
                    loc_enc_backend: self.loc_enc_backend_name().to_string(),
                    cpu_loc_enc_loaded: self.has_cpu_loc_enc(),
                },
            });
        }

        Err(TtsError::Internal("VoxCPM synthesis attempts exhausted".into()))
    }

    /// Synthesize multiple sentences in waves of up to `batch_size` (`1..=4`) using batched
    /// `MiniCpmBackbone::decode_step_batch` (amortizing 28L base_lm + 8L residual_lm bandwidth across
    /// active lanes with active-lane compaction) and batched HTP `LocDiT` / `LocEnc` (when available),
    /// while streaming lane-0 live and flushing subsequent lanes in strict sentence order onto the
    /// dedicated `AudioVAE` thread with 180 ms inter-sentence pauses!
    /// Public contract stays flat for `voice-cli` compatibility.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_sentences_batch(
        &self,
        sentences: &[String],
        batch_size: usize,
        cfg: &VoxCpmGenerateConfig,
        profile: &DeviceProfile,
        ar_threads_override: Option<usize>,
        voc_threads_override: Option<usize>,
        cancel: &CancelToken,
    ) -> Result<(Vec<f32>, VoxCpmBatchStats), TtsError> {
        let batch_size = batch_size.clamp(1, 4);
        if sentences.is_empty() {
            return Ok((
                Vec::new(),
                VoxCpmBatchStats {
                    batch_size,
                    execution_profile: self.execution_profile.to_string(),
                    loc_dit_backend: self.loc_dit_backend_name().to_string(),
                    loc_enc_backend: self.loc_enc_backend_name().to_string(),
                    cpu_loc_dit_loaded: self.has_cpu_loc_dit(),
                    cpu_loc_enc_loaded: self.has_cpu_loc_enc(),
                    loc_dit_b4_active: self.has_loc_dit_b4(),
                    loc_enc_b4_active: self.has_loc_enc_b4(),
                    peak_rss_mb: read_peak_rss_mb_proc(),
                    ..Default::default()
                },
            ));
        }

        let ar_threads = ar_threads_override
            .unwrap_or_else(|| profile.ar_worker_cores_for_batch(batch_size).len().clamp(1, 6));
        let voc_threads = voc_threads_override
            .unwrap_or_else(|| profile.vocoder_worker_cores().len().clamp(1, 4));
        let ar_pool = ClusterThreadPool::for_role(profile, ClusterRole::PerfSteady, Some(ar_threads));
        let voc_pool =
            ClusterThreadPool::for_role(profile, ClusterRole::VocoderAsync, Some(voc_threads));

        let t_wall = Instant::now();
        let p = self.dims.patch_size;
        let native_sr = self.dims.sample_rate;
        let pause_samples = (native_sr as usize * INTER_SENTENCE_PAUSE_MS) / 1000;

        enum BatchVocMsg {
            Patch(Vec<f32>),
            SentenceBreak,
        }

        let (patch_tx, patch_rx) = mpsc::sync_channel::<BatchVocMsg>(VOCODER_JOB_QUEUE_CAPACITY * 2);
        let ar_done_flag = AtomicBool::new(false);
        let ar_failed = AtomicBool::new(false);
        let can_takeover = voc_threads_override.is_none()
            && profile.all_non_little_cores().len() > voc_pool.num_threads();

        let (gen_stats, pcm, vae_ms, ttfa_ms) = std::thread::scope(|s| {
            let audio_vae = &self.audio_vae;
            let voc_pool_ref = &voc_pool;
            let ar_done_ref = &ar_done_flag;
            let ar_failed_ref = &ar_failed;
            let voc_handle = s.spawn(move || -> Result<(Vec<f32>, f64, f64), TtsError> {
                let mut state = audio_vae.new_stream_state();
                let mut pcm = Vec::new();
                let mut vae_total_ms = 0.0f64;
                let mut first_audio_ms = 0.0f64;
                let mut all_cores_pool: Option<ClusterThreadPool> = None;
                let mut batch_buf: Vec<f32> = Vec::new();

                while let Ok(msg) = patch_rx.recv() {
                    if cancel.is_cancelled() || ar_failed_ref.load(Ordering::Acquire) {
                        return Err(TtsError::Cancelled);
                    }
                    match msg {
                        BatchVocMsg::SentenceBreak => {
                            if pause_samples > 0 {
                                pcm.resize(pcm.len() + pause_samples, 0.0);
                            }
                            state = audio_vae.new_stream_state();
                        }
                        BatchVocMsg::Patch(patch) => {
                            batch_buf.clear();
                            batch_buf.extend_from_slice(&patch);
                            let mut batched_patches = 1usize;
                            let mut hit_break = false;
                            if first_audio_ms > 0.0 {
                                while batched_patches < 4 {
                                    match patch_rx.try_recv() {
                                        Ok(BatchVocMsg::Patch(next_p)) => {
                                            batch_buf.extend_from_slice(&next_p);
                                            batched_patches += 1;
                                        }
                                        Ok(BatchVocMsg::SentenceBreak) => {
                                            hit_break = true;
                                            break;
                                        }
                                        Err(_) => break,
                                    }
                                }
                            }
                            if can_takeover
                                && all_cores_pool.is_none()
                                && ar_done_ref.load(Ordering::Acquire)
                            {
                                let tail_role =
                                    if profile.ar_worker_cores().len() > voc_pool_ref.num_threads() {
                                        ClusterRole::PerfSteady
                                    } else {
                                        ClusterRole::AllNonLittle
                                    };
                                all_cores_pool =
                                    Some(ClusterThreadPool::for_role(profile, tail_role, None));
                            }
                            let active_pool = all_cores_pool.as_ref().unwrap_or(voc_pool_ref);
                            let tv = Instant::now();
                            let chunk = audio_vae.decode_chunk_stateful(
                                active_pool,
                                &mut state,
                                &batch_buf,
                                batched_patches * p,
                                cancel,
                            )?;
                            vae_total_ms += tv.elapsed().as_secs_f64() * 1000.0;
                            if first_audio_ms == 0.0 && !chunk.is_empty() {
                                first_audio_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
                            }
                            pcm.extend_from_slice(&chunk);

                            if hit_break {
                                if pause_samples > 0 {
                                    pcm.resize(pcm.len() + pause_samples, 0.0);
                                }
                                state = audio_vae.new_stream_state();
                            }
                        }
                    }
                }
                Ok((pcm, vae_total_ms, first_audio_ms))
            });

            // Generation thread (main scoped body)
            let total_sentences = sentences.len();
            let gen_res = self.generate_latents_sentences_batch(
                &ar_pool,
                sentences,
                batch_size,
                cfg,
                cancel,
                |ev| match ev {
                    BatchPatchEvent::Patch { patch, .. } => patch_tx
                        .send(BatchVocMsg::Patch(patch))
                        .map_err(|_| TtsError::Cancelled),
                    BatchPatchEvent::SegmentBreak { .. } => patch_tx
                        .send(BatchVocMsg::SentenceBreak)
                        .map_err(|_| TtsError::Cancelled),
                    BatchPatchEvent::SentenceEnd { sentence_idx } => {
                        if sentence_idx + 1 < total_sentences {
                            patch_tx
                                .send(BatchVocMsg::SentenceBreak)
                                .map_err(|_| TtsError::Cancelled)
                        } else {
                            Ok(())
                        }
                    }
                },
            );

            if gen_res.is_err() {
                ar_failed_ref.store(true, Ordering::Release);
            }
            ar_done_ref.store(true, Ordering::Release);
            drop(patch_tx);

            let voc_res = voc_handle
                .join()
                .map_err(|_| TtsError::Internal("AudioVAE worker thread panicked".into()))?;
            let gen = gen_res?;
            let (pcm, vae_ms, ttfa_ms) = voc_res?;
            Ok::<_, TtsError>((gen, pcm, vae_ms, ttfa_ms))
        })?;

        let (prefill_ms, lm_ms, locdit_ms, locenc_ms, per_sentence_patches) = gen_stats;
        let total_patches: usize = per_sentence_patches.iter().sum();
        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        let audio_sec = (pcm.len() as f64) / (native_sr as f64);
        let rtf = if audio_sec > 1e-6 {
            wall_ms / (audio_sec * 1000.0)
        } else {
            0.0
        };

        Ok((
            pcm,
            VoxCpmBatchStats {
                sentences: sentences.len(),
                batch_size,
                total_patches,
                audio_sec,
                prefill_ms,
                lm_ms,
                locdit_ms,
                locenc_ms,
                vae_ms,
                ttfa_ms,
                wall_ms,
                rtf,
                peak_rss_mb: read_peak_rss_mb_proc(),
                execution_profile: self.execution_profile.to_string(),
                loc_dit_backend: self.loc_dit_backend_name().to_string(),
                loc_enc_backend: self.loc_enc_backend_name().to_string(),
                cpu_loc_dit_loaded: self.has_cpu_loc_dit(),
                cpu_loc_enc_loaded: self.has_cpu_loc_enc(),
                loc_dit_b4_active: self.has_loc_dit_b4() && batch_size > 1,
                loc_enc_b4_active: self.has_loc_enc_b4() && batch_size > 1,
                per_sentence_patches,
            },
        ))
    }
}
