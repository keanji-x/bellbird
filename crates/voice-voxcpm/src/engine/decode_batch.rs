//! Intra-paragraph batched (B=1..=4) autoregressive + LocDiT patch generation loop
//! with active-lane compaction and ordered lane flushing.

use std::sync::atomic::AtomicU8;
use std::time::Instant;

use voice_contract::{CancelToken, ThermalLevel, TtsError};
use voice_hal::{ClusterThreadPool, StaticArena};
use voice_nn::KvCache;
use voice_runtime::diagnostics;
use voice_runtime::thermal;

use crate::accel::{LmDecodeLanes, PatchSolveInput};
use crate::backbone::{BatchDecodeCtx, MiniCpmScratch};
use crate::local_modules::{LocDiTBuffers, RngState};
use crate::scheduler;
use crate::scheduler::stream::{current_level, BatchPools, ThermalBackoff};

use super::prefill::PrefillCtx;
use super::{
    effective_patch_diffusion_steps, DitWorkspace, EncodePatchesCtx, VoxCpm15Engine,
    VoxCpmGenerateConfig,
};

/// Optional thermal/runway controls for batched latent generation.
pub(crate) struct BatchThermalOpts<'a> {
    pub(crate) thermal_status: Option<&'a AtomicU8>,
    pub(crate) feedback: Option<&'a scheduler::PlaybackRunway>,
}

/// Request options for [`VoxCpm15Engine::generate_latents_sentences_batch_with_thermal`].
pub(crate) struct BatchGenRequest<'a> {
    pub(crate) batch_size: usize,
    pub(crate) cfg: &'a VoxCpmGenerateConfig,
    pub(crate) thermal: BatchThermalOpts<'a>,
}

impl<'a> VoxCpm15Engine<'a> {

    /// Core batched latent generator shared by both offline batch benchmarking and live
    /// pull-based `Batch=4` streaming (`VoxCpm15Pipeline::synthesize_batch_stream`).
    ///
    /// Streams lane 0 live and flushes lanes `1..w-1` in strict sentence order, emitting an
    /// explicit [`BatchPatchEvent::SentenceEnd`] after every sentence (including empty ones).
    pub(crate) fn generate_latents_sentences_batch<F>(
        &self,
        ar_pool: &ClusterThreadPool,
        sentences: &[String],
        batch_size: usize,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        on_event: F,
    ) -> Result<(f64, f64, f64, f64, Vec<usize>), TtsError>
    where
        F: FnMut(BatchPatchEvent) -> Result<(), TtsError>,
    {
        self.generate_latents_sentences_batch_with_thermal(
            BatchPools::Offline(ar_pool),
            sentences,
            &BatchGenRequest {
                batch_size,
                cfg,
                thermal: BatchThermalOpts {
                    thermal_status: None,
                    feedback: None,
                },
            },
            cancel,
            &mut ThermalBackoff::default(),
            on_event,
        )
    }

    pub(crate) fn generate_latents_sentences_batch_with_thermal<F>(
        &self,
        mut pools: BatchPools<'_>,
        sentences: &[String],
        req: &BatchGenRequest<'_>,
        cancel: &CancelToken,
        heat: &mut ThermalBackoff,
        mut on_event: F,
    ) -> Result<(f64, f64, f64, f64, Vec<usize>), TtsError>
    where
        F: FnMut(BatchPatchEvent) -> Result<(), TtsError>,
    {
        let cfg = req.cfg;
        let thermal_status = req.thermal.thermal_status;
        let feedback = req.thermal.feedback;
        let batch_size = req.batch_size.clamp(1, 4);
        let h = self.dims.hidden_size;
        let enc_h = self.dims.enc_hidden_size;
        let dit_h = self.dims.dit_hidden_size;
        let mu_dim = if self.dims.is_v2 { 2 * dit_h } else { dit_h };
        let p = self.dims.patch_size;
        let d = self.dims.feat_dim;
        let pd = p * d;
        let kv_dim = self.dims.num_kv_heads * self.dims.head_dim;
        let fsq_dim = self.dims.fsq_latent_dim;

        let arena = StaticArena::new(8 * 1024 * 1024);
        let mut scratch = MiniCpmScratch::default();
        let mut dit_bufs = if self.feat_decoder.is_some() {
            Some(LocDiTBuffers::new(dit_h, p, d, self.dims.is_v2))
        } else {
            None
        };

        let active_prompt = self.resolve_active_prompt(cfg);

        // Reusable per-step batched scratch buffers (sized for max wave width = 4)
        let mut lm_hiddens_act = vec![0.0f32; 4 * h];
        let mut res_hiddens_act = vec![0.0f32; 4 * h];
        let mut dit_h1_act = vec![0.0f32; 4 * dit_h];
        let mut dit_h2_act = vec![0.0f32; 4 * dit_h];
        let mut mu_batch = vec![0.0f32; 4 * mu_dim];
        let mut prefix_batch = vec![0.0f32; 4 * pd];
        let mut noise_batch = vec![0.0f32; 4 * pd];
        let mut pred_patches = vec![0.0f32; 4 * pd];
        let mut pred_patches_next = vec![0.0f32; 4 * pd];
        let mut stop_tmp = vec![0.0f32; 4 * h];
        let mut enc_seq_batch = vec![0.0f32; 4 * (1 + p) * enc_h];
        let mut enc_cls_batch = vec![0.0f32; 4 * enc_h];
        let mut curr_embeds = vec![0.0f32; 4 * h];
        let mut next_lm_raw = vec![0.0f32; 4 * h];
        let mut fsq_latent_batch = vec![0.0f32; 4 * fsq_dim];
        let mut next_lm_hidden = vec![0.0f32; 4 * h];
        let mut res_cat_batch = vec![0.0f32; 4 * 2 * h];
        let mut res_in_batch = vec![0.0f32; 4 * h];
        let mut next_res_hidden = vec![0.0f32; 4 * h];
        let mut fsq_single = vec![0.0f32; fsq_dim];
        let mut enc_seq_single = vec![0.0f32; (1 + p) * enc_h];

        let mut prefill_ms = 0.0f64;
        let mut lm_ms = 0.0f64;
        let mut locdit_ms = 0.0f64;
        let mut locenc_ms = 0.0f64;
        let mut per_sentence_patches = vec![0usize; sentences.len()];
        let mut limited = None;

        let mut lm_session = self
            .external_lm
            .as_deref()
            .map(|lm| lm.acquire_session(cancel))
            .transpose()?;
        let mut positions = [0usize; 4];
        let mut cos = vec![0.; 4 * self.dims.head_dim];
        let mut sin = vec![0.; 4 * self.dims.head_dim];
        let mut planner = scheduler::WavePlanner::default();
        let mut wave_start = 0usize;
        while wave_start < sentences.len() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let ar_pool = match &mut pools {
                BatchPools::Offline(pool) => *pool,
                BatchPools::Streaming(live, profile) => {
                    let level = thermal_status.map_or(ThermalLevel::None, current_level);
                    live.refresh(profile, level);
                    diagnostics::log(|| format!(
                        "stage=vox_schedule batch=4 wave={wave_start} thermal={level:?} ar={:?} voc_threads={}",
                        live.ar.active_core_ids(), live.voc_threads(),
                    ));
                    &live.ar
                }
            };
            let runway = feedback.and_then(scheduler::PlaybackRunway::remaining);
            let w = planner.choose(&sentences[wave_start..], batch_size, runway);
            let wave_end = wave_start + w;
            let wave_clock = Instant::now();
            diagnostics::log(|| format!(
                "wave start={wave_start} width={w} runway={runway:?}"
            ));

            let mut base_kvs: Vec<KvCache> = Vec::with_capacity(w);
            let mut res_kvs: Vec<KvCache> = Vec::with_capacity(w);
            let mut lane_lm_hidden: Vec<Vec<f32>> = vec![vec![0.0f32; h]; w];
            let mut lane_res_hidden: Vec<Vec<f32>> = vec![vec![0.0f32; h]; w];
            let mut lane_prefix_cond: Vec<Vec<f32>> = vec![vec![0.0f32; pd]; w];
            let mut lane_latents: Vec<Vec<f32>> = vec![Vec::new(); w];
            let mut lane_rngs: Vec<RngState> = Vec::with_capacity(w);
            let mut lane_max_len: Vec<usize> = vec![0usize; w];
            let mut lane_finished: Vec<bool> = vec![false; w];
            let mut lane_patches_sent: Vec<usize> = vec![0usize; w];
            let mut active: Vec<usize> = Vec::with_capacity(w);

            // Stage 1: Per-sentence Prefill into independent (base_kv[b], res_kv[b])
            let t_pre = Instant::now();
            for b in 0..w {
                let global_idx = wave_start + b;
                let sentence = &sentences[global_idx];
                lane_rngs.push(RngState::new(cfg.seed.wrapping_add(global_idx as u64)));

                let Some(pre) = self.prefill_sentence(
                    &mut PrefillCtx {
                        pool: ar_pool,
                        hint: heat.limit(cfg.prefill_perf_hint.unwrap_or(cfg.perf_hint), thermal_status),
                        arena: &arena,
                        ext_lm: lm_session.as_deref_mut(),
                        enc_seq: &mut enc_seq_single,
                        fsq_latent: &mut fsq_single,
                        scratch: &mut scratch,
                    },
                    sentence,
                    active_prompt,
                    cfg,
                    cancel,
                )?
                else {
                    base_kvs.push(KvCache::new(self.dims.base_lm_layers, kv_dim, 64));
                    res_kvs.push(KvCache::new(self.dims.residual_lm_layers, kv_dim, 64));
                    lane_finished[b] = true;
                    continue;
                };

                if let Some(lm) = lm_session.as_deref_mut() {
                    if w > 1 {
                        lm.save_prefill_lane(b, pre.prefill_len, cancel)?;
                    }
                    positions[b] = pre.prefill_len;
                }
                lane_max_len[b] = pre.effective_max_len;
                lane_lm_hidden[b] = pre.lm_hidden;
                lane_res_hidden[b] = pre.res_hidden;
                lane_prefix_cond[b] = pre.prefix_cond;
                if pre.base_kv.len() < self.rope.max_seq && pre.effective_max_len > 0 {
                    active.push(b);
                } else {
                    lane_finished[b] = true;
                }
                base_kvs.push(pre.base_kv);
                res_kvs.push(pre.res_kv);
            }
            prefill_ms += t_pre.elapsed().as_secs_f64() * 1000.0;

            let mut current_stream_lane = 0usize;
            let mut flush_stream = |current_stream_lane: &mut usize,
                                    lane_latents: &[Vec<f32>],
                                    lane_patches_sent: &mut [usize],
                                    lane_finished: &[bool]|
             -> Result<(), TtsError> {
                while *current_stream_lane < w {
                    let b = *current_stream_lane;
                    let global_idx = wave_start + b;
                    let ready = lane_latents[b].len() / pd;
                    while lane_patches_sent[b] < ready {
                        let idx = lane_patches_sent[b];
                        let slice = &lane_latents[b][idx * pd..(idx + 1) * pd];
                        on_event(BatchPatchEvent::Patch {
                            sentence_idx: global_idx,
                            patch: slice.to_vec(),
                        })?;
                        lane_patches_sent[b] += 1;
                    }
                    if lane_finished[b] {
                        on_event(BatchPatchEvent::SentenceEnd {
                            sentence_idx: global_idx,
                        })?;
                        *current_stream_lane += 1;
                    } else {
                        break;
                    }
                }
                Ok(())
            };

            // Flush any empty leading sentences immediately
            flush_stream(
                &mut current_stream_lane,
                &lane_latents,
                &mut lane_patches_sent,
                &lane_finished,
            )?;

            // Stage 2: Batched Patch Loop with Active-Lane Compaction
            let wave_max_steps = lane_max_len.iter().copied().max().unwrap_or(0);
            for step in 0..wave_max_steps {
                if active.is_empty() {
                    break;
                }
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                let pool = thermal::frame_pool(ar_pool, &mut limited, thermal_status);
                let cpu = self.cpu_backend(pool, &arena);
                let active_perf_hint = heat.limit(cfg.perf_hint, thermal_status);
                let n_act = active.len();

                // 1. Batched mu_batch [n_act, mu_dim] via lm_to_dit_proj & res_to_dit_proj
                let t_proj = Instant::now();
                for (a, &b) in active.iter().enumerate() {
                    lm_hiddens_act[a * h..(a + 1) * h].copy_from_slice(&lane_lm_hidden[b]);
                    res_hiddens_act[a * h..(a + 1) * h].copy_from_slice(&lane_res_hidden[b]);
                    prefix_batch[a * pd..(a + 1) * pd].copy_from_slice(&lane_prefix_cond[b]);
                }
                self.lm_to_dit_proj.forward(
                    &cpu,
                    n_act,
                    &lm_hiddens_act[..n_act * h],
                    &mut dit_h1_act[..n_act * dit_h],
                );
                self.res_to_dit_proj.forward(
                    &cpu,
                    n_act,
                    &res_hiddens_act[..n_act * h],
                    &mut dit_h2_act[..n_act * dit_h],
                );
                for a in 0..n_act {
                    let h1 = &dit_h1_act[a * dit_h..(a + 1) * dit_h];
                    let h2 = &dit_h2_act[a * dit_h..(a + 1) * dit_h];
                    let dst = &mut mu_batch[a * mu_dim..(a + 1) * mu_dim];
                    if self.dims.is_v2 {
                        dst[..dit_h].copy_from_slice(h1);
                        dst[dit_h..2 * dit_h].copy_from_slice(h2);
                    } else {
                        for i in 0..dit_h {
                            dst[i] = h1[i] + h2[i];
                        }
                    }
                }
                lm_ms += t_proj.elapsed().as_secs_f64() * 1000.0;

                // 2. Per-lane deterministic noise + LocDiT (HTP B=4 -> HTP B=1 -> CPU)
                let t_dit = Instant::now();
                for (a, &b) in active.iter().enumerate() {
                    for v in noise_batch[a * pd..(a + 1) * pd].iter_mut() {
                        *v = lane_rngs[b].next_normal() * cfg.temperature;
                    }
                }
                let patch_steps = effective_patch_diffusion_steps(
                    step,
                    cfg.inference_timesteps,
                    self.dims.dit_mean_mode,
                );
                let solve_in = PatchSolveInput {
                    batch_size: n_act,
                    patch_size: p,
                    feat_dim: d,
                    mu: &mu_batch[..n_act * mu_dim],
                    prefix_cond: &prefix_batch[..n_act * pd],
                    init_noise: &noise_batch[..n_act * pd],
                    steps: patch_steps,
                    cfg_scale: cfg.cfg_value,
                    use_cfg_zero_star: cfg.use_cfg_zero_star,
                    perf_hint: active_perf_hint,
                };
                let mut ws = DitWorkspace {
                    dit_bufs: dit_bufs.as_mut(),
                    scratch: &mut scratch,
                };
                self.solve_loc_dit_patches(
                    pool,
                    &arena,
                    &solve_in,
                    &mut ws,
                    &mut pred_patches[..n_act * pd],
                    cancel,
                )?;
                locdit_ms += t_dit.elapsed().as_secs_f64() * 1000.0;

                // 3. Store patches and evaluate StopPredictor BEFORE advancing LMs!
                for (a, &b) in active.iter().enumerate() {
                    let patch_slice = &pred_patches[a * pd..(a + 1) * pd];
                    lane_latents[b].extend_from_slice(patch_slice);
                    lane_prefix_cond[b].copy_from_slice(patch_slice);
                }

                let t_stop = Instant::now();
                let mut stop_flags = [false; 4];
                self.stop_predictor.should_stop_batch(
                    &cpu,
                    n_act,
                    &lm_hiddens_act[..n_act * h],
                    &mut stop_tmp,
                    &mut stop_flags,
                );
                lm_ms += t_stop.elapsed().as_secs_f64() * 1000.0;

                // Active-lane compaction
                let mut next_active_pairs: Vec<(usize, usize)> = Vec::with_capacity(n_act);
                let mut next_active: Vec<usize> = Vec::with_capacity(n_act);
                for (a, &b) in active.iter().enumerate() {
                    let hit_stop = step > cfg.min_len && stop_flags[a];
                    let hit_cap =
                        step + 1 >= lane_max_len[b] || base_kvs[b].len() + 1 >= self.rope.max_seq;
                    if hit_stop || hit_cap {
                        lane_finished[b] = true;
                    } else {
                        next_active_pairs.push((a, b));
                        next_active.push(b);
                    }
                }

                // Stream newly produced patches & flush completed lanes to AudioVAE!
                flush_stream(
                    &mut current_stream_lane,
                    &lane_latents,
                    &mut lane_patches_sent,
                    &lane_finished,
                )?;

                if next_active.is_empty() {
                    active.clear();
                    break;
                }
                let n_next = next_active.len();

                // 4. Batched LocEnc (HTP B=4 -> HTP B=1 -> CPU batched)
                let t_enc = Instant::now();
                for (j, &(old_a, _)) in next_active_pairs.iter().enumerate() {
                    pred_patches_next[j * pd..(j + 1) * pd]
                        .copy_from_slice(&pred_patches[old_a * pd..(old_a + 1) * pd]);
                }
                let mut enc_ctx = EncodePatchesCtx {
                    pool,
                    arena: &arena,
                    perf_hint: active_perf_hint,
                    enc_seq: &mut enc_seq_batch,
                    enc_cls: &mut enc_cls_batch,
                    scratch: &mut scratch,
                };
                self.encode_patches(
                    &mut enc_ctx,
                    n_next,
                    &pred_patches_next[..n_next * pd],
                    &mut curr_embeds[..n_next * h],
                    cancel,
                )?;
                locenc_ms += t_enc.elapsed().as_secs_f64() * 1000.0;

                // 5. Batched LM step: base_lm -> FSQ -> fusion -> residual_lm
                let t_lm = Instant::now();
                if let Some(lm) = lm_session.as_deref_mut() {
                    for &b in &next_active {
                        let range = b * self.dims.head_dim..(b + 1) * self.dims.head_dim;
                        self.rope.fill_cos_sin_full(
                            positions[b],
                            &mut cos[range.clone()],
                            &mut sin[range],
                        );
                    }
                    if w == 1 {
                        lm.step_base(
                            &curr_embeds[..h],
                            positions[0],
                            &cos[..self.dims.head_dim],
                            &sin[..self.dims.head_dim],
                            active_perf_hint,
                            &mut next_lm_raw[..h],
                            cancel,
                        )?;
                    } else {
                        lm.decode_lanes(
                            &LmDecodeLanes {
                                ids: &next_active,
                                positions: &positions,
                                x: &curr_embeds[..n_next * h],
                                rope: Some((&cos, &sin)),
                                hint: active_perf_hint,
                            },
                            &mut next_lm_raw[..n_next * h],
                            cancel,
                        )?;
                    }
                } else {
                    let base_lm = self.base_lm.as_ref().ok_or_else(|| {
                        TtsError::InvalidArgument(
                            "batched VoxCPM requires CPU base_lm (disable FullHtpVox2)".into(),
                        )
                    })?;
                    base_lm.decode_step_batch(
                        &cpu,
                        &self.rope,
                        &curr_embeds[..n_next * h],
                        &mut next_lm_raw[..n_next * h],
                        &mut BatchDecodeCtx {
                            active_lanes: &next_active,
                            kv_caches: &mut base_kvs,
                            scratch: &mut scratch,
                        },
                        cancel,
                    )?;
                }
                self.fsq_layer.forward_batch(
                    &cpu,
                    n_next,
                    &next_lm_raw[..n_next * h],
                    &mut fsq_latent_batch,
                    &mut next_lm_hidden[..n_next * h],
                );
                if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
                    for j in 0..n_next {
                        let dst = &mut res_cat_batch[j * 2 * h..(j + 1) * 2 * h];
                        dst[..h].copy_from_slice(&next_lm_hidden[j * h..(j + 1) * h]);
                        dst[h..2 * h].copy_from_slice(&curr_embeds[j * h..(j + 1) * h]);
                    }
                    fusion_proj.forward(
                        &cpu,
                        n_next,
                        &res_cat_batch[..n_next * 2 * h],
                        &mut res_in_batch[..n_next * h],
                    );
                } else {
                    for i in 0..n_next * h {
                        res_in_batch[i] = next_lm_hidden[i] + curr_embeds[i];
                    }
                }
                if let Some(lm) = lm_session.as_deref_mut() {
                    if w == 1 {
                        lm.step_res(
                            &res_in_batch[..h],
                            positions[0],
                            active_perf_hint,
                            &mut next_res_hidden[..h],
                            cancel,
                        )?;
                    } else {
                        lm.decode_lanes(
                            &LmDecodeLanes {
                                ids: &next_active,
                                positions: &positions,
                                x: &res_in_batch[..n_next * h],
                                rope: None,
                                hint: active_perf_hint,
                            },
                            &mut next_res_hidden[..n_next * h],
                            cancel,
                        )?;
                    }
                    for &b in &next_active {
                        positions[b] += 1;
                    }
                } else {
                    let residual_lm = self.residual_lm.as_ref().ok_or_else(|| {
                        TtsError::InvalidArgument(
                            "batched VoxCPM requires CPU residual_lm (disable FullHtpVox2)".into(),
                        )
                    })?;
                    residual_lm.decode_step_batch(
                        &cpu,
                        &self.rope,
                        &res_in_batch[..n_next * h],
                        &mut next_res_hidden[..n_next * h],
                        &mut BatchDecodeCtx {
                            active_lanes: &next_active,
                            kv_caches: &mut res_kvs,
                            scratch: &mut scratch,
                        },
                        cancel,
                    )?;
                }
                for (j, &b) in next_active.iter().enumerate() {
                    lane_lm_hidden[b].copy_from_slice(&next_lm_hidden[j * h..(j + 1) * h]);
                    lane_res_hidden[b].copy_from_slice(&next_res_hidden[j * h..(j + 1) * h]);
                }
                lm_ms += t_lm.elapsed().as_secs_f64() * 1000.0;

                active = next_active;
            }

            // Mark any remaining lanes finished (e.g. if wave_max_steps reached) & flush all
            for f in lane_finished.iter_mut() {
                *f = true;
            }
            flush_stream(
                &mut current_stream_lane,
                &lane_latents,
                &mut lane_patches_sent,
                &lane_finished,
            )?;

            for b in 0..w {
                per_sentence_patches[wave_start + b] = lane_latents[b].len() / pd;
            }
            let elapsed = wave_clock.elapsed().as_secs_f64();
            planner.observe(&sentences[wave_start..wave_end], elapsed);
            diagnostics::log(|| format!("wave queued end={wave_end} elapsed={elapsed:.3}"));
            wave_start = wave_end;
        }

        Ok((prefill_ms, lm_ms, locdit_ms, locenc_ms, per_sentence_patches))
    }
}

pub(crate) enum BatchPatchEvent {
    Patch { sentence_idx: usize, patch: Vec<f32> },
    /// Reset AudioVAE/resampler between sub-segments of the same caller sentence without closing it.
    SegmentBreak { sentence_idx: usize },
    SentenceEnd { sentence_idx: usize },
}

