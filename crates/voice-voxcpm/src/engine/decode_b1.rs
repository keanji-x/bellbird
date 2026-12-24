//! Single-stream (B=1) autoregressive + LocDiT patch generation loop.

use std::sync::atomic::AtomicU8;
use std::time::Instant;

use voice_contract::{CancelToken, TtsError};
use voice_hal::{ClusterThreadPool, StaticArena};
use voice_runtime::diagnostics;
use voice_runtime::observation;
use voice_runtime::thermal;

use crate::accel::PatchSolveInput;
use crate::backbone::CausalStepCtx;
use crate::local_modules::{LocDiTBuffers, RngState};
use crate::profile::{Stage, StageTimer};
use crate::scheduler::stream::ThermalBackoff;

use super::prefill::PrefillCtx;
use super::{
    effective_patch_diffusion_steps, DitWorkspace, EncodePatchesCtx, PrefilledSentence,
    VoxCpm15Engine, VoxCpmGenerateConfig, VoxCpmStageBreakdown,
};

impl<'a> VoxCpm15Engine<'a> {
    /// Generate acoustic latent patches (`[num_patches * patch_size, feat_dim]`), invoking
    /// `on_patch(patch_idx, &[patch_size * feat_dim])` after every AR+LocDiT step for true
    /// patch-by-patch streaming!
    pub fn generate_latents_streaming<F>(
        &self,
        pool: &ClusterThreadPool,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        on_patch: F,
    ) -> Result<(Vec<f32>, bool, usize, f64, f64), TtsError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), TtsError>,
    {
        self.generate_latents_with_thermal(
            pool, cfg, cancel, None, &mut ThermalBackoff::default(), on_patch,
        )
    }

    pub(crate) fn generate_latents_with_thermal<F>(
        &self,
        pool: &ClusterThreadPool,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        thermal_status: Option<&AtomicU8>,
        heat: &mut ThermalBackoff,
        on_patch: F,
    ) -> Result<(Vec<f32>, bool, usize, f64, f64), TtsError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), TtsError>,
    {
        let (latents, stopped, tok_n, brk) = self.generate_latents_streaming_detailed_with_thermal(
            pool,
            cfg,
            cancel,
            thermal_status,
            heat,
            on_patch,
        )?;
        Ok((latents, stopped, tok_n, brk.prefill_ms, brk.ar_dit_ms))
    }

    /// Same as `generate_latents_streaming`, returning exact per-stage timing breakdown
    /// (`prefill_ms`, `lm_ms`, `locdit_ms`, `locenc_ms`, `ar_dit_ms`).
    pub fn generate_latents_streaming_detailed<F>(
        &self,
        pool: &ClusterThreadPool,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        on_patch: F,
    ) -> Result<(Vec<f32>, bool, usize, VoxCpmStageBreakdown), TtsError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), TtsError>,
    {
        self.generate_latents_streaming_detailed_with_thermal(
            pool, cfg, cancel, None, &mut ThermalBackoff::default(), on_patch,
        )
    }

    fn generate_latents_streaming_detailed_with_thermal<F>(
        &self,
        pool: &ClusterThreadPool,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
        thermal_status: Option<&AtomicU8>,
        heat: &mut ThermalBackoff,
        mut on_patch: F,
    ) -> Result<(Vec<f32>, bool, usize, VoxCpmStageBreakdown), TtsError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), TtsError>,
    {
        let h = self.dims.hidden_size;
        let p = self.dims.patch_size;
        let d = self.dims.feat_dim;
        let pd = p * d;
        let enc_h = self.dims.enc_hidden_size;
        let dit_h = self.dims.dit_hidden_size;

        let active_prompt = self.resolve_active_prompt(cfg);

        // Arena sized for up to PREFILL_CHUNK=32 (H=2048) or LocDiT m=22 KleidiAI LHS packing.
        // In Full-NPU mode only lightweight CPU projections (`fusion_concat_proj`, `stop_head`)
        // run on CPU, so 4 MiB cuts per-sentence page-fault overhead in half with ample headroom.
        let full_npu = self.base_lm.is_none()
            && self.residual_lm.is_none()
            && self.feat_decoder.is_none()
            && self.feat_encoder.is_none();
        let arena_bytes = if full_npu {
            4 * 1024 * 1024
        } else {
            8 * 1024 * 1024
        };
        let arena = StaticArena::new(arena_bytes);
        let mut scratch = crate::backbone::MiniCpmScratch::default();
        let mut dit_bufs = if self.feat_decoder.is_some() {
            Some(LocDiTBuffers::new(dit_h, p, d, self.dims.is_v2))
        } else {
            None
        };
        let mut rope_cos_buf = vec![0.0f32; self.dims.head_dim];
        let mut rope_sin_buf = vec![0.0f32; self.dims.head_dim];
        let mut enc_seq = vec![0.0f32; (1 + p) * enc_h];
        let mut fsq_latent = vec![0.0f32; self.dims.fsq_latent_dim];

        // Prefill: [prompt_text + target_text + <|audio_start|>, feat_encoder(prompt_patches)]
        use observation::{enter, record, Phase};
        let phase = enter(Phase::RunPrefill);
        let t_prefill = Instant::now();
        let mut lm_session = self
            .external_lm
            .as_deref()
            .map(|lm| lm.acquire_session(cancel))
            .transpose()?;

        // Carry pressure observed mid-decode into the next sentence. CPU
        // compute continues to use the independent per-frame thread cap.
        let accel_status = thermal_status.filter(|_| self.execution_profile().uses_accel());
        let pre = self.prefill_sentence(
            &mut PrefillCtx {
                pool,
                hint: heat.limit(cfg.prefill_perf_hint.unwrap_or(cfg.perf_hint), accel_status),
                arena: &arena,
                ext_lm: lm_session.as_deref_mut(),
                enc_seq: &mut enc_seq,
                fsq_latent: &mut fsq_latent,
                scratch: &mut scratch,
            },
            &cfg.text,
            active_prompt,
            cfg,
            cancel,
        );
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        record(|s| s.prefill += prefill_ms);
        let Some(pre) = pre? else {
            return Ok((Vec::new(), true, 0, VoxCpmStageBreakdown::default()));
        };
        drop(phase);
        let _lm = enter(Phase::RunLm);
        let PrefilledSentence {
            target_text_len,
            prefill_len,
            effective_max_len,
            mut base_kv,
            mut res_kv,
            mut lm_hidden,
            mut res_hidden,
            mut prefix_cond,
        } = pre;

        // Decode loop: `prefix_cond` starts from the last prompt audio patch (or zeros if unprompted)
        let locdit_label = if self.external_loc_dit.is_some() {
            "plugin"
        } else {
            "cpu"
        };
        let mut locdit = StageTimer::new(Stage::LocDit, locdit_label);
        let t_ar = Instant::now();
        let mut rng = RngState::new(cfg.seed);
        let mut init_noise = vec![0.0f32; pd];
        let mut pred_patch = vec![0.0f32; pd];
        let mut dit_h1 = vec![0.0f32; dit_h];
        let mut dit_h2 = vec![0.0f32; dit_h];
        let mut dit_mu = vec![0.0f32; if self.dims.is_v2 { 2 * dit_h } else { dit_h }];
        let mut curr_embed = vec![0.0f32; h];
        let mut stop_tmp = vec![0.0f32; h];
        let mut next_lm_raw = vec![0.0f32; h];
        let mut res_cat = vec![0.0f32; 2 * h];
        let mut res_in = vec![0.0f32; h];
        let mut next_res = vec![0.0f32; h];

        let mut all_latents = Vec::with_capacity(effective_max_len.min(128) * pd);
        let mut stopped_by_head = false;
        let mut lm_ms = 0.0f64;
        let mut locdit_ms = 0.0f64;
        let mut locenc_ms = 0.0f64;

        let mut limited = None;
        for step in 0..effective_max_len {
            let pool = thermal::frame_pool(pool, &mut limited, thermal_status);
            let cpu = self.cpu_backend(pool, &arena);
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let pos = prefill_len + step;
            if pos >= self.rope.max_seq {
                break;
            }

            // 1. VoxCPM2: cat(lm_to_dit_proj(lm_hidden), res_to_dit_proj(res_hidden)) [2 * dit_h]
            //    VoxCPM1.5: lm_to_dit_proj(lm_hidden) + res_to_dit_proj(res_hidden) [dit_h]
            let t_proj = Instant::now();
            self.lm_to_dit_proj.forward(&cpu, 1, &lm_hidden, &mut dit_h1);
            self.res_to_dit_proj.forward(&cpu, 1, &res_hidden, &mut dit_h2);
            if self.dims.is_v2 {
                dit_mu[..dit_h].copy_from_slice(&dit_h1);
                dit_mu[dit_h..2 * dit_h].copy_from_slice(&dit_h2);
            } else {
                for i in 0..dit_h {
                    dit_mu[i] = dit_h1[i] + dit_h2[i];
                }
            }
            let elapsed = t_proj.elapsed().as_secs_f64() * 1000.0;
            lm_ms += elapsed;
            record(|s| s.lm += elapsed);

            // 2. Deterministic host noise + LocDiT CFG-Zero* Euler CFM -> pred_patch [P, D]
            let phase = enter(Phase::RunDit);
            let t_dit = Instant::now();
            for v in init_noise.iter_mut() {
                *v = rng.next_normal() * cfg.temperature;
            }
            let active_perf_hint = heat.decode_hint(cfg.perf_hint, step, accel_status);
            let patch_steps = effective_patch_diffusion_steps(
                step,
                cfg.inference_timesteps,
                self.dims.dit_mean_mode,
            );
            let solved = locdit.measure(|| {
                let solve_in = PatchSolveInput {
                    batch_size: 1,
                    patch_size: p,
                    feat_dim: d,
                    mu: &dit_mu,
                    prefix_cond: &prefix_cond,
                    init_noise: &init_noise,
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
                    &mut pred_patch,
                    cancel,
                )
            });
            let elapsed = t_dit.elapsed().as_secs_f64() * 1000.0;
            locdit_ms += elapsed;
            record(|s| s.dit += elapsed);
            solved?;

            drop(phase);
            record(|s| s.patch(&pred_patch));
            // 3. Emit patch immediately to streaming callback
            all_latents.extend_from_slice(&pred_patch);
            prefix_cond.copy_from_slice(&pred_patch);
            on_patch(step, &pred_patch)?;

            // 4. Stop check uses CURRENT `lm_hidden` BEFORE advancing LMs!
            let t_stop = Instant::now();
            let stop_flag = self.stop_predictor.should_stop(&cpu, &lm_hidden, &mut stop_tmp);
            let elapsed = t_stop.elapsed().as_secs_f64() * 1000.0;
            lm_ms += elapsed;
            record(|s| s.lm += elapsed);
            if step > cfg.min_len && stop_flag {
                stopped_by_head = true;
                break;
            }

            // 5. Encode predicted patch via LocEnc -> enc_to_lm_proj (HTP or CPU)
            let t_enc = Instant::now();
            let mut enc_ctx = EncodePatchesCtx {
                pool,
                arena: &arena,
                perf_hint: active_perf_hint,
                enc_seq: &mut enc_seq,
                enc_cls: &mut [],
                scratch: &mut scratch,
            };
            self.encode_single_patch(&mut enc_ctx, &pred_patch, &mut curr_embed, cancel)?;
            locenc_ms += t_enc.elapsed().as_secs_f64() * 1000.0;

            // 6. Advance base_lm -> FSQ -> residual_lm
            let t_lm = Instant::now();
            if let Some(ext_lm) = lm_session.as_deref_mut() {
                self.rope
                    .fill_cos_sin_full(pos, &mut rope_cos_buf, &mut rope_sin_buf);
                ext_lm
                    .step_base(
                        &curr_embed,
                        pos,
                        &rope_cos_buf,
                        &rope_sin_buf,
                        active_perf_hint,
                        &mut next_lm_raw,
                        cancel,
                    )
                    .inspect_err(|_| record(|s| s.lm += t_lm.elapsed().as_secs_f64() * 1000.))?;
            } else {
                let base_lm = self.base_lm.as_ref().ok_or_else(|| {
                    TtsError::Internal("VoxCPM CPU base_lm missing".into())
                })?;
                base_lm
                    .forward_step_causal(
                        &cpu,
                        &self.rope,
                        &curr_embed,
                        &mut next_lm_raw,
                        &mut CausalStepCtx {
                            pos,
                            kv_cache: &mut base_kv,
                            scratch: &mut scratch,
                        },
                        cancel,
                    )
                    .inspect_err(|_| record(|s| s.lm += t_lm.elapsed().as_secs_f64() * 1000.))?;
            }
            self.fsq_layer
                .forward_one(&cpu, &next_lm_raw, &mut fsq_latent, &mut lm_hidden);

            if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
                res_cat[..h].copy_from_slice(&lm_hidden);
                res_cat[h..2 * h].copy_from_slice(&curr_embed);
                fusion_proj.forward(&cpu, 1, &res_cat, &mut res_in);
            } else {
                for i in 0..h {
                    res_in[i] = lm_hidden[i] + curr_embed[i];
                }
            }
            if let Some(ext_lm) = lm_session.as_deref_mut() {
                ext_lm.step_res(&res_in, pos, active_perf_hint, &mut next_res, cancel)
                    .inspect_err(|_| record(|s| s.lm += t_lm.elapsed().as_secs_f64() * 1000.))?;
            } else {
                let residual_lm = self.residual_lm.as_ref().ok_or_else(|| {
                    TtsError::Internal("VoxCPM CPU residual_lm missing".into())
                })?;
                residual_lm
                    .forward_step_causal(
                        &cpu,
                        &self.rope,
                        &res_in,
                        &mut next_res,
                        &mut CausalStepCtx {
                            pos,
                            kv_cache: &mut res_kv,
                            scratch: &mut scratch,
                        },
                        cancel,
                    )
                    .inspect_err(|_| record(|s| s.lm += t_lm.elapsed().as_secs_f64() * 1000.))?;
            }
            res_hidden.copy_from_slice(&next_res);
            let elapsed = t_lm.elapsed().as_secs_f64() * 1000.0;
            lm_ms += elapsed;
            record(|s| s.lm += elapsed);
        }

        record(|s| {
            s.eos |= stopped_by_head;
            s.limit |= !stopped_by_head;
        });
        let ar_dit_ms = t_ar.elapsed().as_secs_f64() * 1000.0;
        diagnostics::log(|| {
            format!(
                "stage=vox_ar prefill_ms={prefill_ms:.2} lm_ms={lm_ms:.2} locdit_ms={locdit_ms:.2} locenc_ms={locenc_ms:.2} ar_inclusive_ms={ar_dit_ms:.2}"
            )
        });
        Ok((
            all_latents,
            stopped_by_head,
            target_text_len,
            VoxCpmStageBreakdown {
                prefill_ms,
                ar_dit_ms,
                lm_ms,
                locdit_ms,
                locenc_ms,
            },
        ))
    }
}
