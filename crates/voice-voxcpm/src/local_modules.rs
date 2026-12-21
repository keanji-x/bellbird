//! VoxCPM local acoustic submodules: FSQ, Stop Predictor, LocEnc, and LocDiT Euler CFM.

use std::f32::consts::PI;

use voice_contract::{CancelToken, TtsError};
use voice_hal::{ClusterRole, ClusterThreadPool, KleidiCpuBackend, RepackCache, StaticArena};
use voice_nn::{
    BiasedLinear, CpuBackend, LinearWeight, LongRopeTable, Q4ComputeBackend, SplitMix64,
    SPLITMIX64_GAMMA,
};

use voice_runtime::observation::{self, Op, Probe};
use voice_runtime::package::QttsContainer;

use super::backbone::{BidirShape, MiniCpmBackbone, MiniCpmScratch, MiniCpmSpec};
use super::VoxCpm15Dims;

// ============================================================================
// 5. Submodules: FSQ, Stop Predictor, LocEnc, LocDiT + CFG-Zero* Euler CFM
// ============================================================================

/// Finite Scalar Quantization (`ScalarQuantizationLayer`):
/// `out_proj(round_ties_even(tanh(in_proj(x)) * scale) / scale)`.
pub fn fsq_quantize_inplace(vec: &mut [f32], scale: f32) {
    let inv_scale = 1.0f32 / scale;
    for v in vec.iter_mut() {
        let t = v.tanh();
        *v = (t * scale).round_ties_even() * inv_scale;
    }
}

pub(super) struct FsqLayer<'a> {
    pub(super) in_proj: BiasedLinear<'a>,
    pub(super) out_proj: BiasedLinear<'a>,
    pub(super) scale: f32,
}

impl<'a> FsqLayer<'a> {
    pub(super) fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        scale: f32,
    ) -> Result<Self, TtsError> {
        Ok(Self {
            in_proj: container.load_biased_linear(repack, "fsq_layer.in_proj")?,
            out_proj: container.load_biased_linear(repack, "fsq_layer.out_proj")?,
            scale,
        })
    }

    pub(super) fn forward_one(
        &self,
        backend: &impl Q4ComputeBackend,
        input: &[f32],
        latent_buf: &mut [f32],
        out: &mut [f32],
    ) {
        self.forward_batch(backend, 1, input, latent_buf, out);
    }

    pub(super) fn forward_batch(
        &self,
        backend: &impl Q4ComputeBackend,
        m: usize,
        input: &[f32],
        latent_buf: &mut [f32],
        out: &mut [f32],
    ) {
        let ld = self.in_proj.weight.n();
        let h = self.out_proj.weight.n();
        self.in_proj
            .forward(backend, m, input, &mut latent_buf[..m * ld]);
        fsq_quantize_inplace(&mut latent_buf[..m * ld], self.scale);
        self.out_proj
            .forward(backend, m, &latent_buf[..m * ld], &mut out[..m * h]);
    }
}

pub(super) struct StopPredictor<'a> {
    pub(super) stop_proj: BiasedLinear<'a>,
    pub(super) stop_head: LinearWeight<'a>, // [2, H], no bias
}

impl<'a> StopPredictor<'a> {
    pub(super) fn load(container: &'a QttsContainer, repack: &'a RepackCache) -> Result<Self, TtsError> {
        Ok(Self {
            stop_proj: container.load_biased_linear(repack, "stop_proj")?,
            stop_head: container.load_linear_weight(repack, "stop_head.weight")?,
        })
    }

    pub(super) fn should_stop(
        &self,
        backend: &impl Q4ComputeBackend,
        lm_hidden: &[f32],
        tmp: &mut [f32],
    ) -> bool {
        let mut flags = [false; 1];
        self.should_stop_batch(backend, 1, lm_hidden, tmp, &mut flags);
        flags[0]
    }

    pub(super) fn should_stop_batch(
        &self,
        backend: &impl Q4ComputeBackend,
        m: usize,
        lm_hidden: &[f32],
        tmp: &mut [f32],
        out_flags: &mut [bool],
    ) {
        let h = self.stop_proj.weight.n();
        let tmp_slice = &mut tmp[..m * h];
        self.stop_proj.forward(backend, m, lm_hidden, tmp_slice);
        for v in tmp_slice.iter_mut() {
            let x = *v;
            *v = x / (1.0f32 + (-x).exp());
        }
        let mut logits = [0.0f32; 8]; // supports m <= 4
        debug_assert!(m <= 4 && out_flags.len() >= m);
        self.stop_head
            .matmul(backend, m, tmp_slice, &mut logits[..m * 2]);
        for a in 0..m {
            out_flags[a] = logits[a * 2 + 1] > logits[a * 2];
        }
    }
}

pub(super) struct VoxCpmLocEnc<'a> {
    pub(super) special_token: Vec<f32>, // [H]
    pub(super) in_proj: BiasedLinear<'a>,
    pub(super) encoder: MiniCpmBackbone<'a>,
    pub(super) enc_to_lm_proj: BiasedLinear<'a>,
    pub(super) patch_size: usize,
    pub(super) feat_dim: usize,
}

impl<'a> VoxCpmLocEnc<'a> {
    pub(super) fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        dims: &VoxCpm15Dims,
    ) -> Result<Self, TtsError> {
        let special_token = container.tensor_f32_vec("feat_encoder.special_token")?;
        if special_token.len() != dims.enc_hidden_size {
            return Err(TtsError::InvalidModel(format!(
                "feat_encoder.special_token len {} != {}",
                special_token.len(),
                dims.enc_hidden_size
            )));
        }
        Ok(Self {
            special_token,
            in_proj: container.load_biased_linear(repack, "feat_encoder.in_proj")?,
            encoder: MiniCpmBackbone::load(
                container,
                repack,
                &MiniCpmSpec {
                    prefix: "feat_encoder.encoder",
                    num_layers: dims.encoder_layers,
                    hidden_size: dims.enc_hidden_size,
                    intermediate_size: dims.enc_intermediate_size,
                    num_heads: dims.enc_num_heads,
                    num_kv_heads: dims.num_kv_heads,
                    head_dim: dims.enc_head_dim,
                    use_rope: true,
                },
                dims,
            )?,
            enc_to_lm_proj: container.load_biased_linear(repack, "enc_to_lm_proj")?,
            patch_size: dims.patch_size,
            feat_dim: dims.feat_dim,
        })
    }

    /// Encode one patch `[P, D]` -> `curr_embed [H]`. Strict `B = 1` delegation to
    /// [`encode_patches_batch`].
    #[cfg(test)]
    pub(super) fn encode_patch(
        &self,
        backend: &impl Q4ComputeBackend,
        rope: &LongRopeTable,
        patch: &[f32],
        bufs: &mut LocEncBuffers<'_>,
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        self.encode_patches_batch(backend, rope, patch, bufs, out, cancel)
    }

    /// Encode `batch_size` patches `[B, P, D]` -> `curr_embeds [B, H_lm]` in one batched
    /// bidirectional pass (`m = B * (1 + P)`, e.g. `m = 20` for `B = 4`!).
    /// For `batch_size == 1`, `cls_buf` may be empty (CLS is read directly from `seq_buf[..H]`).
    pub(super) fn encode_patches_batch(
        &self,
        backend: &impl Q4ComputeBackend,
        rope: &LongRopeTable,
        patches: &[f32],
        bufs: &mut LocEncBuffers<'_>,
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let h = self.encoder.hidden_size;
        let lm_h = self.enc_to_lm_proj.weight.n();
        let p = self.patch_size;
        let pd = p * self.feat_dim;
        let seq_len = 1 + p;
        let batch_size = if pd > 0 && patches.len().is_multiple_of(pd) {
            patches.len() / pd
        } else {
            0
        };
        if batch_size == 0
            || bufs.seq_buf.len() < batch_size * seq_len * h
            || (batch_size > 1 && bufs.cls_buf.len() < batch_size * h)
            || out.len() != batch_size * lm_h
        {
            return Err(TtsError::InvalidArgument(
                "VoxCpmLocEnc::encode_patches_batch shape mismatch".into(),
            ));
        }
        let seq_active = &mut bufs.seq_buf[..batch_size * seq_len * h];
        for b in 0..batch_size {
            let base = b * seq_len * h;
            seq_active[base..base + h].copy_from_slice(&self.special_token);
            self.in_proj.forward(
                backend,
                p,
                &patches[b * pd..(b + 1) * pd],
                &mut seq_active[base + h..base + seq_len * h],
            );
        }
        self.encoder.forward_bidirectional(
            backend,
            rope,
            seq_active,
            BidirShape {
                batch: batch_size,
                seq_len,
            },
            bufs.scratch,
            cancel,
        )?;
        if batch_size == 1 {
            self.enc_to_lm_proj
                .forward(backend, 1, &seq_active[..h], out);
        } else {
            let cls_active = &mut bufs.cls_buf[..batch_size * h];
            for b in 0..batch_size {
                let base = b * seq_len * h;
                cls_active[b * h..(b + 1) * h].copy_from_slice(&seq_active[base..base + h]);
            }
            self.enc_to_lm_proj
                .forward(backend, batch_size, cls_active, out);
        }
        Ok(())
    }
}

/// Borrowed scratch workspace for [`VoxCpmLocEnc::encode_patches_batch`].
pub(super) struct LocEncBuffers<'a> {
    pub(super) seq_buf: &'a mut [f32],
    pub(super) cls_buf: &'a mut [f32],
    pub(super) scratch: &'a mut MiniCpmScratch,
}

/// Official `SinusoidalPosEmb(dim=1024, scale=1000.0)` matching `local_dit.py`.
pub fn sinusoidal_pos_emb(t: f32, dim: usize, scale: f32, out: &mut [f32]) {
    let half = dim / 2;
    debug_assert_eq!(out.len(), dim);
    debug_assert!(dim.is_multiple_of(2) && half >= 2);
    let step = (10_000.0f64).ln() / ((half - 1) as f64);
    let st = (scale as f64) * (t as f64);
    for i in 0..half {
        let arg = st * (-(i as f64) * step).exp();
        out[i] = arg.sin() as f32;
        out[half + i] = arg.cos() as f32;
    }
}

/// Official sway time schedule (`sway_sampling_coef = 1.0`):
/// `u[k] = 1 - k / n`, `t[k] = u[k] + coef * (cos(pi/2 * u[k]) - 1 + u[k])`.
pub fn cfm_sway_t_span(n_timesteps: usize, sway_coef: f32) -> Vec<f32> {
    let n = n_timesteps.max(1);
    (0..=n)
        .map(|k| {
            let u = 1.0f32 - (k as f32) / (n as f32);
            u + sway_coef * ((PI * 0.5 * u).cos() - 1.0 + u)
        })
        .collect()
}

/// Maximum supported Euler/CFM diffusion steps (bounds schedule allocation & runtime).
pub const MAX_DIFFUSION_STEPS: usize = 100;

/// Official CFG-Zero* optimized scale `st_star = dot(pos, neg) / (dot(neg, neg) + 1e-8)`.
#[inline]
pub fn cfg_zero_star_scale(pos: &[f32], neg: &[f32]) -> f32 {
    debug_assert_eq!(pos.len(), neg.len());
    let mut dot = 0.0f64;
    let mut norm2 = 0.0f64;
    for (&p, &n) in pos.iter().zip(neg.iter()) {
        dot += (p as f64) * (n as f64);
        norm2 += (n as f64) * (n as f64);
    }
    (dot / (norm2 + 1e-8)) as f32
}

/// Shared pure-Rust Sway + CFG-Zero* + Euler diffusion solver used by BOTH CPU `VoxCpmLocDiT`
/// and external NPU `PluginLocDiTSolver` backends (single source of truth for diffusion math).
///
/// `eval_velocity(t, dt, x_curr, vel_out)` evaluates one single-step velocity prediction for
/// `batch_size` active lanes, writing per-lane `[pos(patch_elems), neg(patch_elems)]` into
/// `vel_out` (length `batch_size * 2 * patch_elems`).
/// Public contract stays flat for `voice-cli` compatibility.
#[allow(clippy::too_many_arguments)]
pub fn solve_cfm_euler_cfg<F>(
    batch_size: usize,
    patch_elems: usize,
    init_noise: &[f32],
    n_timesteps: usize,
    cfg_value: f32,
    use_cfg_zero_star: bool,
    vel_buf: &mut [f32],
    out_patches: &mut [f32],
    cancel: &CancelToken,
    eval_velocity: F,
) -> Result<(), TtsError>
where
    F: FnMut(f32, f32, &[f32], &mut [f32]) -> Result<(), TtsError>,
{
    solve_cfm_euler_cfg_guarded(
        &CfmSolveSpec {
            batch_size,
            patch_elems,
            init_noise,
            n_timesteps,
            cfg_value,
            use_cfg_zero_star,
        },
        vel_buf,
        out_patches,
        cancel,
        |f| f(),
        eval_velocity,
    )
}

/// Borrowed problem specification for [`solve_cfm_euler_cfg_guarded`].
pub(crate) struct CfmSolveSpec<'a> {
    pub(crate) batch_size: usize,
    pub(crate) patch_elems: usize,
    pub(crate) init_noise: &'a [f32],
    pub(crate) n_timesteps: usize,
    pub(crate) cfg_value: f32,
    pub(crate) use_cfg_zero_star: bool,
}

/// Guarded variant of [`solve_cfm_euler_cfg`] where `step_guard` wraps velocity prediction,
/// velocity finiteness verification, CFG-Zero*/Euler state update, and post-Euler state finiteness
/// verification inside a single atomic critical section (preventing concurrent streams from
/// entering a faulting accelerator before health poisoning completes).
pub(crate) fn solve_cfm_euler_cfg_guarded<G, F>(
    spec: &CfmSolveSpec<'_>,
    vel_buf: &mut [f32],
    out_patches: &mut [f32],
    cancel: &CancelToken,
    mut step_guard: G,
    mut eval_velocity: F,
) -> Result<(), TtsError>
where
    G: FnMut(&mut dyn FnMut() -> Result<(), TtsError>) -> Result<(), TtsError>,
    F: FnMut(f32, f32, &[f32], &mut [f32]) -> Result<(), TtsError>,
{
    let CfmSolveSpec {
        batch_size,
        patch_elems,
        init_noise,
        n_timesteps,
        cfg_value,
        use_cfg_zero_star,
    } = *spec;
    if batch_size == 0 || patch_elems == 0 {
        return Err(TtsError::InvalidArgument(
            "CFM solver batch_size and patch_elems must be >= 1".into(),
        ));
    }
    if n_timesteps == 0 || n_timesteps > MAX_DIFFUSION_STEPS {
        return Err(TtsError::InvalidArgument(format!(
            "CFM solver steps={n_timesteps} out of allowed range 1..={MAX_DIFFUSION_STEPS}"
        )));
    }
    if !cfg_value.is_finite() {
        return Err(TtsError::InvalidArgument(
            "CFM solver cfg_value must be finite".into(),
        ));
    }
    let active_patch = batch_size
        .checked_mul(patch_elems)
        .ok_or_else(|| TtsError::InvalidArgument("CFM solver patch size overflow".into()))?;
    let active_vel = active_patch
        .checked_mul(2)
        .ok_or_else(|| TtsError::InvalidArgument("CFM solver velocity size overflow".into()))?;
    if init_noise.len() != active_patch
        || out_patches.len() != active_patch
        || vel_buf.len() < active_vel
    {
        return Err(TtsError::InvalidArgument(
            "CFM solver buffer length mismatch".into(),
        ));
    }
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }

    // 1. Initialize noisy patches deterministically from host `init_noise`.
    out_patches.copy_from_slice(init_noise);

    // 2. Official Sway schedule (`sway_sampling_coef = 1.0`).
    let t_span = cfm_sway_t_span(n_timesteps, 1.0);
    let zero_init_steps = if use_cfg_zero_star {
        (((t_span.len() as f32) * 0.04) as usize).max(1)
    } else {
        0
    };

    let vel_active = &mut vel_buf[..active_vel];
    let mut t = t_span[0];
    let mut dt = t_span[0] - t_span[1];

    for step in 1..t_span.len() {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        if !(use_cfg_zero_star && step <= zero_init_steps) {
            step_guard(&mut || {
                let probe = Probe::start(Op::Dit);
                eval_velocity(t, dt, out_patches, vel_active).inspect_err(|err| probe.record_error(err))?;
                // Verify output integrity BEFORE checking post-call cancellation so a faulty
                // plugin returning NaN/unwritten sentinel during concurrent cancel still poisons!
                if !probe.finish(vel_active) {
                    return Err(TtsError::Internal(
                        "CFM velocity predictor produced non-finite output".into(),
                    ));
                }
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }

                // Per-lane independent CFG-Zero* scaling & Euler step.
                for b in 0..batch_size {
                    let v_base = b * 2 * patch_elems;
                    let pos = &vel_active[v_base..v_base + patch_elems];
                    let neg = &vel_active[v_base + patch_elems..v_base + 2 * patch_elems];
                    let x_lane = &mut out_patches[b * patch_elems..(b + 1) * patch_elems];

                    let st_star = if use_cfg_zero_star {
                        cfg_zero_star_scale(pos, neg)
                    } else {
                        1.0f32
                    };
                    if !st_star.is_finite() {
                        observation::record(|s| s.latent_bad += 1);
                        return Err(TtsError::Internal(
                            "CFM CFG-Zero* produced non-finite scale".into(),
                        ));
                    }

                    for j in 0..patch_elems {
                        let neg_s = neg[j] * st_star;
                        let dphi = neg_s + cfg_value * (pos[j] - neg_s);
                        x_lane[j] -= dt * dphi;
                    }
                }
                if !out_patches.iter().all(|v| v.is_finite()) {
                    let bad = out_patches.iter().filter(|v| !v.is_finite()).count();
                    observation::record(|s| s.latent_bad += bad as u64);
                    return Err(TtsError::Internal(
                        "CFM Euler update produced non-finite patch state".into(),
                    ));
                }
                Ok(())
            })?;
        }

        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        t -= dt;
        if step < t_span.len() - 1 {
            dt = t - t_span[step + 1];
        }
    }

    Ok(())
}

struct TimestepMlp<'a> {
    pub(super) linear_1: BiasedLinear<'a>,
    pub(super) linear_2: BiasedLinear<'a>,
}

impl<'a> TimestepMlp<'a> {
    pub(super) fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        prefix: &str,
    ) -> Result<Self, TtsError> {
        Ok(Self {
            linear_1: container.load_biased_linear(repack, &format!("{prefix}.linear_1"))?,
            linear_2: container.load_biased_linear(repack, &format!("{prefix}.linear_2"))?,
        })
    }

    pub(super) fn forward_one(
        &self,
        backend: &impl Q4ComputeBackend,
        input: &[f32],
        tmp: &mut [f32],
        out: &mut [f32],
    ) {
        self.linear_1.forward(backend, 1, input, tmp);
        for v in tmp.iter_mut() {
            let x = *v;
            *v = x / (1.0f32 + (-x).exp());
        }
        self.linear_2.forward(backend, 1, tmp, out);
    }
}

pub(super) struct VoxCpmLocDiT<'a> {
    pub(super) in_proj: BiasedLinear<'a>,
    cond_proj: BiasedLinear<'a>,
    pub(super) out_proj: BiasedLinear<'a>,
    time_mlp: TimestepMlp<'a>,
    delta_time_mlp: TimestepMlp<'a>,
    pub(super) decoder: MiniCpmBackbone<'a>,
    pub(super) dt0_emb: Vec<f32>, // Precomputed `delta_time_mlp(sin_emb(0.0))` (non-zero!)
    pub(super) patch_size: usize,
    pub(super) feat_dim: usize,
    pub(super) dit_mean_mode: bool,
    pub(super) is_v2: bool,
}

impl<'a> VoxCpmLocDiT<'a> {
    pub(super) fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        dims: &VoxCpm15Dims,
        backend: &KleidiCpuBackend,
    ) -> Result<Self, TtsError> {
        let p = "feat_decoder.estimator";
        let in_proj = container.load_biased_linear(repack, &format!("{p}.in_proj"))?;
        let cond_proj = container.load_biased_linear(repack, &format!("{p}.cond_proj"))?;
        let out_proj = container.load_biased_linear(repack, &format!("{p}.out_proj"))?;
        let time_mlp = TimestepMlp::load(container, repack, &format!("{p}.time_mlp"))?;
        let delta_time_mlp = TimestepMlp::load(container, repack, &format!("{p}.delta_time_mlp"))?;
        let decoder = MiniCpmBackbone::load(
            container,
            repack,
            &MiniCpmSpec {
                prefix: &format!("{p}.decoder"),
                num_layers: dims.dit_layers,
                hidden_size: dims.dit_hidden_size,
                intermediate_size: dims.dit_intermediate_size,
                num_heads: dims.dit_num_heads,
                num_kv_heads: dims.num_kv_heads,
                head_dim: dims.dit_head_dim,
                use_rope: true,
            },
            dims,
        )?;

        // Precompute `delta_time_mlp(sinusoidal_pos_emb(0.0))` on a 1-thread dummy call
        let h = dims.dit_hidden_size;
        if !in_proj.weight.matches(h, dims.feat_dim)
            || !cond_proj.weight.matches(h, dims.feat_dim)
            || !out_proj.weight.matches(dims.feat_dim, h)
            || [&time_mlp, &delta_time_mlp]
                .iter()
                .any(|mlp| !mlp.linear_1.weight.matches(h, h) || !mlp.linear_2.weight.matches(h, h))
        {
            return Err(TtsError::InvalidModel(
                "invalid LocDiT projection or timestep MLP".into(),
            ));
        }
        let mut sin0 = vec![0.0f32; h];
        sinusoidal_pos_emb(0.0, h, 1000.0, &mut sin0);
        let mut tmp = vec![0.0f32; h];
        let mut dt0_emb = vec![0.0f32; h];
        let single_pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
        let arena = StaticArena::new(1024 * 1024);
        let cpu = CpuBackend::new(backend, &single_pool, &arena);
        delta_time_mlp.forward_one(&cpu, &sin0, &mut tmp, &mut dt0_emb);

        Ok(Self {
            in_proj,
            cond_proj,
            out_proj,
            time_mlp,
            delta_time_mlp,
            decoder,
            dt0_emb,
            patch_size: dims.patch_size,
            feat_dim: dims.feat_dim,
            dit_mean_mode: dims.dit_mean_mode,
            is_v2: dims.is_v2,
        })
    }

    /// Solve one patch `[P, D]` using Euler CFG-Zero* with batched `CFG=2`
    /// (`m = 18` for VoxCPM 1.5, `m = 22` for VoxCPM2), starting from deterministic host `init_noise`.
    pub(super) fn sample_patch_with_noise(
        &self,
        backend: &impl Q4ComputeBackend,
        rope: &LongRopeTable,
        input: &LocDiTSampleInput<'_>,
        bufs: &mut (&mut LocDiTBuffers, &mut MiniCpmScratch),
        out_patch: &mut [f32], // [P, D]
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let LocDiTSampleInput {
            mu,
            prefix_cond,
            init_noise,
            n_timesteps,
            cfg_value,
            use_cfg_zero_star,
        } = *input;
        let (dit_bufs, scratch) = bufs;
        let h = self.decoder.hidden_size;
        let p = self.patch_size;
        let d = self.feat_dim;
        let pd = p * d;
        let prefix_tokens = if self.is_v2 { 3 } else { 1 }; // v2: [mu_lm, mu_res, t]; v1.5: [mu + t]
        let seq_len = prefix_tokens + p + p; // 11 (v2) or 9 (v1.5)
        let expected_mu = if self.is_v2 { 2 * h } else { h };
        if mu.len() != expected_mu || prefix_cond.len() != pd || init_noise.len() != pd || out_patch.len() != pd {
            return Err(TtsError::InvalidArgument(
                "VoxCPM LocDiT input/output shape mismatch".into(),
            ));
        }

        // 1. Precompute `cond_emb = cond_proj(prefix_cond)` ONCE for all Euler steps!
        self.cond_proj
            .forward(backend, p, prefix_cond, &mut dit_bufs.cond_emb);

        // 2. Delegate Sway / CFG-Zero* / Euler loop to the single-source-of-truth Rust solver.
        let LocDiTBuffers {
            sin_buf,
            time_tmp,
            t_emb,
            dt_emb,
            cond_emb,
            x_emb,
            seq,
            tail_hidden,
            vel,
        } = dit_bufs;

        solve_cfm_euler_cfg(
            1,
            pd,
            init_noise,
            n_timesteps,
            cfg_value,
            use_cfg_zero_star,
            vel,
            out_patch,
            cancel,
            |t, dt, x_curr, vel_out| {
                // Time embedding `t_e = time_mlp(sin(t)) + delta_time_mlp(sin(dt_in))`
                sinusoidal_pos_emb(t, h, 1000.0, sin_buf);
                self.time_mlp.forward_one(backend, sin_buf, time_tmp, t_emb);
                if self.dit_mean_mode {
                    sinusoidal_pos_emb(dt, h, 1000.0, sin_buf);
                    self.delta_time_mlp
                        .forward_one(backend, sin_buf, time_tmp, dt_emb);
                    for i in 0..h {
                        t_emb[i] += dt_emb[i];
                    }
                } else {
                    for i in 0..h {
                        t_emb[i] += self.dt0_emb[i];
                    }
                }

                // Project noisy patch ONCE (shared across cond & uncond branches!)
                self.in_proj.forward(backend, p, x_curr, x_emb);

                let b0 = 0;
                let b1 = seq_len * h;
                if self.is_v2 {
                    // VoxCPM2 local_dit_v2.py:
                    // Branch 0 (cond):   [mu_0(H), mu_1(H), t_e(H), cond_emb(P*H), x_emb(P*H)]
                    // Branch 1 (uncond): [0(2*H),           t_e(H), cond_emb(P*H), x_emb(P*H)]
                    seq[b0..b0 + 2 * h].copy_from_slice(&mu[..2 * h]);
                    seq[b0 + 2 * h..b0 + 3 * h].copy_from_slice(t_emb);
                    seq[b1..b1 + 2 * h].fill(0.0);
                    seq[b1 + 2 * h..b1 + 3 * h].copy_from_slice(t_emb);
                } else {
                    // VoxCPM 1.5:
                    // Branch 0 (cond):   [mu + t_e, cond_emb(4), x_emb(4)]
                    // Branch 1 (uncond): [0  + t_e, cond_emb(4), x_emb(4)]
                    for i in 0..h {
                        seq[b0 + i] = mu[i] + t_emb[i];
                        seq[b1 + i] = t_emb[i];
                    }
                }
                let cond_off = prefix_tokens * h;
                let x_off = (prefix_tokens + p) * h;
                seq[b0 + cond_off..b0 + x_off].copy_from_slice(cond_emb);
                seq[b0 + x_off..b0 + seq_len * h].copy_from_slice(x_emb);
                seq[b1 + cond_off..b1 + x_off].copy_from_slice(cond_emb);
                seq[b1 + x_off..b1 + seq_len * h].copy_from_slice(x_emb);

                // Run bidirectional MiniCPM-4 DiT with m = 2 * seq_len (18 or 22)!
                self.decoder.forward_bidirectional(
                    backend,
                    rope,
                    seq,
                    BidirShape { batch: 2, seq_len },
                    scratch,
                    cancel,
                )?;

                let tail_off = x_off;
                tail_hidden[..p * h].copy_from_slice(&seq[b0 + tail_off..b0 + seq_len * h]);
                tail_hidden[p * h..2 * p * h]
                    .copy_from_slice(&seq[b1 + tail_off..b1 + seq_len * h]);

                self.out_proj
                    .forward(backend, 2 * p, tail_hidden, vel_out);
                Ok(())
            },
        )
    }
}

/// Borrowed input parameters for [`VoxCpmLocDiT::sample_patch_with_noise`].
pub(super) struct LocDiTSampleInput<'a> {
    pub(super) mu: &'a [f32],
    pub(super) prefix_cond: &'a [f32],
    pub(super) init_noise: &'a [f32],
    pub(super) n_timesteps: usize,
    pub(super) cfg_value: f32,
    pub(super) use_cfg_zero_star: bool,
}

pub(super) struct LocDiTBuffers {
    sin_buf: Vec<f32>,
    time_tmp: Vec<f32>,
    t_emb: Vec<f32>,
    dt_emb: Vec<f32>,
    cond_emb: Vec<f32>,
    x_emb: Vec<f32>,
    seq: Vec<f32>,
    tail_hidden: Vec<f32>,
    vel: Vec<f32>,
}

impl LocDiTBuffers {
    pub(super) fn new(h: usize, p: usize, d: usize, is_v2: bool) -> Self {
        let seq_len = (if is_v2 { 3 } else { 1 }) + p + p;
        Self {
            sin_buf: vec![0.0f32; h],
            time_tmp: vec![0.0f32; h],
            t_emb: vec![0.0f32; h],
            dt_emb: vec![0.0f32; h],
            cond_emb: vec![0.0f32; p * h],
            x_emb: vec![0.0f32; p * h],
            seq: vec![0.0f32; 2 * seq_len * h],
            tail_hidden: vec![0.0f32; 2 * p * h],
            vel: vec![0.0f32; 2 * p * d],
        }
    }
}

/// Fill `out` with deterministic SplitMix64 + Box-Muller Gaussian samples `N(0, scale^2)`.
pub fn fill_deterministic_gaussian(seed: u64, scale: f32, out: &mut [f32]) {
    let mut rng = RngState::new(seed);
    for v in out.iter_mut() {
        *v = rng.next_normal() * scale;
    }
}

/// Deterministic SplitMix64 + Box-Muller Gaussian PRNG (reproducible per seed).
pub(super) struct RngState {
    pub(super) rng: SplitMix64,
    spare: Option<f32>,
}

impl RngState {
    pub(super) fn new(seed: u64) -> Self {
        Self {
            // Preserve the historical initial advance before the first draw.
            rng: SplitMix64::new(seed.wrapping_add(SPLITMIX64_GAMMA)),
            spare: None,
        }
    }

    #[inline]
    pub(super) fn next_normal(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let [z0, z1] = self.rng.next_normal_pair_f32();
        self.spare = Some(z1);
        z0
    }
}

