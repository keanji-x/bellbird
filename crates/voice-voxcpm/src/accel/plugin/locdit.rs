//! Accelerator plugin-backed `PatchDiffusionSolver` adapter for VoxCPM LocDiT.

use std::sync::{Arc, Mutex};

use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::{AccelInfo, AccelRunParams, AccelSubgraphHandle, TensorIn, TensorOut};
use voice_hal::ClusterThreadPool;
use voice_runtime::accel::{AccelBackendHealth, CompiledSubgraph, PluginCompiledSubgraph};

use crate::{sinusoidal_pos_emb, solve_cfm_euler_cfg_guarded, CfmSolveSpec};

use super::super::{validate_patch_solve_io, PatchDiffusionSolver, PatchSolveInput};

const DIT_TIME_EMB_DIM: usize = 1024;
const DIT_MU_TOKENS: usize = 2;

struct LocDiTStepScratch {
    sin_t: Vec<f32>,
    sin_dt: Vec<f32>,
    sin_dt0: Vec<f32>,
    x_pad: Vec<f32>,
    mu_pad: Vec<f32>,
    cond_pad: Vec<f32>,
    vel_pad: Vec<f32>,
    vel_active: Vec<f32>,
}

impl LocDiTStepScratch {
    fn new(static_batch: usize) -> Self {
        let mut sin_dt0 = vec![0.0f32; DIT_TIME_EMB_DIM];
        sinusoidal_pos_emb(0.0, DIT_TIME_EMB_DIM, 1000.0, &mut sin_dt0);
        Self {
            sin_t: vec![0.0f32; DIT_TIME_EMB_DIM],
            sin_dt: vec![0.0f32; DIT_TIME_EMB_DIM],
            sin_dt0,
            x_pad: vec![0.0f32; static_batch * 4 * 64],
            mu_pad: vec![0.0f32; static_batch * DIT_MU_TOKENS * DIT_TIME_EMB_DIM],
            cond_pad: vec![0.0f32; static_batch * 4 * 64],
            vel_pad: vec![0.0f32; static_batch * 8 * 64],
            vel_active: vec![0.0f32; static_batch * 8 * 64],
        }
    }

    fn ensure_capacity(&mut self, static_batch: usize, patch_elems: usize, mu_dim: usize) {
        let need_x = static_batch * patch_elems;
        let need_mu = static_batch * mu_dim;
        let need_vel = static_batch * 2 * patch_elems;
        if self.x_pad.len() < need_x {
            self.x_pad.resize(need_x, 0.0);
        }
        if self.mu_pad.len() < need_mu {
            self.mu_pad.resize(need_mu, 0.0);
        }
        if self.cond_pad.len() < need_x {
            self.cond_pad.resize(need_x, 0.0);
        }
        if self.vel_pad.len() < need_vel {
            self.vel_pad.resize(need_vel, 0.0);
        }
        if self.vel_active.len() < need_vel {
            self.vel_active.resize(need_vel, 0.0);
        }
    }
}

/// Accelerator plugin-backed `PatchDiffusionSolver` (`voice_accel_v3` single-step C-ABI).
///
/// Runs the exact shared pure-Rust Sway + CFG-Zero* + Euler diffusion loop (`solve_cfm_euler_cfg`)
/// on the host and invokes the external NPU plugin strictly as a stateless 1-step tensor graph
/// executor (`x_in`, `mu_in`, `cond_in`, `sin_t`, `sin_dt` -> `vel_out`).
pub struct PluginLocDiTSolver {
    subgraph: PluginCompiledSubgraph,
    model_fp: [u8; 16],
    static_batch: usize,
    supported_batches: Vec<usize>,
    dit_mean_mode: bool,
    scratch: Mutex<LocDiTStepScratch>,
}

impl PluginLocDiTSolver {
    pub fn from_subgraph(
        subgraph: PluginCompiledSubgraph,
        model_fp: [u8; 16],
        max_batch: usize,
        dit_mean_mode: bool,
    ) -> Self {
        let max_b = max_batch.max(1);
        let supported_batches = (1..=max_b).collect();
        Self {
            subgraph,
            model_fp,
            static_batch: max_b,
            supported_batches,
            dit_mean_mode,
            scratch: Mutex::new(LocDiTStepScratch::new(max_b)),
        }
    }

    pub fn new(handle: AccelSubgraphHandle, model_fp: [u8; 16]) -> Self {
        let max_b = (handle.info().max_batch as usize).max(1);
        Self::with_max_batch_and_health(handle, model_fp, max_b, Arc::new(AccelBackendHealth::new()))
    }

    pub fn with_max_batch(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
    ) -> Self {
        Self::with_max_batch_and_health(
            handle,
            model_fp,
            max_batch,
            Arc::new(AccelBackendHealth::new()),
        )
    }

    pub fn with_max_batch_and_health(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        Self::with_options(handle, model_fp, max_batch, false, health)
    }

    pub fn with_options(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
        dit_mean_mode: bool,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        let sg = PluginCompiledSubgraph::new("locdit", handle, health);
        Self::from_subgraph(sg, model_fp, max_batch, dit_mean_mode)
    }

    pub fn info(&self) -> &AccelInfo {
        self.subgraph.info()
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model_fp
    }

    pub fn is_poisoned(&self) -> bool {
        self.subgraph.health().is_poisoned()
    }
}

impl PatchDiffusionSolver for PluginLocDiTSolver {
    fn backend_name(&self) -> &str {
        self.subgraph.backend_name()
    }

    fn supported_batches(&self) -> &[usize] {
        &self.supported_batches
    }

    fn solve_patches(
        &self,
        input: &PatchSolveInput<'_>,
        out_patches: &mut [f32],
        _pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let mu_dim = validate_patch_solve_io(&self.supported_batches, input, out_patches)?;
        if mu_dim != DIT_MU_TOKENS * DIT_TIME_EMB_DIM {
            return Err(TtsError::InvalidArgument(format!(
                "PluginLocDiTSolver expects VoxCPM2 mu_dim={} (got {mu_dim})",
                DIT_MU_TOKENS * DIT_TIME_EMB_DIM
            )));
        }

        let b = input.batch_size;
        let static_b = self.static_batch;
        let p = input.patch_size;
        let d = input.feat_dim;
        let pd = p * d;
        let active_x = b * pd;
        let active_mu = b * mu_dim;
        let active_vel = b * 2 * pd;

        let b_u32 = u32::try_from(b)
            .map_err(|_| TtsError::InvalidArgument("batch_size exceeds u32".into()))?;
        let static_b_u32 = u32::try_from(static_b)
            .map_err(|_| TtsError::InvalidArgument("static_batch exceeds u32".into()))?;
        let p_u32 = u32::try_from(p)
            .map_err(|_| TtsError::InvalidArgument("patch_size exceeds u32".into()))?;
        let d_u32 = u32::try_from(d)
            .map_err(|_| TtsError::InvalidArgument("feat_dim exceeds u32".into()))?;
        let vel_p_u32 = u32::try_from(2 * p)
            .map_err(|_| TtsError::InvalidArgument("2*patch_size exceeds u32".into()))?;
        let params = AccelRunParams::new(b_u32, input.perf_hint.to_abi());

        let mut sc = self
            .scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        sc.ensure_capacity(static_b, pd, mu_dim);

        let LocDiTStepScratch {
            sin_t,
            sin_dt,
            sin_dt0,
            x_pad,
            mu_pad,
            cond_pad,
            vel_pad,
            vel_active,
        } = &mut *sc;

        // Prepare padded `mu_in` and `cond_in` once per patch solve (constant across Euler steps).
        // Inactive lanes [B..static_b) are explicitly zeroed every call so no state leaks across calls.
        let total_x = static_b * pd;
        let total_mu = static_b * mu_dim;
        let total_vel = static_b * 2 * pd;
        mu_pad[..active_mu].copy_from_slice(input.mu);
        mu_pad[active_mu..total_mu].fill(0.0);
        cond_pad[..active_x].copy_from_slice(input.prefix_cond);
        cond_pad[active_x..total_x].fill(0.0);

        let name_x = c"x_in";
        let name_mu = c"mu_in";
        let name_cond = c"cond_in";
        let name_sin_t = c"sin_t";
        let name_sin_dt = c"sin_dt";
        let name_vel = c"vel_out";

        solve_cfm_euler_cfg_guarded(
            &CfmSolveSpec {
                batch_size: b,
                patch_elems: pd,
                init_noise: input.init_noise,
                n_timesteps: input.steps,
                cfg_value: input.cfg_scale,
                use_cfg_zero_star: input.use_cfg_zero_star,
            },
            vel_active,
            out_patches,
            cancel,
            |step_fn| {
                self.subgraph.health().execute_guarded_result(
                    "LocDiT",
                    self.subgraph.backend_name(),
                    cancel,
                    step_fn,
                )
            },
            |t, dt, x_curr, vel_out| {
                sinusoidal_pos_emb(t, DIT_TIME_EMB_DIM, 1000.0, sin_t);
                let sin_dt_slice: &[f32] = if self.dit_mean_mode {
                    sinusoidal_pos_emb(dt, DIT_TIME_EMB_DIM, 1000.0, sin_dt);
                    sin_dt.as_slice()
                } else {
                    sin_dt0.as_slice()
                };

                // Pre-fill active output buffer with NaN sentinel so a buggy plugin returning OK
                // without writing every output element is caught and poisoned immediately.
                vel_out.fill(f32::NAN);

                if static_b == 1 {
                    let inputs = [
                        TensorIn::new(name_x, x_curr, 2, [p_u32, d_u32, 0, 0]),
                        TensorIn::new(
                            name_mu,
                            &mu_pad[..total_mu],
                            2,
                            [DIT_MU_TOKENS as u32, DIT_TIME_EMB_DIM as u32, 0, 0],
                        ),
                        TensorIn::new(
                            name_cond,
                            &cond_pad[..total_x],
                            2,
                            [p_u32, d_u32, 0, 0],
                        ),
                        TensorIn::new(
                            name_sin_t,
                            sin_t.as_slice(),
                            2,
                            [1, DIT_TIME_EMB_DIM as u32, 0, 0],
                        ),
                        TensorIn::new(
                            name_sin_dt,
                            sin_dt_slice,
                            2,
                            [1, DIT_TIME_EMB_DIM as u32, 0, 0],
                        ),
                    ];
                    let mut outputs = [TensorOut::new(
                        name_vel,
                        vel_out,
                        2,
                        [vel_p_u32, d_u32, 0, 0],
                    )];
                    self.subgraph
                        .run_raw(&inputs, &mut outputs, &params)
                        .map_err(|e| {
                            TtsError::Internal(format!(
                                "LocDiT plugin `{}` error: {e}",
                                self.subgraph.backend_name()
                            ))
                        })?;
                } else {
                    x_pad[..active_x].copy_from_slice(x_curr);
                    x_pad[active_x..total_x].fill(0.0);
                    vel_pad[..active_vel].fill(f32::NAN);
                    let inputs = [
                        TensorIn::new(
                            name_x,
                            &x_pad[..total_x],
                            3,
                            [static_b_u32, p_u32, d_u32, 0],
                        ),
                        TensorIn::new(
                            name_mu,
                            &mu_pad[..total_mu],
                            3,
                            [
                                static_b_u32,
                                DIT_MU_TOKENS as u32,
                                DIT_TIME_EMB_DIM as u32,
                                0,
                            ],
                        ),
                        TensorIn::new(
                            name_cond,
                            &cond_pad[..total_x],
                            3,
                            [static_b_u32, p_u32, d_u32, 0],
                        ),
                        TensorIn::new(
                            name_sin_t,
                            sin_t.as_slice(),
                            2,
                            [1, DIT_TIME_EMB_DIM as u32, 0, 0],
                        ),
                        TensorIn::new(
                            name_sin_dt,
                            sin_dt_slice,
                            2,
                            [1, DIT_TIME_EMB_DIM as u32, 0, 0],
                        ),
                    ];
                    let mut outputs = [TensorOut::new(
                        name_vel,
                        &mut vel_pad[..total_vel],
                        3,
                        [static_b_u32, vel_p_u32, d_u32, 0],
                    )];
                    self.subgraph
                        .run_raw(&inputs, &mut outputs, &params)
                        .map_err(|e| {
                            TtsError::Internal(format!(
                                "LocDiT plugin `{}` error: {e}",
                                self.subgraph.backend_name()
                            ))
                        })?;
                    vel_out.copy_from_slice(&vel_pad[..active_vel]);
                }
                Ok(())
            },
        )
    }
}

