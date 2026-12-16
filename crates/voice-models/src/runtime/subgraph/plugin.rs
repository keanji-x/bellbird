//! Concrete `voice_accel_v3` C-ABI plugin adapters and accelerator bundle resolver.

use crate::observation::{enter, Catalog, Op, Phase, Probe};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::{
    AccelInfo, AccelPluginLibrary, AccelRunParams, AccelSubgraphHandle, TensorIn, TensorOut,
};
use voice_hal::{ClusterThreadPool, DeviceProfile};

use crate::voxcpm15::{sinusoidal_pos_emb, solve_cfm_euler_cfg_guarded};

use super::{
    select_execution_profile, validate_patch_encode_io, validate_patch_solve_io,
    AccelBackendHealth, AccelOffloadConfig, AccelPolicy, ExecutionProfile, LmBackboneAccel,
    LmBackboneSession, PatchDiffusionSolver, PatchEncodeInput, PatchEncoder, PatchSolveInput,
    PerfHint, VoxCpmHtpBundle,
};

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
    handle: AccelSubgraphHandle,
    info: AccelInfo,
    model_fp: [u8; 16],
    static_batch: usize,
    supported_batches: Vec<usize>,
    dit_mean_mode: bool,
    health: Arc<AccelBackendHealth>,
    scratch: Mutex<LocDiTStepScratch>,
}

impl PluginLocDiTSolver {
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
        let info = handle.info().clone();
        let max_b = max_batch.max(1);
        let supported_batches = (1..=max_b).collect();
        Self {
            handle,
            info,
            model_fp,
            static_batch: max_b,
            supported_batches,
            dit_mean_mode,
            health,
            scratch: Mutex::new(LocDiTStepScratch::new(max_b)),
        }
    }

    pub fn info(&self) -> &AccelInfo {
        &self.info
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model_fp
    }

    pub fn is_poisoned(&self) -> bool {
        self.health.is_poisoned()
    }
}

impl PatchDiffusionSolver for PluginLocDiTSolver {
    fn backend_name(&self) -> &str {
        &self.info.backend_name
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

        let res = solve_cfm_euler_cfg_guarded(
            b,
            pd,
            input.init_noise,
            input.steps,
            input.cfg_scale,
            input.use_cfg_zero_star,
            vel_active,
            out_patches,
            cancel,
            |step_fn| {
                self.health
                    .execute_guarded_result("LocDiT", &self.info.backend_name, cancel, step_fn)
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
                    self.handle
                        .run(&params, &inputs, &mut outputs)
                        .map_err(|e| {
                            TtsError::Internal(format!(
                                "LocDiT plugin `{}` error: {e}",
                                self.info.backend_name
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
                    self.handle
                        .run(&params, &inputs, &mut outputs)
                        .map_err(|e| {
                            TtsError::Internal(format!(
                                "LocDiT plugin `{}` error: {e}",
                                self.info.backend_name
                            ))
                        })?;
                    vel_out.copy_from_slice(&vel_pad[..active_vel]);
                }
                Ok(())
            },
        );
        res
    }
}

/// Accelerator plugin-backed `PatchEncoder` (`voice_accel_v2` C-ABI).
///
/// Invokes subgraph `"patch_feat"` (`[B, P, D]`) -> `"lm_embed"` (`[B, H_lm]`).
pub struct PluginPatchEncoder {
    handle: AccelSubgraphHandle,
    info: AccelInfo,
    model_fp: [u8; 16],
    max_batch: usize,
    health: Arc<AccelBackendHealth>,
}

impl PluginPatchEncoder {
    pub fn new(handle: AccelSubgraphHandle, model_fp: [u8; 16]) -> Self {
        let max_b = (handle.info().max_batch as usize).max(1);
        Self::with_max_batch_and_health(
            handle,
            model_fp,
            max_b,
            Arc::new(AccelBackendHealth::new()),
        )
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
        let info = handle.info().clone();
        Self {
            handle,
            info,
            model_fp,
            max_batch: max_batch.max(1),
            health,
        }
    }

    pub fn info(&self) -> &AccelInfo {
        &self.info
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model_fp
    }
}

impl PatchEncoder for PluginPatchEncoder {
    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn encode_patches(
        &self,
        input: &PatchEncodeInput<'_>,
        out_lm_embed: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let h_lm = validate_patch_encode_io(self.max_batch, input, out_lm_embed)?;

        let b_u32 = u32::try_from(input.batch_size)
            .map_err(|_| TtsError::InvalidArgument("batch_size exceeds u32".into()))?;
        let p_u32 = u32::try_from(input.patch_size)
            .map_err(|_| TtsError::InvalidArgument("patch_size exceeds u32".into()))?;
        let d_u32 = u32::try_from(input.feat_dim)
            .map_err(|_| TtsError::InvalidArgument("feat_dim exceeds u32".into()))?;
        let h_u32 = u32::try_from(h_lm)
            .map_err(|_| TtsError::InvalidArgument("h_lm exceeds u32".into()))?;

        let name_in = c"patch_feat";
        let name_out = c"lm_embed";

        let params = AccelRunParams::new(b_u32, input.perf_hint.to_abi());
        let inputs = [TensorIn::new(
            name_in,
            input.patch_feat,
            3,
            [b_u32, p_u32, d_u32, 0],
        )];
        self.health
            .execute_guarded("LocEnc", &self.info.backend_name, cancel, || {
                out_lm_embed.fill(f32::NAN);
                let probe = Probe::start(Op::Enc);
                {
                    let mut outputs = [TensorOut::new(
                        name_out,
                        out_lm_embed,
                        2,
                        [b_u32, h_u32, 0, 0],
                    )];
                    self.handle
                        .run(&params, &inputs, &mut outputs)
                        .inspect_err(|_| probe.failed())
                        .map_err(|e| e.to_string())?;
                }
                Ok(probe.finish(out_lm_embed))
            })
    }
}

/// Exclusive non-blocking utterance permit guarding stateful accelerator KV buffers.
///
/// Full-NPU LM handles own a single mutable KV buffer whose lifetime spans an entire utterance
/// (including caller-provided streaming callbacks). Failing fast on contention guarantees a slow
/// consumer or re-entrant callback can never deadlock another stream or corrupt KV state.
#[derive(Debug, Default)]
pub(super) struct LmSessionGate {
    busy: AtomicBool,
}

pub(super) struct LmSessionPermit<'a> {
    gate: &'a LmSessionGate,
}

impl Drop for LmSessionPermit<'_> {
    fn drop(&mut self) {
        self.gate.busy.store(false, Ordering::Release);
    }
}

impl LmSessionGate {
    pub(super) fn try_acquire<'a>(
        &'a self,
        backend_name: &str,
        health: &AccelBackendHealth,
        cancel: &CancelToken,
    ) -> Result<LmSessionPermit<'a>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if health.is_poisoned() {
            return Err(TtsError::Internal(format!(
                "HTP LM ({backend_name}) disabled after prior backend failure"
            )));
        }
        if self
            .busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(TtsError::Internal(format!(
                "HTP LM ({backend_name}) busy with another active synthesis stream"
            )));
        }
        Ok(LmSessionPermit { gate: self })
    }
}

/// Stateful prefix-cache metadata guarding persistent HTP LM KV buffers across utterances.
#[derive(Debug, Default)]
pub(super) struct LmPrefixCacheState {
    cached: Mutex<Option<(u64, usize)>>,
}

impl LmPrefixCacheState {
    pub(super) fn has(
        &self,
        prefix_hash: u64,
        prefix_len: usize,
        max_seq: usize,
        poisoned: bool,
    ) -> bool {
        if prefix_len == 0 || prefix_len >= max_seq || poisoned {
            return false;
        }
        matches!(
            *self.cached.lock().unwrap_or_else(|e| e.into_inner()),
            Some((h, l)) if h == prefix_hash && l == prefix_len
        )
    }

    pub(super) fn mark(&self, prefix_hash: u64, prefix_len: usize, max_seq: usize) {
        let mut g = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if prefix_len == 0 || prefix_len >= max_seq {
            *g = None;
        } else {
            *g = Some((prefix_hash, prefix_len));
        }
    }

    pub(super) fn clear(&self) {
        *self.cached.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Invalidate cached prefix metadata whenever a write starts at `pos == 0` or overlaps
    /// any position inside `[0..cached_len)`, preventing KV drift on partial rewinds.
    pub(super) fn invalidate_if_overwritten(&self, pos: usize) {
        let mut g = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if pos == 0 || matches!(*g, Some((_, cached_len)) if pos < cached_len) {
            *g = None;
        }
    }
}

/// Plugin-backed 3-shard W4A16 LM accelerator (`base_lm.p0` + `base_lm.p1` + `res_lm`).
pub struct PluginLmBackbone {
    base_p0: AccelSubgraphHandle,
    base_p1: AccelSubgraphHandle,
    res_lm: AccelSubgraphHandle,
    info: AccelInfo,
    max_seq: usize,
    health: Arc<AccelBackendHealth>,
    session_gate: LmSessionGate,
    cached_prefix: LmPrefixCacheState,
}

impl PluginLmBackbone {
    // Optional QNN v3 query. Older plugins reject the query and retain B1.
    fn batch4_ready(&self) -> bool {
        let params = AccelRunParams::new(4, PerfHint::Balanced.to_abi());
        [&self.base_p0, &self.base_p1, &self.res_lm]
            .iter()
            .all(|shard| {
                let mut ready = [0.0];
                shard
                    .run(
                        &params,
                        &[TensorIn::new(c"query_b4", &[0.0], 1, [1, 0, 0, 0])],
                        &mut [TensorOut::new(c"b4_ready", &mut ready, 1, [1, 0, 0, 0])],
                    )
                    .is_ok()
                    && ready[0] == 1.0
            })
    }

    pub const STATIC_MAX_SEQ: usize = 256;
    pub const MIN_STATIC_MAX_SEQ: usize = 64;
    pub const MAX_STATIC_MAX_SEQ: usize = 4096;
    pub const PREFILL_CHUNK: usize = 16;
    pub const HIDDEN_DIM: usize = 2048;
    pub const HEAD_DIM: usize = 128;

    pub fn new(
        base_p0: AccelSubgraphHandle,
        base_p1: AccelSubgraphHandle,
        res_lm: AccelSubgraphHandle,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        Self::with_max_seq(base_p0, base_p1, res_lm, Self::STATIC_MAX_SEQ, health)
    }

    pub fn with_max_seq(
        base_p0: AccelSubgraphHandle,
        base_p1: AccelSubgraphHandle,
        res_lm: AccelSubgraphHandle,
        max_seq: usize,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        let info = base_p0.info().clone();
        let max_seq = max_seq.clamp(Self::MIN_STATIC_MAX_SEQ, Self::MAX_STATIC_MAX_SEQ);
        Self {
            base_p0,
            base_p1,
            res_lm,
            info,
            max_seq,
            health,
            session_gate: LmSessionGate::default(),
            cached_prefix: LmPrefixCacheState::default(),
        }
    }
}

struct PluginLmSession<'a> {
    parent: &'a PluginLmBackbone,
    _permit: LmSessionPermit<'a>,
}

impl LmBackboneAccel for PluginLmBackbone {
    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn acquire_session<'a>(
        &'a self,
        cancel: &CancelToken,
    ) -> Result<Box<dyn LmBackboneSession + 'a>, TtsError> {
        let permit = self
            .session_gate
            .try_acquire(&self.info.backend_name, &self.health, cancel)?;
        Ok(Box::new(PluginLmSession {
            parent: self,
            _permit: permit,
        }))
    }
}

// Serialize the whole operation, including validation of every shard. A partial
// device write makes the cached KV prefix unsafe to advertise on the next stream.
pub(super) fn guarded_batch_step(
    health: &AccelBackendHealth,
    prefix: &LmPrefixCacheState,
    backend: &str,
    cancel: &CancelToken,
    step: impl FnOnce() -> Result<(), TtsError>,
) -> Result<(), TtsError> {
    health.execute_guarded_result("BatchLM", backend, cancel, step)
        .inspect_err(|_| prefix.clear())
}

impl LmBackboneSession for PluginLmSession<'_> {
    fn save_prefill_lane(
        &mut self,
        lane: usize,
        len: usize,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let params = AccelRunParams::new(4, PerfHint::Balanced.to_abi());
        guarded_batch_step(
            &self.parent.health,
            &self.parent.cached_prefix,
            &self.parent.info.backend_name,
            cancel,
            || {
                for shard in [
                    &self.parent.base_p0,
                    &self.parent.base_p1,
                    &self.parent.res_lm,
                ] {
                    if cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    let id = [lane as f32];
                    let mut saved = [0.0];
                    shard
                        .run(
                            &params,
                            &[TensorIn::new(c"save_lane", &id, 1, [1, 0, 0, 0])],
                            &mut [TensorOut::new(c"saved", &mut saved, 1, [1, 0, 0, 0])],
                        )
                        .map_err(|e| TtsError::Internal(format!("B4 snapshot: {e}")))?;
                    if saved[0] != len as f32 {
                        return Err(TtsError::Internal("B4 prefix length mismatch".into()));
                    }
                }
                Ok(())
            },
        )
    }

    fn decode_lanes(
        &mut self,
        ids: &[usize],
        positions: &[usize; 4],
        x: &[f32],
        rope: Option<(&[f32], &[f32])>,
        hint: PerfHint,
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        const H: usize = PluginLmBackbone::HIDDEN_DIM;
        const WIDTH: u32 = 4;
        const X: u32 = WIDTH * H as u32;
        const ROPE: u32 = WIDTH * PluginLmBackbone::HEAD_DIM as u32;
        let params = AccelRunParams::new(4, hint.to_abi());
        let mut slots = [-1f32; 4];
        let mut hidden = vec![0f32; 4 * H];
        let mut next = vec![f32::NAN; 4 * H];
        if x.len() != ids.len() * H || out.len() != x.len() {
            return Err(TtsError::InvalidArgument("invalid B4 input size".into()));
        }
        for (j, &b) in ids.iter().enumerate() {
            if b >= 4 || slots[b] >= 0. || positions[b] >= self.parent.max_seq {
                return Err(TtsError::InvalidArgument("invalid B4 position".into()));
            }
            slots[b] = positions[b] as f32;
            hidden[b * H..(b + 1) * H].copy_from_slice(&x[j * H..(j + 1) * H]);
        }
        let shards: &[&AccelSubgraphHandle] = if rope.is_some() {
            &[&self.parent.base_p0, &self.parent.base_p1]
        } else {
            &[&self.parent.res_lm]
        };
        guarded_batch_step(
            &self.parent.health,
            &self.parent.cached_prefix,
            &self.parent.info.backend_name,
            cancel,
            || {
                for shard in shards {
                    if cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    let mut inputs = vec![
                        TensorIn::new(c"x_in", &hidden, 1, [X, 0, 0, 0]),
                        TensorIn::new(c"positions", &slots, 1, [4, 0, 0, 0]),
                    ];
                    if let Some((cos, sin)) = rope {
                        inputs.push(TensorIn::new(c"cos_t", cos, 1, [ROPE, 0, 0, 0]));
                        inputs.push(TensorIn::new(c"sin_t", sin, 1, [ROPE, 0, 0, 0]));
                    }
                    next.fill(f32::NAN);
                    shard
                        .run(
                            &params,
                            &inputs,
                            &mut [TensorOut::new(c"x_out", &mut next, 1, [X, 0, 0, 0])],
                        )
                        .map_err(|e| TtsError::Internal(format!("B4 decode: {e}")))?;
                    if !next.iter().all(|v| v.is_finite()) {
                        return Err(TtsError::Internal("invalid B4 LM output".into()));
                    }
                    std::mem::swap(&mut hidden, &mut next);
                }
                Ok(())
            },
        )?;
        for (j, &b) in ids.iter().enumerate() {
            out[j * H..(j + 1) * H].copy_from_slice(&hidden[b * H..(b + 1) * H]);
        }
        Ok(())
    }

    fn max_seq(&self) -> usize {
        self.parent.max_seq
    }

    fn has_cached_prefix(&self, prefix_hash: u64, prefix_len: usize) -> bool {
        self.parent.cached_prefix.has(
            prefix_hash,
            prefix_len,
            self.parent.max_seq,
            self.parent.health.is_poisoned(),
        )
    }

    fn mark_prefix_cached(&mut self, prefix_hash: u64, prefix_len: usize) {
        self.parent
            .cached_prefix
            .mark(prefix_hash, prefix_len, self.parent.max_seq);
    }

    fn clear_cached_prefix(&mut self) {
        self.parent.cached_prefix.clear();
    }

    fn step_base(
        &mut self,
        x_in: &[f32],
        pos: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if pos >= self.parent.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP base_lm pos={pos} exceeds static KV max_seq={}",
                self.parent.max_seq
            )));
        }
        if x_in.len() != PluginLmBackbone::HIDDEN_DIM
            || x_out.len() != PluginLmBackbone::HIDDEN_DIM
            || cos_t.len() != PluginLmBackbone::HEAD_DIM
            || sin_t.len() != PluginLmBackbone::HEAD_DIM
        {
            return Err(TtsError::InvalidArgument(
                "HTP base_lm input/output tensor length mismatch".into(),
            ));
        }

        self.parent.cached_prefix.invalidate_if_overwritten(pos);
        let params = AccelRunParams::for_lm_step(pos as u32, perf_hint.to_abi());
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let hd = PluginLmBackbone::HEAD_DIM as u32;

        let res = self.parent
            .health
            .execute_guarded("BaseLM", &self.parent.info.backend_name, cancel, || {
                let mut h_mid = [f32::NAN; PluginLmBackbone::HIDDEN_DIM];
                x_out.fill(f32::NAN);
                let probe = Probe::start(Op::P0);
                {
                    let in0 = [
                        TensorIn::new(c"x_in", x_in, 3, [1, 1, h_dim, 0]),
                        TensorIn::new(c"cos_t", cos_t, 4, [1, 1, 1, hd]),
                        TensorIn::new(c"sin_t", sin_t, 4, [1, 1, 1, hd]),
                    ];
                    let mut out0 = [TensorOut::new(c"x_out", &mut h_mid, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .base_p0
                        .run(&params, &in0, &mut out0)
                        .inspect_err(|_| probe.failed())
                        .map_err(|e| e.to_string())?;
                }
                if !probe.finish(&h_mid) {
                    return Ok(false);
                }
                let probe = Probe::start(Op::P1);
                {
                    let in1 = [
                        TensorIn::new(c"x_in", &h_mid, 3, [1, 1, h_dim, 0]),
                        TensorIn::new(c"cos_t", cos_t, 4, [1, 1, 1, hd]),
                        TensorIn::new(c"sin_t", sin_t, 4, [1, 1, 1, hd]),
                    ];
                    let mut out1 = [TensorOut::new(c"x_out", x_out, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .base_p1
                        .run(&params, &in1, &mut out1)
                        .inspect_err(|_| probe.failed())
                        .map_err(|e| e.to_string())?;
                }
                Ok(probe.finish(x_out))
            });
        if res.is_err() {
            self.clear_cached_prefix();
        }
        res
    }

    fn step_res(
        &mut self,
        x_in: &[f32],
        pos: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if pos >= self.parent.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP res_lm pos={pos} exceeds static KV max_seq={}",
                self.parent.max_seq
            )));
        }
        if x_in.len() != PluginLmBackbone::HIDDEN_DIM
            || x_out.len() != PluginLmBackbone::HIDDEN_DIM
        {
            return Err(TtsError::InvalidArgument(
                "HTP res_lm input/output tensor length mismatch".into(),
            ));
        }

        self.parent.cached_prefix.invalidate_if_overwritten(pos);
        let params = AccelRunParams::for_lm_step(pos as u32, perf_hint.to_abi());
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;

        let res = self.parent
            .health
            .execute_guarded("ResLM", &self.parent.info.backend_name, cancel, || {
                x_out.fill(f32::NAN);
                let probe = Probe::start(Op::Res);
                {
                    let ins = [TensorIn::new(c"x_in", x_in, 3, [1, 1, h_dim, 0])];
                    let mut outs = [TensorOut::new(c"x_out", x_out, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .res_lm
                        .run(&params, &ins, &mut outs)
                        .inspect_err(|_| probe.failed())
                        .map_err(|e| e.to_string())?;
                }
                Ok(probe.finish(x_out))
            });
        if res.is_err() {
            self.clear_cached_prefix();
        }
        res
    }

    fn prefill_base(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        seq_len: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if seq_len == 0 {
            return Ok(());
        }
        match start_pos.checked_add(seq_len) {
            Some(end) if end <= self.parent.max_seq => {}
            _ => {
                return Err(TtsError::InvalidArgument(format!(
                    "HTP base_lm prefill [{start_pos}..+{seq_len}) exceeds static KV max_seq={}",
                    self.parent.max_seq
                )));
            }
        }
        let expected_h = seq_len.saturating_mul(PluginLmBackbone::HIDDEN_DIM);
        let expected_hd = seq_len.saturating_mul(PluginLmBackbone::HEAD_DIM);
        if x_in.len() != expected_h
            || x_out.len() != expected_h
            || cos_t.len() != expected_hd
            || sin_t.len() != expected_hd
        {
            return Err(TtsError::InvalidArgument(
                "HTP base_lm prefill tensor length mismatch".into(),
            ));
        }

        self.parent
            .cached_prefix
            .invalidate_if_overwritten(start_pos);
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let hd = PluginLmBackbone::HEAD_DIM as u32;
        let mut h_mid = vec![0.0f32; PluginLmBackbone::PREFILL_CHUNK * PluginLmBackbone::HIDDEN_DIM];
        let mut offset = 0usize;
        while offset < seq_len {
            if cancel.is_cancelled() {
                self.clear_cached_prefix();
                return Err(TtsError::Cancelled);
            }
            let chunk = (seq_len - offset).min(PluginLmBackbone::PREFILL_CHUNK);
            let cur_pos = start_pos + offset;
            let params = AccelRunParams::for_lm_step(cur_pos as u32, perf_hint.to_abi());
            let x_slice = &x_in[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let out_slice = &mut x_out[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let cos_slice = &cos_t[offset * PluginLmBackbone::HEAD_DIM
                ..(offset + chunk) * PluginLmBackbone::HEAD_DIM];
            let sin_slice = &sin_t[offset * PluginLmBackbone::HEAD_DIM
                ..(offset + chunk) * PluginLmBackbone::HEAD_DIM];
            let mid_slice = &mut h_mid[..chunk * PluginLmBackbone::HIDDEN_DIM];
            let c_u32 = chunk as u32;

            let step_res = self.parent.health.execute_guarded(
                "BaseLM",
                &self.parent.info.backend_name,
                cancel,
                || {
                    mid_slice.fill(f32::NAN);
                    out_slice.fill(f32::NAN);
                    let probe = Probe::start(Op::P0);
                    {
                        let in0 = [
                            TensorIn::new(c"x_in", x_slice, 3, [1, c_u32, h_dim, 0]),
                            TensorIn::new(c"cos_t", cos_slice, 4, [1, 1, c_u32, hd]),
                            TensorIn::new(c"sin_t", sin_slice, 4, [1, 1, c_u32, hd]),
                        ];
                        let mut out0 =
                            [TensorOut::new(c"x_out", mid_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .base_p0
                            .run(&params, &in0, &mut out0)
                            .inspect_err(|_| probe.failed())
                            .map_err(|e| e.to_string())?;
                    }
                    if !probe.finish(mid_slice) {
                        return Ok(false);
                    }
                    let probe = Probe::start(Op::P1);
                    {
                        let in1 = [
                            TensorIn::new(c"x_in", mid_slice, 3, [1, c_u32, h_dim, 0]),
                            TensorIn::new(c"cos_t", cos_slice, 4, [1, 1, c_u32, hd]),
                            TensorIn::new(c"sin_t", sin_slice, 4, [1, 1, c_u32, hd]),
                        ];
                        let mut out1 =
                            [TensorOut::new(c"x_out", out_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .base_p1
                            .run(&params, &in1, &mut out1)
                            .inspect_err(|_| probe.failed())
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(probe.finish(out_slice))
                },
            );
            if let Err(err) = step_res {
                self.clear_cached_prefix();
                return Err(err);
            }
            offset += chunk;
        }
        Ok(())
    }

    fn prefill_res(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        seq_len: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if seq_len == 0 {
            return Ok(());
        }
        match start_pos.checked_add(seq_len) {
            Some(end) if end <= self.parent.max_seq => {}
            _ => {
                return Err(TtsError::InvalidArgument(format!(
                    "HTP res_lm prefill [{start_pos}..+{seq_len}) exceeds static KV max_seq={}",
                    self.parent.max_seq
                )));
            }
        }
        let expected_h = seq_len.saturating_mul(PluginLmBackbone::HIDDEN_DIM);
        if x_in.len() != expected_h || x_out.len() != expected_h {
            return Err(TtsError::InvalidArgument(
                "HTP res_lm prefill tensor length mismatch".into(),
            ));
        }

        self.parent
            .cached_prefix
            .invalidate_if_overwritten(start_pos);
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let mut offset = 0usize;
        while offset < seq_len {
            if cancel.is_cancelled() {
                self.clear_cached_prefix();
                return Err(TtsError::Cancelled);
            }
            let chunk = (seq_len - offset).min(PluginLmBackbone::PREFILL_CHUNK);
            let cur_pos = start_pos + offset;
            let params = AccelRunParams::for_lm_step(cur_pos as u32, perf_hint.to_abi());
            let x_slice = &x_in[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let out_slice = &mut x_out[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let c_u32 = chunk as u32;

            let step_res = self.parent.health.execute_guarded(
                "ResLM",
                &self.parent.info.backend_name,
                cancel,
                || {
                    out_slice.fill(f32::NAN);
                    let probe = Probe::start(Op::Res);
                    {
                        let ins = [TensorIn::new(c"x_in", x_slice, 3, [1, c_u32, h_dim, 0])];
                        let mut outs =
                            [TensorOut::new(c"x_out", out_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .res_lm
                            .run(&params, &ins, &mut outs)
                            .inspect_err(|_| probe.failed())
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(probe.finish(out_slice))
                },
            );
            if let Err(err) = step_res {
                self.clear_cached_prefix();
                return Err(err);
            }
            offset += chunk;
        }
        Ok(())
    }
}

/// Top-level manifest written atomically by Android `AccelAssetStaging.kt` inside `cacheDir`
/// once all per-backend `assets/accel/<backend>/` assets have been SHA-256 verified and committed.
pub const ACCEL_STAGED_MANIFEST_FILENAME: &str = ".accel_staged_manifest";
const ACCEL_BACKEND_MANIFEST_FILENAME: &str = ".accel_backend_manifest";
const ACCEL_INCOMPLETE_STAMP: &str = "INCOMPLETE";

/// Verify and parse the Android top-level `.accel_staged_manifest` inside `cache_dir`.
///
fn is_safe_staged_asset_name(name: &str) -> bool {
    if name.is_empty()
        || name.len() > 160
        || name.starts_with('.')
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".onnx")
        || lower.ends_with(".onnx.data")
        || lower.ends_with(".bin")
        || lower.ends_with(".json")
}

fn is_lower_hex_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_real_non_symlink_dir(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_dir())
}

fn is_real_non_symlink_file(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_file())
}

fn is_valid_generation_dir_name(name: &str) -> bool {
    let Some(hex) = name.strip_prefix("gen_") else {
        return false;
    };
    hex.len() == 16 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Fail-closed rules (closes Android `cpu_fallback` plugin-escape and stale/revoked-file shadowing):
/// - Returns `None` if `cache_dir` ends with `cpu_fallback`, is a symlink, or if
///   `.accel_staged_manifest` is missing, a symlink, unreadable, empty, or stamped `INCOMPLETE`.
/// - Every listed `backend_id` must be unique, pass `is_valid_backend_id`, have a committed,
///   non-symlink `cache_dir/accel/<backend_id>/.accel_backend_manifest` whose line 1 matches the
///   top-level stamp and whose line 2 names a generation-isolated `gen=<gen_16hex>` directory.
/// - The generation directory `cache_dir/accel/<backend_id>/<gen_16hex>` must be a real
///   non-symlink directory containing ONLY the exact non-empty unique `<name>\t<size>\t<sha256>`
///   entries listed in `.accel_backend_manifest` (zero stray/revoked files!).
/// - For `qnn`, the staged file set MUST explicitly include `accel_bundle_manifest.json` so a
///   lone unrelated JSON file can never authorize QNN.
pub fn parse_android_staged_manifest(cache_dir: &Path) -> Option<Vec<(String, std::path::PathBuf)>> {
    use std::collections::HashSet;

    if cache_dir.file_name().and_then(|n| n.to_str()) == Some("cpu_fallback") {
        return None;
    }
    if !is_real_non_symlink_dir(cache_dir) {
        return None;
    }
    let manifest_path = cache_dir.join(ACCEL_STAGED_MANIFEST_FILENAME);
    if !is_real_non_symlink_file(&manifest_path) {
        return None;
    }
    let accel_root = cache_dir.join("accel");
    if !is_real_non_symlink_dir(&accel_root) {
        return None;
    }
    let content = std::fs::read_to_string(&manifest_path).ok()?;
    let mut lines = content.lines().map(str::trim);
    let stamp = lines.next()?;
    if stamp.is_empty() || stamp == ACCEL_INCOMPLETE_STAMP {
        return None;
    }
    let mut backends = Vec::new();
    let mut seen_backends = HashSet::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if !voice_hal::plugin_abi::is_valid_backend_id(line) {
            return None;
        }
        if !seen_backends.insert(line.to_string()) {
            return None;
        }
        let backend_dir = accel_root.join(line);
        if !is_real_non_symlink_dir(&backend_dir) {
            return None;
        }
        let backend_manifest = backend_dir.join(ACCEL_BACKEND_MANIFEST_FILENAME);
        if !is_real_non_symlink_file(&backend_manifest) {
            return None;
        }
        let b_content = std::fs::read_to_string(&backend_manifest).ok()?;
        let mut b_lines = b_content.lines();
        let b_stamp = b_lines.next().map(str::trim).unwrap_or("");
        if b_stamp != stamp {
            return None;
        }
        let gen_line = b_lines.next().map(str::trim).unwrap_or("");
        let gen_name = gen_line.strip_prefix("gen=")?;
        if !is_valid_generation_dir_name(gen_name) {
            return None;
        }
        let gen_dir = backend_dir.join(gen_name);
        if !is_real_non_symlink_dir(&gen_dir) {
            return None;
        }

        let mut seen_files = HashSet::new();
        for raw_entry in b_lines {
            let trimmed = raw_entry.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut cols = trimmed.split('\t');
            let name = cols.next()?;
            let size_str = cols.next()?;
            let sha = cols.next()?;
            if cols.next().is_some() {
                return None;
            }
            let size: u64 = size_str.parse().ok()?;
            if !is_safe_staged_asset_name(name)
                || size == 0
                || !is_lower_hex_sha256(sha)
                || !seen_files.insert(name.to_string())
            {
                return None;
            }
            let asset_path = gen_dir.join(name);
            let meta = std::fs::symlink_metadata(&asset_path).ok()?;
            if !meta.file_type().is_file() || meta.len() != size {
                return None;
            }
        }
        if seen_files.is_empty() {
            return None;
        }
        if line == "qnn" && !seen_files.contains("accel_bundle_manifest.json") {
            return None;
        }
        // Closed-directory guarantee: generation dir must contain ONLY declared entries.
        let mut dir_count = 0usize;
        for entry in std::fs::read_dir(&gen_dir).ok()? {
            let entry = entry.ok()?;
            let fname = entry.file_name();
            let fname_str = fname.to_str()?;
            if !seen_files.contains(fname_str) {
                return None;
            }
            dir_count += 1;
        }
        if dir_count != seen_files.len() {
            return None;
        }
        backends.push((line.to_string(), gen_dir));
    }
    if backends.is_empty() {
        None
    } else {
        Some(backends)
    }
}

/// Maximum size (64 KiB) accepted when reading `accel_bundle_manifest.json` from `backend_cache_dir`.
const MAX_BUNDLE_MANIFEST_BYTES: u64 = 64 * 1024;
const ACCEL_BUNDLE_MANIFEST_FILENAME: &str = "accel_bundle_manifest.json";

/// Read the declared subgraph IDs from `backend_cache_dir/accel_bundle_manifest.json` (bounded <= 64 KiB).
///
struct BundleManifestMeta {
    subgraphs: Vec<String>,
    lm_max_seq: Option<usize>,
}

/// Accepts both the production object form (`"subgraphs": { "<id>": { ... } }`) emitted by
/// `compile_htp_offline.py` and the flat array form (`"subgraphs": ["<id>", ...]`).
/// Returns `None` if the file is absent, a symlink, oversized, malformed, or declares no valid subgraphs
/// (callers gracefully fall back to probing `backend_cache_dir` for graph files).
pub fn read_bundle_manifest_subgraphs(backend_cache_dir: &Path) -> Option<Vec<String>> {
    read_catalog(backend_cache_dir, &mut Catalog::default()).map(|m| m.subgraphs)
}

/// Read optional `compile_options.lm_max_seq` from `accel_bundle_manifest.json` (valid range
/// `64..=4096`). Legacy manifests omit this field (`None`), defaulting to `STATIC_MAX_SEQ = 256`.
pub fn read_bundle_manifest_lm_max_seq(backend_cache_dir: &Path) -> Option<usize> {
    read_catalog(backend_cache_dir, &mut Catalog::default()).and_then(|m| m.lm_max_seq)
}

fn read_catalog(backend_cache_dir: &Path, catalog: &mut Catalog) -> Option<BundleManifestMeta> {
    use std::io::Read;

    let path = backend_cache_dir.join(ACCEL_BUNDLE_MANIFEST_FILENAME);
    if !is_real_non_symlink_file(&path) {
        return None;
    }
    let file = std::fs::File::open(&path).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_BUNDLE_MANIFEST_BYTES + 1)
        .read_to_end(&mut buf)
        .ok()?;
    if buf.len() as u64 > MAX_BUNDLE_MANIFEST_BYTES {
        return None;
    }
    let parsed: serde_json::Value = serde_json::from_slice(&buf).ok()?;
    catalog.manifest(&parsed);
    let root = parsed.as_object()?;
    let lm_max_seq = root
        .get("compile_options")
        .and_then(|co| co.get("lm_max_seq"))
        .and_then(|v| v.as_u64())
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| {
            (PluginLmBackbone::MIN_STATIC_MAX_SEQ..=PluginLmBackbone::MAX_STATIC_MAX_SEQ)
                .contains(&v)
        });
    let subgraphs = root.get("subgraphs")?;
    let declared = match subgraphs {
        serde_json::Value::Array(items) => {
            if items.is_empty() {
                return None;
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let s = item.as_str()?;
                if s.is_empty() {
                    return None;
                }
                out.push(s.to_string());
            }
            out
        }
        serde_json::Value::Object(map) => {
            if map.is_empty() {
                return None;
            }
            let mut out = Vec::with_capacity(map.len());
            for key in map.keys() {
                if key.is_empty() {
                    return None;
                }
                out.push(key.clone());
            }
            out
        }
        _ => return None,
    };
    Some(BundleManifestMeta {
        subgraphs: declared,
        lm_max_seq,
    })
}

fn bundle_has_graph_file(backend_cache_dir: &Path, subgraph_id: &str) -> bool {
    is_real_non_symlink_file(&backend_cache_dir.join(format!("{subgraph_id}.ctx.onnx")))
        || is_real_non_symlink_file(&backend_cache_dir.join(format!("{subgraph_id}.onnx")))
}

/// Resolve optional accelerator subgraph handles for VoxCPM (`locdit.b1`, plus optional
/// `locdit.b4`, `locenc.b1`, `locenc.b4`, and Full-Accel `base_lm`/`res_lm`) using ordered
/// multi-plugin discovery (`libvoice_plugin_<backend>.so`), keeping `ExecutionProfile` strictly
/// closed and HAL-policy-governed.
///
/// When `android_staged_backends` is `Some(backends)`:
/// - Only backends in `backends` are eligible;
/// - Each backend's asset/cache directory is strictly scoped to `cache_dir/accel/<backend>/<gen>`
///   (never scanning flat `cache_dir` or `runtime_dir` for stale graphs).
pub fn resolve_voxcpm_accel_bundle(
    profile: &DeviceProfile,
    cache_dir: &Path,
    model_fp: [u8; 16],
    is_v2: bool,
    dit_mean_mode: bool,
    config: &AccelOffloadConfig,
    android_staged_backends: Option<&[(String, std::path::PathBuf)]>,
) -> VoxCpmHtpBundle {
    use voice_hal::plugin_abi::{discover_plugin_candidates, DEFAULT_PLUGIN_BACKENDS};
    use voice_hal::soc_registry::AccelAuthPolicy;

    let _init = enter(Phase::InitPlugin);
    let mut catalog = Catalog::default();
    catalog.publish();
    if config.policy == AccelPolicy::CpuOnly {
        return VoxCpmHtpBundle::cpu_only();
    }

    let Some(dir) = config.plugin_dir.as_deref() else {
        return VoxCpmHtpBundle::cpu_only();
    };

    if let AccelAuthPolicy::Denied { reason } = profile.npu.auth_policy {
        crate::diagnostics::log(|| {
            format!("[voice-hetero] HAL denied accelerator offload ({reason}); staying on CpuOnly")
        });
        return VoxCpmHtpBundle::cpu_only();
    }

    let candidates = discover_plugin_candidates(dir, DEFAULT_PLUGIN_BACKENDS);
    if candidates.is_empty() {
        crate::diagnostics::log(|| {
            format!(
                "[voice-hetero] no libvoice_plugin_<backend>.so found in {}; staying on CpuOnly",
                dir.display()
            )
        });
        return VoxCpmHtpBundle::cpu_only();
    }

    let init_perf = config.initial_perf_hint.to_abi();
    let prefix = if is_v2 { "voxcpm2" } else { "voxcpm15" };
    let locdit_b1_id = format!("{prefix}.locdit.b1");

    struct CommittedPlugin {
        lib: Arc<AccelPluginLibrary>,
        loc_dit_b1_handle: AccelSubgraphHandle,
        ep: ExecutionProfile,
        backend_cache_dir: std::path::PathBuf,
        manifest_subgraphs: Option<Vec<String>>,
        manifest_lm_max_seq: Option<usize>,
    }

    // Candidate discovery loop: try plugins in priority order and commit ONLY after BOTH
    // `voice_accel_probe_v3` AND required `locdit.b1` `voice_accel_open_v3` succeed.
    let mut committed: Option<CommittedPlugin> = None;

    for (backend_id, so_path) in candidates {
        let staged_gen_dir: Option<&std::path::PathBuf> =
            if let Some(staged) = android_staged_backends {
                match staged.iter().find(|(b, _)| b == &backend_id) {
                    Some((_, gdir)) => Some(gdir),
                    None => continue,
                }
            } else {
                None
            };

        let requested_tag: Option<&str> = match profile.npu.auth_policy.authorize_backend(
            &backend_id,
            profile.npu.fast_rpc_accessible,
            None,
        ) {
            Ok(tag) => tag,
            Err(reason) => {
                crate::diagnostics::log(|| {
                    format!(
                        "[voice-hetero] skipping candidate plugin `{backend_id}` before dlopen ({reason})"
                    )
                });
                continue;
            }
        };

        let lib = match AccelPluginLibrary::load_plugin_file(
            &so_path,
            dir,
            Some(&backend_id),
            requested_tag,
        ) {
            Ok(lib) => Arc::new(lib),
            Err(err) => {
                crate::diagnostics::log(|| {
                    format!(
                        "[voice-hetero] candidate plugin `{backend_id}` probe failed ({err}); trying next"
                    )
                });
                continue;
            }
        };

        let (ep, reason) = select_execution_profile(
            profile.npu,
            Ok((lib.info().backend_id.as_str(), lib.info().target_tag.as_str())),
            true,
            false,
        );
        if !ep.offloads_loc_dit() {
            crate::diagnostics::log(|| {
                format!(
                    "[voice-hetero] profile selection declined `{backend_id}` ({reason}); trying next"
                )
            });
            continue;
        }

        // Android staged discovery passes the per-backend immutable generation directory (`gen_dir`);
        // explicit CLI (`--plugin-dir`) passes the unique bundle directory (`config.graph_dir` or
        // `plugin_dir` by default, NEVER CPU `repack_dir`), failing closed if `graph_dir` is empty.
        let backend_cache_dir = if let Some(gdir) = staged_gen_dir {
            gdir.clone()
        } else {
            let _ = cache_dir;
            match config.graph_dir.as_deref() {
                Some(p) if p.as_os_str().is_empty() => {
                    crate::diagnostics::log(|| {
                        "[voice-hetero] empty explicit graph_dir rejected; staying on CpuOnly"
                            .into()
                    });
                    return VoxCpmHtpBundle::cpu_only();
                }
                Some(p) => p.to_path_buf(),
                None => dir.to_path_buf(),
            }
        };

        // Single authoritative manifest inspection scoped strictly to `backend_cache_dir`.
        // If a valid manifest is present and omits required `locdit.b1`, skip this candidate
        // cleanly BEFORE calling `voice_accel_open_v3`.
        let manifest_meta = read_catalog(&backend_cache_dir, &mut catalog);
        let manifest_lm_max_seq = manifest_meta.as_ref().and_then(|m| m.lm_max_seq);
        let manifest_subgraphs = manifest_meta.map(|m| m.subgraphs);
        catalog.publish();
        if let Some(ref declared) = manifest_subgraphs {
            if !declared.iter().any(|s| s == &locdit_b1_id) {
                crate::diagnostics::log(|| {
                    format!(
                        "[voice-hetero] candidate `{backend_id}` manifest in {} does not declare required `{locdit_b1_id}`; trying next",
                        backend_cache_dir.display()
                    )
                });
                continue;
            }
        }

        let _phase = enter(Phase::OpenDit);
        let result = AccelSubgraphHandle::open_with_perf(
            Arc::clone(&lib),
            dir,
            &backend_cache_dir,
            model_fp,
            &locdit_b1_id,
            init_perf,
        );
        catalog.opened(Op::Dit, result.is_ok(), lib.info().backend_id == "qnn");
        match result {
            Ok(handle) => {
                committed = Some(CommittedPlugin {
                    lib,
                    loc_dit_b1_handle: handle,
                    ep,
                    backend_cache_dir,
                    manifest_subgraphs,
                    manifest_lm_max_seq,
                });
                break;
            }
            Err(err) => {
                crate::diagnostics::log(|| {
                    format!(
                        "[voice-hetero] candidate `{backend_id}` failed to open required `{locdit_b1_id}` ({err}); trying next"
                    )
                });
            }
        }
    }

    let Some(CommittedPlugin {
        lib,
        loc_dit_b1_handle,
        ep,
        backend_cache_dir,
        manifest_subgraphs,
        manifest_lm_max_seq,
    }) = committed
    else {
        return VoxCpmHtpBundle { catalog, ..Default::default() };
    };

    let health = Arc::new(AccelBackendHealth::new());
    let catalog = std::cell::RefCell::new(catalog);
    let open = |subgraph_id: &str| {
        let op = Op::find(subgraph_id);
        let _phase = op.map(|op| enter(op.phase()));
        let result = AccelSubgraphHandle::open_with_perf(
            Arc::clone(&lib),
            dir,
            &backend_cache_dir,
            model_fp,
            subgraph_id,
            init_perf,
        );
        if let Some(op) = op {
            catalog.borrow_mut().opened(op, result.is_ok(), lib.info().backend_id == "qnn");
        }
        result
    };
    let open_optional = |enabled: bool, subgraph_id: &str, fallback_note: &str| {
        if !enabled {
            return None;
        }
        match open(subgraph_id) {
            Ok(handle) => Some(handle),
            Err(err) => {
                crate::diagnostics::log(|| {
                    format!(
                        "[voice-hetero] optional subgraph `{subgraph_id}` unavailable ({err}); {fallback_note}"
                    )
                });
                None
            }
        }
    };

    let loc_dit_b1: Arc<dyn PatchDiffusionSolver> = Arc::new(PluginLocDiTSolver::with_options(
        loc_dit_b1_handle,
        model_fp,
        1,
        dit_mean_mode,
        Arc::clone(&health),
    ));

    // Reuse the authoritative manifest read for `backend_cache_dir` from candidate selection.
    let has_onnx_graphs_on_disk = bundle_has_graph_file(&backend_cache_dir, &locdit_b1_id);
    let in_bundle = |sg_id: &str| -> bool {
        if let Some(ref declared) = manifest_subgraphs {
            declared.iter().any(|s| s == sg_id)
        } else {
            bundle_has_graph_file(&backend_cache_dir, sg_id)
        }
    };
    let in_bundle_or_unmanaged = |sg_id: &str| -> bool {
        if let Some(ref declared) = manifest_subgraphs {
            declared.iter().any(|s| s == sg_id)
        } else if has_onnx_graphs_on_disk {
            bundle_has_graph_file(&backend_cache_dir, sg_id)
        } else {
            // Non-ONNX backend or mock plugin without manifest/ONNX files: let explicit policy probe plugin.
            true
        }
    };

    let locdit_b4_id = format!("{prefix}.locdit.b4");
    let locenc_b1_id = format!("{prefix}.locenc.b1");
    let locenc_b4_id = format!("{prefix}.locenc.b4");

    let hal_allows_w4a16 = if lib.info().backend_id == "qnn" {
        profile
            .npu
            .hexagon_capabilities()
            .is_some_and(|c| c.native_w4a16)
    } else {
        true
    };
    let native_w4a16 = lib.info().supports_native_w4a16() && hal_allows_w4a16;
    let plugin_supports_b4 = lib.info().max_batch >= 4;

    let try_open_loc_enc_b1 = |enabled: bool| -> Option<Arc<dyn PatchEncoder>> {
        open_optional(enabled, &locenc_b1_id, "LocEnc stays on CPU").map(|h| {
            Arc::new(PluginPatchEncoder::with_max_batch_and_health(
                h,
                model_fp,
                1,
                Arc::clone(&health),
            )) as Arc<dyn PatchEncoder>
        })
    };
    type Batch4Handles = (
        Option<Arc<dyn PatchDiffusionSolver>>,
        Option<Arc<dyn PatchEncoder>>,
    );
    let try_open_b4 = |want_dit_b4: bool, want_enc_b4: bool, has_enc_b1: bool| -> Batch4Handles {
        if !plugin_supports_b4 {
            if want_dit_b4 || want_enc_b4 {
                crate::diagnostics::log(|| {
                    format!(
                        "[voice-hetero] plugin `{}` reports max_batch={} (< 4); skipping B=4 subgraphs",
                        lib.info().backend_name,
                        lib.info().max_batch
                    )
                });
            }
            return (None, None);
        }
        let dit_b4 = open_optional(want_dit_b4, &locdit_b4_id, "B=4 will loop B=1").map(|h| {
            Arc::new(PluginLocDiTSolver::with_options(
                h,
                model_fp,
                4,
                dit_mean_mode,
                Arc::clone(&health),
            )) as Arc<dyn PatchDiffusionSolver>
        });
        // Iron law: `locenc.b4` requires BOTH `locdit.b4` AND `locenc.b1`.
        let enc_b4 = open_optional(
            want_enc_b4 && dit_b4.is_some() && has_enc_b1,
            &locenc_b4_id,
            "B=4 LocEnc will fall back",
        )
        .map(|h| {
            Arc::new(PluginPatchEncoder::with_max_batch_and_health(
                h,
                model_fp,
                4,
                Arc::clone(&health),
            )) as Arc<dyn PatchEncoder>
        });
        (dit_b4, enc_b4)
    };
    let try_open_full_lm = |base_ep: ExecutionProfile| {
        let shards = open("voxcpm2.base_lm.p0").and_then(|p0| {
            open("voxcpm2.base_lm.p1")
                .and_then(|p1| open("voxcpm2.res_lm").map(|res| (p0, p1, res)))
        });
        match shards {
            Ok((p0, p1, res)) => {
                let target = base_ep.target().expect("committed HybridAccel has target");
                let lm_max_seq = manifest_lm_max_seq.unwrap_or(PluginLmBackbone::STATIC_MAX_SEQ);
                crate::diagnostics::log(|| {
                    format!(
                    "[voice-hetero] Full-Accel VoxCPM2 active on {target} (base_lm.p0 + base_lm.p1 + res_lm + locdit.b1 + locenc.b1, kv_max_seq={lm_max_seq})"
                )
                });
                let lm =
                    PluginLmBackbone::with_max_seq(p0, p1, res, lm_max_seq, Arc::clone(&health));
                (ExecutionProfile::FullAccel(target), Some(lm))
            }
            Err(first_err) => {
                crate::diagnostics::log(|| {
                    format!(
                    "[voice-hetero] optional Full-Accel LM shards unavailable ({first_err}); staying on {base_ep}"
                )
                });
                (base_ep, None)
            }
        }
    };

    // Both Auto and explicit FullAccel must agree on the complete usable graph set.
    let finish_full = |ep, enc_b1: Option<Arc<dyn PatchEncoder>>, lm: Option<PluginLmBackbone>| {
        let ready = plugin_supports_b4
            && [
                "voxcpm2.base_lm.p0.b4",
                "voxcpm2.base_lm.p1.b4",
                "voxcpm2.res_lm.b4",
                &locdit_b4_id,
                &locenc_b4_id,
            ]
            .iter()
            .all(|id| in_bundle(id))
            && lm.as_ref().is_some_and(PluginLmBackbone::batch4_ready);
        let (dit_b4, enc_b4) = try_open_b4(ready, ready, enc_b1.is_some());
        let lm = lm.map(|lm| Arc::new(lm) as Arc<dyn LmBackboneAccel>);
        (ep, dit_b4, enc_b1, enc_b4, lm)
    };
    let (ep, loc_dit_b4, loc_enc_b1, loc_enc_b4, lm_backbone) = match config.policy {
        AccelPolicy::CpuOnly => unreachable!("CpuOnly returned early"),
        AccelPolicy::Auto => {
            let has_enc_b1_in_bundle = in_bundle(&locenc_b1_id);
            let loc_enc_b1 = try_open_loc_enc_b1(has_enc_b1_in_bundle);

            let has_all_lm = is_v2
                && native_w4a16
                && loc_enc_b1.is_some()
                && in_bundle("voxcpm2.base_lm.p0")
                && in_bundle("voxcpm2.base_lm.p1")
                && in_bundle("voxcpm2.res_lm");
            let (ep_after_lm, lm_backbone) = if has_all_lm {
                try_open_full_lm(ep)
            } else {
                (ep, None)
            };

            if lm_backbone.is_some() {
                finish_full(ep_after_lm, loc_enc_b1, lm_backbone)
            } else {
                // FullAccel not selected or failed -> fall back to Hybrid B4 if present in bundle, else Hybrid B1.
                let has_b4 = is_v2 && in_bundle(&locdit_b4_id);
                let has_enc_b4 = is_v2 && in_bundle(&locenc_b4_id);
                let (dit_b4, enc_b4) = try_open_b4(has_b4, has_enc_b4, loc_enc_b1.is_some());
                (ep_after_lm, dit_b4, loc_enc_b1, enc_b4, None)
            }
        }
        AccelPolicy::Hybrid {
            prefer_batch4,
            offload_locenc,
        } => {
            let loc_enc_b1 =
                try_open_loc_enc_b1(offload_locenc && in_bundle_or_unmanaged(&locenc_b1_id));
            let want_dit_b4 = is_v2 && prefer_batch4 && in_bundle_or_unmanaged(&locdit_b4_id);
            let want_enc_b4 =
                is_v2 && prefer_batch4 && offload_locenc && in_bundle_or_unmanaged(&locenc_b4_id);
            let (dit_b4, enc_b4) = try_open_b4(want_dit_b4, want_enc_b4, loc_enc_b1.is_some());
            (ep, dit_b4, loc_enc_b1, enc_b4, None)
        }
        AccelPolicy::FullAccel => {
            let loc_enc_b1 = try_open_loc_enc_b1(in_bundle_or_unmanaged(&locenc_b1_id));
            let lm_available = is_v2
                && native_w4a16
                && loc_enc_b1.is_some()
                && in_bundle_or_unmanaged("voxcpm2.base_lm.p0")
                && in_bundle_or_unmanaged("voxcpm2.base_lm.p1")
                && in_bundle_or_unmanaged("voxcpm2.res_lm");
            let (ep_after_lm, lm_backbone) = if lm_available {
                try_open_full_lm(ep)
            } else {
                (ep, None)
            };
            finish_full(ep_after_lm, loc_enc_b1, lm_backbone)
        }
    };

    VoxCpmHtpBundle {
        catalog: catalog.into_inner(),
        profile: ep,
        loc_dit_b1: Some(loc_dit_b1),
        loc_dit_b4,
        loc_enc_b1,
        loc_enc_b4,
        lm_backbone,
        health,
    }
}

/// Backward-compatible wrapper around [`resolve_voxcpm_accel_bundle`] for explicit `plugin_dir`
/// CLI/benchmark callers.
pub fn resolve_voxcpm_htp_bundle(
    profile: &DeviceProfile,
    cache_dir: &Path,
    model_fp: [u8; 16],
    is_v2: bool,
    dit_mean_mode: bool,
    config: &AccelOffloadConfig,
) -> VoxCpmHtpBundle {
    resolve_voxcpm_accel_bundle(
        profile,
        cache_dir,
        model_fp,
        is_v2,
        dit_mean_mode,
        config,
        None,
    )
}

