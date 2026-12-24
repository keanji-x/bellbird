//! VoxCPM-specific accelerator subgraph traits, adapters, and bundle resolver built on top
//! of `voice_runtime::accel`.

use std::sync::Arc;

use voice_contract::{CancelToken, TtsError};
use voice_hal::ClusterThreadPool;
use voice_runtime::accel::{AccelBackendHealth, ExecutionProfile, PerfHint};
use voice_runtime::observation::{Catalog, Op};

pub(crate) const VOXCPM2_OBSERVATION_OPS: &[(Op, &str)] = &[
    (Op::P0, "voxcpm2.base_lm.p0"),
    (Op::P1, "voxcpm2.base_lm.p1"),
    (Op::Res, "voxcpm2.res_lm"),
    (Op::Dit, "voxcpm2.locdit.b1"),
    (Op::Enc, "voxcpm2.locenc.b1"),
];

mod plugin;
#[cfg(test)]
mod tests;

pub(crate) use plugin::resolve_voxcpm_accel_bundle_with_publish;
pub use plugin::{
    resolve_voxcpm_accel_bundle, resolve_voxcpm_htp_bundle, PluginLmBackbone, PluginLocDiTSolver,
    PluginPatchEncoder,
};

/// Complete intent-level input for solving `batch_size` acoustic patches `[B, P, D]`.
pub struct PatchSolveInput<'a> {
    pub batch_size: usize,
    pub patch_size: usize,
    pub feat_dim: usize,
    /// Conditioning vector `[B, mu_dim]` (`mu_dim = dit_h` for VoxCPM 1.5, `2 * dit_h` for VoxCPM2).
    pub mu: &'a [f32],
    /// Previous patch conditioning `[B, P, D]`.
    pub prefix_cond: &'a [f32],
    /// Deterministic Gaussian initial noise `[B, P, D]` generated on host from seed.
    pub init_noise: &'a [f32],
    /// Number of Euler/CFM diffusion steps (e.g. 6, or 1–2 for distilled models).
    pub steps: usize,
    pub cfg_scale: f32,
    pub use_cfg_zero_star: bool,
    pub perf_hint: PerfHint,
}

/// Coarse-grained static diffusion solver trait (symmetric with `StreamingDecoder`).
pub trait PatchDiffusionSolver: Send + Sync {
    fn backend_name(&self) -> &str;
    fn supported_batches(&self) -> &[usize];
    fn solve_patches(
        &self,
        input: &PatchSolveInput<'_>,
        out_patches: &mut [f32],
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;
}

/// Validate input shapes/cancellation, invoke `solver.solve_patches`, and verify finite outputs.
pub fn solve_patches_checked(
    solver: &dyn PatchDiffusionSolver,
    input: &PatchSolveInput<'_>,
    out_patches: &mut [f32],
    pool: &ClusterThreadPool,
    cancel: &CancelToken,
) -> Result<(), TtsError> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    validate_patch_solve_io(solver.supported_batches(), input, out_patches)?;
    solver.solve_patches(input, out_patches, pool, cancel)?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if !out_patches.iter().all(|v| v.is_finite()) {
        return Err(TtsError::Internal(format!(
            "LocDiT solver `{}` produced non-finite output",
            solver.backend_name()
        )));
    }
    Ok(())
}

pub(super) fn validate_patch_solve_io(
    supported_batches: &[usize],
    input: &PatchSolveInput<'_>,
    out_patches: &[f32],
) -> Result<usize, TtsError> {
    if input.batch_size == 0 || !supported_batches.contains(&input.batch_size) {
        return Err(TtsError::InvalidArgument(format!(
            "unsupported LocDiT batch_size={} (supported={supported_batches:?})",
            input.batch_size
        )));
    }
    if input.steps == 0 || input.steps > crate::MAX_DIFFUSION_STEPS {
        return Err(TtsError::InvalidArgument(format!(
            "LocDiT steps={} must be in 1..={}",
            input.steps,
            crate::MAX_DIFFUSION_STEPS
        )));
    }
    if input.patch_size == 0 || input.feat_dim == 0 {
        return Err(TtsError::InvalidArgument(
            "LocDiT patch_size and feat_dim must be >= 1".into(),
        ));
    }
    if !input.cfg_scale.is_finite() {
        return Err(TtsError::InvalidArgument(
            "LocDiT cfg_scale must be finite".into(),
        ));
    }
    let expected_pd = input
        .batch_size
        .checked_mul(input.patch_size)
        .and_then(|v| v.checked_mul(input.feat_dim))
        .ok_or_else(|| TtsError::InvalidArgument("LocDiT tensor size overflow".into()))?;
    if input.prefix_cond.len() != expected_pd {
        return Err(TtsError::InvalidArgument(format!(
            "LocDiT prefix_cond len {} != expected {expected_pd}",
            input.prefix_cond.len()
        )));
    }
    if input.init_noise.len() != expected_pd {
        return Err(TtsError::InvalidArgument(format!(
            "LocDiT init_noise len {} != expected {expected_pd}",
            input.init_noise.len()
        )));
    }
    if out_patches.len() != expected_pd {
        return Err(TtsError::InvalidArgument(format!(
            "LocDiT out_patches len {} != expected {expected_pd}",
            out_patches.len()
        )));
    }
    if input.mu.is_empty() || !input.mu.len().is_multiple_of(input.batch_size) {
        return Err(TtsError::InvalidArgument(format!(
            "LocDiT mu len {} is not a positive multiple of batch_size {}",
            input.mu.len(),
            input.batch_size
        )));
    }
    Ok(input.mu.len() / input.batch_size)
}

/// Complete intent-level input for encoding `batch_size` acoustic patches `[B, P, D]`
/// into LM-space conditioning embeddings `[B, H_lm]` (`feat_encoder` + `enc_to_lm_proj`).
pub struct PatchEncodeInput<'a> {
    pub batch_size: usize,
    pub patch_size: usize,
    pub feat_dim: usize,
    /// Acoustic latent patches `[B, P, D]` in row-major `[b, p, d]` layout.
    pub patch_feat: &'a [f32],
    pub perf_hint: PerfHint,
}

/// Coarse-grained static patch encoder trait (`feat_encoder` + `enc_to_lm_proj`),
/// symmetric with `PatchDiffusionSolver`.
pub trait PatchEncoder: Send + Sync {
    fn backend_name(&self) -> &str;
    fn max_batch(&self) -> usize;
    fn encode_patches(
        &self,
        input: &PatchEncodeInput<'_>,
        out_lm_embed: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;
}

/// Validate input/output lengths and cancellation, invoke `encoder.encode_patches`,
/// and reject any non-finite outputs.
pub fn encode_patches_checked(
    encoder: &dyn PatchEncoder,
    input: &PatchEncodeInput<'_>,
    out_lm_embed: &mut [f32],
    cancel: &CancelToken,
) -> Result<(), TtsError> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    validate_patch_encode_io(encoder.max_batch(), input, out_lm_embed)?;
    encoder.encode_patches(input, out_lm_embed, cancel)?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if !out_lm_embed.iter().all(|v| v.is_finite()) {
        return Err(TtsError::Internal(format!(
            "LocEnc encoder `{}` produced non-finite output",
            encoder.backend_name()
        )));
    }
    Ok(())
}

pub(super) fn validate_patch_encode_io(
    max_batch: usize,
    input: &PatchEncodeInput<'_>,
    out_lm_embed: &[f32],
) -> Result<usize, TtsError> {
    if input.batch_size == 0 || input.batch_size > max_batch {
        return Err(TtsError::InvalidArgument(format!(
            "unsupported LocEnc batch_size={} (max_batch={max_batch})",
            input.batch_size
        )));
    }
    if input.patch_size == 0 || input.feat_dim == 0 {
        return Err(TtsError::InvalidArgument(
            "LocEnc patch_size and feat_dim must be >= 1".into(),
        ));
    }
    let expected_in = input
        .batch_size
        .checked_mul(input.patch_size)
        .and_then(|v| v.checked_mul(input.feat_dim))
        .ok_or_else(|| TtsError::InvalidArgument("LocEnc input tensor size overflow".into()))?;
    if input.patch_feat.len() != expected_in {
        return Err(TtsError::InvalidArgument(format!(
            "LocEnc patch_feat len {} != expected {expected_in}",
            input.patch_feat.len()
        )));
    }
    if out_lm_embed.is_empty() || !out_lm_embed.len().is_multiple_of(input.batch_size) {
        return Err(TtsError::InvalidArgument(format!(
            "LocEnc out_lm_embed len {} is not a positive multiple of batch_size {}",
            out_lm_embed.len(),
            input.batch_size
        )));
    }
    Ok(out_lm_embed.len() / input.batch_size)
}

/// Borrowed input bundle for [`LmBackboneSession::decode_lanes`].
pub struct LmDecodeLanes<'a> {
    pub ids: &'a [usize],
    pub positions: &'a [usize; 4],
    pub x: &'a [f32],
    pub rope: Option<(&'a [f32], &'a [f32])>,
    pub hint: PerfHint,
}

/// Exclusive per-utterance session over a stateful static-KV LM accelerator.
///
/// Holding `&mut dyn LmBackboneSession` statically guarantees no other stream can reset or
/// overwrite the accelerator's persistent KV cache until the utterance ends or cancels.
pub trait LmBackboneSession {
    fn save_prefill_lane(
        &mut self,
        _lane: usize,
        _len: usize,
        _cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        Err(TtsError::InvalidArgument(
            "LM batch prefill unsupported".into(),
        ))
    }

    fn decode_lanes(
        &mut self,
        _req: &LmDecodeLanes<'_>,
        _out: &mut [f32],
        _cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        Err(TtsError::InvalidArgument(
            "LM batch decode unsupported".into(),
        ))
    }

    fn max_seq(&self) -> usize;

    /// Returns true if the accelerator's persistent KV buffer already holds the verified
    /// prefix `(prefix_hash, prefix_len)` at positions `0..prefix_len`.
    fn has_cached_prefix(&self, _prefix_hash: u64, _prefix_len: usize) -> bool {
        false
    }

    /// Record that positions `0..prefix_len` of the persistent KV buffer now hold the
    /// verified prefix `prefix_hash` for both `base_lm` and `res_lm`.
    fn mark_prefix_cached(&mut self, _prefix_hash: u64, _prefix_len: usize) {}

    /// Invalidate any recorded persistent KV prefix snapshot.
    fn clear_cached_prefix(&mut self) {}

    /// Public trait contract stays flat for `voice-cli` compatibility.
    #[allow(clippy::too_many_arguments)]
    fn step_base(
        &mut self,
        x_in: &[f32],
        pos: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;

    fn step_res(
        &mut self,
        x_in: &[f32],
        pos: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;

    /// Chunked causal prefill for `base_lm` (`seq_len` tokens starting at `start_pos`).
    /// Default implementation loops `step_base`; HTP implementations submit 16-token chunks.
    /// Public trait contract stays flat for `voice-cli` compatibility.
    #[allow(clippy::too_many_arguments)]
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
            Some(end) if end <= self.max_seq() => {}
            _ => {
                return Err(TtsError::InvalidArgument(format!(
                    "prefill_base range [{start_pos}..+{seq_len}) exceeds max_seq={}",
                    self.max_seq()
                )));
            }
        }
        if x_in.is_empty() || !x_in.len().is_multiple_of(seq_len) || x_out.len() != x_in.len() {
            return Err(TtsError::InvalidArgument(format!(
                "prefill_base slice length mismatch: seq_len={seq_len}, x_in={}, x_out={}",
                x_in.len(),
                x_out.len()
            )));
        }
        if cos_t.is_empty() || !cos_t.len().is_multiple_of(seq_len) || sin_t.len() != cos_t.len() {
            return Err(TtsError::InvalidArgument(format!(
                "prefill_base RoPE slice mismatch: seq_len={seq_len}, cos={}, sin={}",
                cos_t.len(),
                sin_t.len()
            )));
        }
        let h = x_in.len() / seq_len;
        let hd = cos_t.len() / seq_len;
        for q in 0..seq_len {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            self.step_base(
                &x_in[q * h..(q + 1) * h],
                start_pos + q,
                &cos_t[q * hd..(q + 1) * hd],
                &sin_t[q * hd..(q + 1) * hd],
                perf_hint,
                &mut x_out[q * h..(q + 1) * h],
                cancel,
            )?;
        }
        Ok(())
    }

    /// Chunked causal prefill for `residual_lm` (`seq_len` tokens starting at `start_pos`).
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
            Some(end) if end <= self.max_seq() => {}
            _ => {
                return Err(TtsError::InvalidArgument(format!(
                    "prefill_res range [{start_pos}..+{seq_len}) exceeds max_seq={}",
                    self.max_seq()
                )));
            }
        }
        if x_in.is_empty() || !x_in.len().is_multiple_of(seq_len) || x_out.len() != x_in.len() {
            return Err(TtsError::InvalidArgument(format!(
                "prefill_res slice length mismatch: seq_len={seq_len}, x_in={}, x_out={}",
                x_in.len(),
                x_out.len()
            )));
        }
        let h = x_in.len() / seq_len;
        for q in 0..seq_len {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            self.step_res(
                &x_in[q * h..(q + 1) * h],
                start_pos + q,
                perf_hint,
                &mut x_out[q * h..(q + 1) * h],
                cancel,
            )?;
        }
        Ok(())
    }
}

/// Coarse-grained static-KV autoregressive LM accelerator (`base_lm` 28L + `residual_lm` 8L).
///
/// The accelerator owns persistent KV buffers internally (reset automatically at `pos == 0`),
/// keeping cross-FFI I/O to 8 KB hidden vectors per step. Callers must acquire an exclusive
/// utterance-scoped [`LmBackboneSession`] before invoking `step_base` / `step_res`.
pub trait LmBackboneAccel: Send + Sync {
    fn backend_name(&self) -> &str;
    fn max_seq(&self) -> usize;
    fn acquire_session<'a>(
        &'a self,
        cancel: &CancelToken,
    ) -> Result<Box<dyn LmBackboneSession + 'a>, TtsError>;
}

/// Stable, path-free failure reason for slim bundles. ABI v3 only provides a
/// string for vendor details. Unknown errors must not be blamed on RPC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpenFailure {
    NotAuthorized,
    WrongTarget,
    MissingRuntime,
    InvalidGraphs,
    DriverConfig,
    Resources,
    DanglingGroup,
    Other,
}

impl OpenFailure {
    pub(crate) fn classify(msg: &str) -> Self {
        let msg = msg.to_ascii_lowercase();
        let has = |terms: &[&str]| terms.iter().any(|term| msg.contains(term));
        if msg.contains("shared ep context group is dangling") {
            Self::DanglingGroup
        } else if has(&["out of memory", "bad_alloc", "cannot allocate", "resource exhausted"]) {
            Self::Resources
        } else if has(&["invalid_config", "invalid config", "unsupported configuration"]) {
            Self::DriverConfig
        } else if has(&["missing lib", "dlopen failed", "cannot open shared object"]) {
            Self::MissingRuntime
        } else if has(&["target_tag", "target tag", "unsupported hexagon", "arch mismatch"]) {
            Self::WrongTarget
        } else if has(&["manifest", "fingerprint", "missing graph", "hash mismatch"]) {
            Self::InvalidGraphs
        } else {
            Self::Other
        }
    }

    pub(crate) fn guidance(self) -> &'static str {
        match self {
            Self::NotAuthorized => "accelerator denied by device policy",
            Self::WrongTarget => "incompatible accelerator target; select a matching model",
            Self::MissingRuntime => "accelerator plugin or runtime library missing",
            Self::InvalidGraphs => "required graphs missing or invalid; reload a compatible model",
            Self::DriverConfig => "driver rejected the session configuration",
            Self::Resources => "accelerator resources exhausted; free memory and reload",
            Self::DanglingGroup => "shared context did not close; restart the engine process or select a compatible model",
            Self::Other => "accelerator unavailable; reload or select a compatible model",
        }
    }
}

/// Resolved bundle of optional HTP subgraph handles for VoxCPM (`LocDiT` + optional `LocEnc`,
/// `B=1` + optional `B=4`, plus optional Full-NPU `base_lm`/`res_lm` on native-W4A16 Hexagon),
/// governed by the strictly closed `ExecutionProfile`.
#[derive(Default)]
pub struct VoxCpmHtpBundle {
    pub(crate) catalog: Catalog,
    pub(crate) open_failure: Option<OpenFailure>,
    pub profile: ExecutionProfile,
    pub loc_dit_b1: Option<Arc<dyn PatchDiffusionSolver>>,
    pub loc_dit_b4: Option<Arc<dyn PatchDiffusionSolver>>,
    pub loc_enc_b1: Option<Arc<dyn PatchEncoder>>,
    pub loc_enc_b4: Option<Arc<dyn PatchEncoder>>,
    pub lm_backbone: Option<Arc<dyn LmBackboneAccel>>,
    pub health: Arc<AccelBackendHealth>,
}

impl VoxCpmHtpBundle {
    pub(crate) fn require_full_npu(&self) -> Result<(), TtsError> {
        if self.profile.offloads_lm()
            && self.lm_backbone.is_some()
            && self.loc_enc_b1.is_some()
            && self.loc_dit_b1.is_some()
        {
            return Ok(());
        }
        let reason = self.open_failure.unwrap_or(OpenFailure::InvalidGraphs);
        Err(TtsError::InvalidModel(format!(
            "NPU-only slim VoxCPM2 bundle requires Full-NPU acceleration (CPU fallback weights omitted): {}",
            reason.guidance()
        )))
    }

    pub fn cpu_only() -> Self {
        Self::default()
    }
}
