//! Coarse-grained static diffusion/encoder/LM subgraph abstractions and closed heterogeneous
//! execution profiles (`ExecutionProfile`).
//!
//! Design principles (see `docs/HETEROGENEOUS_ARCHITECTURE.md`):
//! - Closed `ExecutionProfile` enum (`CpuOnly` | `HybridAccel(AccelTarget)` | `FullAccel(AccelTarget)`) — no open Cartesian matrix.
//! - Intent-level whole-patch solver (`solve_patches`) supporting `batch >= 1` and deterministic
//!   host-generated `init_noise` for bit-exact CPU vs HTP SNR comparisons.
//! - Zero-overhead fallback to `CpuOnly` whenever NPU hardware, plugin `.so`, or cached context
//!   is unavailable.

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use voice_contract::{CancelToken, ThermalLevel, TtsError};
use voice_hal::plugin_abi::AccelPerfHint;
use voice_hal::{ClusterThreadPool, NpuCapability};

mod plugin;
#[cfg(test)]
mod tests;

pub use plugin::{
    parse_android_staged_manifest, read_bundle_manifest_lm_max_seq, read_bundle_manifest_subgraphs,
    resolve_voxcpm_accel_bundle, resolve_voxcpm_htp_bundle, PluginLmBackbone, PluginLocDiTSolver,
    PluginPatchEncoder, ACCEL_STAGED_MANIFEST_FILENAME,
};

/// Compact `Copy` vendor-agnostic accelerator target tag (e.g. `"qnn:v79"`, `"vulkan:adreno"`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct AccelTarget {
    bytes: [u8; 32],
    len: u8,
}

impl AccelTarget {
    /// Construct a validated `AccelTarget` from an ASCII `<backend_id>:<subtag>` tag.
    pub fn from_tag(tag: &str) -> Option<Self> {
        if !voice_hal::plugin_abi::is_valid_target_tag(tag) {
            return None;
        }
        let mut bytes = [0u8; 32];
        let raw = tag.as_bytes();
        bytes[..raw.len()].copy_from_slice(raw);
        Some(Self {
            bytes,
            len: raw.len() as u8,
        })
    }

    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }

    pub fn backend_id(&self) -> &str {
        self.as_str().split(':').next().unwrap_or("")
    }

    pub fn hexagon_arch(&self) -> Option<u16> {
        voice_hal::plugin_abi::parse_qnn_target_arch(self.as_str())
    }
}

impl fmt::Debug for AccelTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Display for AccelTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Closed vendor-agnostic execution profile: only validated runtime combinations are representable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionProfile {
    /// 100% built-in CPU KleidiAI (+ optional INT8 vocoder) fallback.
    #[default]
    CpuOnly,
    /// Heterogeneous profile: CPU (LM + AudioVAE) + external accelerator (`LocDiT` + optional `LocEnc`).
    HybridAccel(AccelTarget),
    /// Full-accelerator profile: external accelerator runs `base_lm` + `res_lm` + `LocDiT` + `LocEnc`;
    /// CPU runs only scalar glue + single-core INT8 AudioVAE.
    FullAccel(AccelTarget),
}

impl ExecutionProfile {
    /// Returns true when `LocDiT` (`feat_decoder.*`) is offloaded to an external accelerator,
    /// enabling single-owner weight residency (CPU skips binding `feat_decoder.*`).
    pub const fn offloads_loc_dit(&self) -> bool {
        matches!(self, Self::HybridAccel(_) | Self::FullAccel(_))
    }

    /// Returns true when `base_lm` and `residual_lm` are offloaded to an external accelerator,
    /// enabling single-owner weight residency (CPU skips binding `base_lm.*` & `residual_lm.*`).
    pub const fn offloads_lm(&self) -> bool {
        matches!(self, Self::FullAccel(_))
    }

    /// Return the active accelerator target when offloaded.
    pub const fn target(&self) -> Option<AccelTarget> {
        match *self {
            Self::CpuOnly => None,
            Self::HybridAccel(t) | Self::FullAccel(t) => Some(t),
        }
    }
}

impl fmt::Display for ExecutionProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CpuOnly => f.write_str("CpuOnly"),
            Self::HybridAccel(t) => write!(f, "HybridAccel({t})"),
            Self::FullAccel(t) => write!(f, "FullAccel({t})"),
        }
    }
}

/// Performance hint passed down to the accelerator plugin per patch solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PerfHint {
    Burst,
    #[default]
    Sustained,
    Balanced,
    Eco,
}

impl PerfHint {
    pub const fn to_abi(self) -> AccelPerfHint {
        match self {
            Self::Burst => AccelPerfHint::Burst,
            Self::Sustained => AccelPerfHint::Sustained,
            Self::Balanced => AccelPerfHint::Balanced,
            Self::Eco => AccelPerfHint::Eco,
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "burst" => Some(Self::Burst),
            "sustained" => Some(Self::Sustained),
            "balanced" => Some(Self::Balanced),
            "eco" => Some(Self::Eco),
            _ => None,
        }
    }

    pub const fn from_thermal(level: ThermalLevel) -> Self {
        match level {
            ThermalLevel::None => Self::Sustained,
            ThermalLevel::Light => Self::Balanced,
            ThermalLevel::Moderate | ThermalLevel::Severe | ThermalLevel::Critical => Self::Eco,
        }
    }
}

impl fmt::Display for PerfHint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Burst => f.write_str("burst"),
            Self::Sustained => f.write_str("sustained"),
            Self::Balanced => f.write_str("balanced"),
            Self::Eco => f.write_str("eco"),
        }
    }
}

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

fn validate_patch_solve_io(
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
    if input.steps == 0 || input.steps > crate::voxcpm15::MAX_DIFFUSION_STEPS {
        return Err(TtsError::InvalidArgument(format!(
            "LocDiT steps={} must be in 1..={}",
            input.steps,
            crate::voxcpm15::MAX_DIFFUSION_STEPS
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

/// Shared runtime health latch for an accelerator backend.
///
/// Serializes device execution with health/cancellation checks and poisoning so concurrent
/// streams sharing a resident handle never touch a failing device after another stream poisons it,
/// and subsequent synthesis requests transparently recover onto CPU.
#[derive(Debug, Default)]
pub struct AccelBackendHealth {
    poisoned: AtomicBool,
    exec_lock: std::sync::Mutex<()>,
}

impl AccelBackendHealth {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub fn poison(&self) {
        self.poisoned.store(true, Ordering::Release);
    }

    /// Execute a single accelerator call inside the shared serialization boundary so health check,
    /// cancellation check, device invocation, finite-output verification, and failure poisoning
    /// cannot race across concurrent streams.
    pub fn execute_guarded<F>(
        &self,
        stage: &str,
        backend_name: &str,
        cancel: &CancelToken,
        run_and_validate: F,
    ) -> Result<(), TtsError>
    where
        F: FnOnce() -> Result<bool, String>,
    {
        let _guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_poisoned() {
            return Err(TtsError::Internal(format!(
                "{stage} plugin `{backend_name}` disabled after prior backend failure"
            )));
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        match run_and_validate() {
            Ok(true) => {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                Ok(())
            }
            Ok(false) => {
                self.poison();
                Err(TtsError::Internal(format!(
                    "{stage} plugin `{backend_name}` produced non-finite output"
                )))
            }
            Err(e) => {
                self.poison();
                Err(TtsError::Internal(format!(
                    "{stage} plugin `{backend_name}` error: {e}"
                )))
            }
        }
    }

    /// Execute a full guarded step (including post-step state update & finiteness check) inside
    /// the shared serialization lock so any `TtsError::Internal` poisons the backend BEFORE the
    /// lock is released to any waiting concurrent stream.
    pub fn execute_guarded_result<F>(
        &self,
        stage: &str,
        backend_name: &str,
        cancel: &CancelToken,
        step_fn: F,
    ) -> Result<(), TtsError>
    where
        F: FnOnce() -> Result<(), TtsError>,
    {
        let _guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_poisoned() {
            return Err(TtsError::Internal(format!(
                "{stage} plugin `{backend_name}` disabled after prior backend failure"
            )));
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        match step_fn() {
            Ok(()) => {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                Ok(())
            }
            Err(TtsError::Cancelled) => Err(TtsError::Cancelled),
            Err(err) => {
                self.poison();
                Err(err)
            }
        }
    }
}

/// Pure profile selection decision governed by HAL `AccelAuthPolicy` (fail-closed; never
/// upgrades or infers a Qualcomm Hexagon arch from packaged plugin libraries).
///
/// `plugin_probe` carries `Ok((backend_id, target_tag))` from `voice_accel_probe_v3` or `Err(reason)`.
/// Returns `(ExecutionProfile, reason)` where `reason` is `"ok"` on activation or a concise
/// diagnostic fallback reason when staying on `ExecutionProfile::CpuOnly`.
pub fn select_execution_profile(
    hal_npu: NpuCapability,
    plugin_probe: Result<(&str, &str), &str>,
    graph_open_ok: bool,
    backend_poisoned: bool,
) -> (ExecutionProfile, &'static str) {
    if backend_poisoned {
        return (ExecutionProfile::CpuOnly, "backend_poisoned");
    }
    let (p_backend, p_tag) = match plugin_probe {
        Ok((b, t)) => (b, t),
        Err(_) => return (ExecutionProfile::CpuOnly, "plugin_probe_failed"),
    };
    let Some(target) = AccelTarget::from_tag(p_tag) else {
        return (ExecutionProfile::CpuOnly, "plugin_target_invalid");
    };
    if target.backend_id() != p_backend {
        return (ExecutionProfile::CpuOnly, "plugin_backend_tag_mismatch");
    }

    if let Err(reason) =
        hal_npu
            .auth_policy
            .authorize_backend(p_backend, hal_npu.fast_rpc_accessible, Some(p_tag))
    {
        return (ExecutionProfile::CpuOnly, reason);
    }

    if !graph_open_ok {
        return (ExecutionProfile::CpuOnly, "graph_init_failed");
    }
    (ExecutionProfile::HybridAccel(target), "ok")
}

/// Generalized resident recovery helper parameterized by a per-resident poison predicate.
///
/// Fast-path: returns `(current, true)` under a read lock when healthy or recovery is unneeded.
/// Recovery path: acquires the write lock, re-checks `needs_recovery` (so concurrent waiters share
/// a single rebuild), invokes `rebuild` once, swaps the resident, and returns `(fresh, false)`.
pub fn recover_resident_if_needed<T, NeedsRecovery, Rebuild>(
    prepared: &std::sync::RwLock<Arc<T>>,
    needs_recovery: NeedsRecovery,
    rebuild: Rebuild,
) -> Result<(Arc<T>, bool), TtsError>
where
    NeedsRecovery: Fn(&T) -> bool,
    Rebuild: FnOnce(&T) -> Result<T, TtsError>,
{
    let current = Arc::clone(&prepared.read().unwrap_or_else(|e| e.into_inner()));
    if !needs_recovery(&current) {
        return Ok((current, true));
    }
    let mut slot = prepared.write().unwrap_or_else(|e| e.into_inner());
    let mut reused = true;
    if needs_recovery(&slot) {
        let recovered = rebuild(&slot)?;
        *slot = Arc::new(recovered);
        reused = false;
    }
    Ok((Arc::clone(&slot), reused))
}

/// Production resident recovery entry point used on each request when an accelerator backend has
/// been poisoned by a prior runtime fault.
///
/// Fast-path: returns `(current, true)` under a read lock when healthy or already `CpuOnly`.
/// Recovery path: acquires the write lock, double-checks `is_offloaded`, invokes `rebuild_cpu`
/// exactly once to swap the resident onto `CpuOnly`, and returns `(cpu_resident, false)`.
pub fn recover_resident_if_poisoned<T, IsOffloaded, Rebuild>(
    prepared: &std::sync::RwLock<Arc<T>>,
    health: &AccelBackendHealth,
    is_offloaded: IsOffloaded,
    rebuild_cpu: Rebuild,
) -> Result<(Arc<T>, bool), TtsError>
where
    IsOffloaded: Fn(&T) -> bool,
    Rebuild: FnOnce(&T) -> Result<T, TtsError>,
{
    recover_resident_if_needed(
        prepared,
        |cur| health.is_poisoned() && is_offloaded(cur),
        |cur| {
            crate::diagnostics::log(|| {
                "[voice-hetero] accelerator backend poisoned on prior request; recovering resident engine onto CpuOnly"
                    .into()
            });
            rebuild_cpu(cur)
        },
    )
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

fn validate_patch_encode_io(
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

    #[allow(clippy::too_many_arguments)]
    fn decode_lanes(
        &mut self,
        _ids: &[usize],
        _positions: &[usize; 4],
        _x: &[f32],
        _rope: Option<(&[f32], &[f32])>,
        _hint: PerfHint,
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

/// Resolved bundle of optional HTP subgraph handles for VoxCPM (`LocDiT` + optional `LocEnc`,
/// `B=1` + optional `B=4`, plus optional Full-NPU `base_lm`/`res_lm` on native-W4A16 Hexagon),
/// governed by the strictly closed `ExecutionProfile`.
#[derive(Default)]
pub struct VoxCpmHtpBundle {
    pub(crate) catalog: crate::observation::Catalog,
    pub profile: ExecutionProfile,
    pub loc_dit_b1: Option<Arc<dyn PatchDiffusionSolver>>,
    pub loc_dit_b4: Option<Arc<dyn PatchDiffusionSolver>>,
    pub loc_enc_b1: Option<Arc<dyn PatchEncoder>>,
    pub loc_enc_b4: Option<Arc<dyn PatchEncoder>>,
    pub lm_backbone: Option<Arc<dyn LmBackboneAccel>>,
    pub health: Arc<AccelBackendHealth>,
}

impl VoxCpmHtpBundle {
    pub fn cpu_only() -> Self {
        Self::default()
    }
}

/// Typed accelerator offload policy replacing ad-hoc boolean combinations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AccelPolicy {
    /// HAL + staged bundle manifest driven best-effort selection:
    /// FullAccel (`LM + LocDiT B1 + LocEnc B1`) > Hybrid B4 (`LocDiT B4 + LocEnc B4`) >
    /// Hybrid B1 (`LocDiT B1 + optional LocEnc B1`) > `CpuOnly`.
    /// If FullAccel LM open fails, cleanly falls back to Hybrid (B4 if present in bundle, else B1).
    #[default]
    Auto,
    /// Never touch plugins or filesystem; immediately return `VoxCpmHtpBundle::cpu_only()`.
    CpuOnly,
    /// Never load LM shards; open `locdit.b1`, optional `locdit.b4` (if `prefer_batch4`),
    /// optional `locenc.b1` (if `offload_locenc`), and optional `locenc.b4` (if `prefer_batch4
    /// && offload_locenc && locdit.b4 opened && locenc.b1 opened`).
    Hybrid {
        prefer_batch4: bool,
        offload_locenc: bool,
    },
    /// Attempt Full-Accel (`base_lm.p0/p1 + res_lm + locdit.b1 + locenc.b1`, never opening `b4`);
    /// if unavailable or any shard fails, fall back cleanly to Hybrid B1 / CpuOnly.
    FullAccel,
}

impl AccelPolicy {
    pub fn parse(s: &str) -> Result<Self, TtsError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" | "cpu-only" => Ok(Self::CpuOnly),
            "hybrid" | "hybrid-b1" => Ok(Self::Hybrid {
                prefer_batch4: false,
                offload_locenc: true,
            }),
            "hybrid-b4" => Ok(Self::Hybrid {
                prefer_batch4: true,
                offload_locenc: true,
            }),
            "full" | "full-accel" => Ok(Self::FullAccel),
            other => Err(TtsError::InvalidArgument(format!(
                "invalid accel policy `{other}` (expected auto|cpu|hybrid|hybrid-b4|full)"
            ))),
        }
    }
}

impl fmt::Display for AccelPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Auto => f.write_str("auto"),
            Self::CpuOnly => f.write_str("cpu"),
            Self::Hybrid {
                prefer_batch4: false,
                offload_locenc: true,
            } => f.write_str("hybrid"),
            Self::Hybrid {
                prefer_batch4: true,
                offload_locenc: true,
            } => f.write_str("hybrid-b4"),
            Self::Hybrid {
                prefer_batch4: false,
                offload_locenc: false,
            } => f.write_str("hybrid-b1(no-locenc)"),
            Self::Hybrid {
                prefer_batch4: true,
                offload_locenc: false,
            } => f.write_str("hybrid-b4(no-locenc)"),
            Self::FullAccel => f.write_str("full"),
        }
    }
}

/// Explicit configuration for resolving optional external accelerator subgraphs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccelOffloadConfig {
    /// Typed offload policy (`Auto`, `CpuOnly`, `Hybrid`, `FullAccel`).
    pub policy: AccelPolicy,
    /// Directory containing `libvoice_plugin_<backend>.so` (`None` uses Android manifest-gated
    /// sibling auto-discovery in pipelines, or stays `CpuOnly` in standalone resolution).
    pub plugin_dir: Option<PathBuf>,
    /// Optional explicit graph/cache bundle directory for CLI runs.
    /// When `None`, explicit CLI defaults to `plugin_dir` (matching `scripts/contrib-npu-verify.sh`
    /// and `docs/CONTRIBUTING_NPU.md`), while Android staged discovery always uses each backend's
    /// isolated `gen_<16hex>` directory.
    pub graph_dir: Option<PathBuf>,
    /// Initial accelerator performance hint used when opening plugin sessions.
    pub initial_perf_hint: PerfHint,
}

/// Backward-compatible alias for [`AccelOffloadConfig`].
pub type HtpOffloadConfig = AccelOffloadConfig;

impl Default for AccelOffloadConfig {
    fn default() -> Self {
        Self {
            policy: AccelPolicy::Auto,
            plugin_dir: None,
            graph_dir: None,
            initial_perf_hint: PerfHint::Balanced,
        }
    }
}

