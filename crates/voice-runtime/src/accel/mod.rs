//! Model-agnostic subgraph-level accelerator backend (`AccelBackend` / `CompiledSubgraph`),
//! closed heterogeneous execution profiles (`ExecutionProfile`), runtime health/poisoning,
//! and staged bundle manifest discovery.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use voice_contract::{CancelToken, ThermalLevel, TtsError};
use voice_hal::plugin_abi::{
    AccelInfo, AccelPerfHint, AccelPluginLibrary, AccelRunParams, AccelSubgraphHandle, TensorIn,
    TensorOut,
};
use voice_hal::NpuCapability;

pub mod manifest;

pub use manifest::{
    bundle_has_graph_file, parse_android_staged_manifest, read_bundle_manifest_catalog,
    read_bundle_manifest_lm_max_seq, read_bundle_manifest_subgraphs, BundleManifestMeta,
    BundleManifestStatus, ACCEL_STAGED_MANIFEST_FILENAME, MAX_MANIFEST_LM_MAX_SEQ,
    MIN_MANIFEST_LM_MAX_SEQ,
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
    /// Heterogeneous profile: CPU backbone + external accelerator subgraphs.
    HybridAccel(AccelTarget),
    /// Full-accelerator profile: external accelerator runs primary backbone + local subgraphs.
    FullAccel(AccelTarget),
}

impl ExecutionProfile {
    /// Returns true when local diffusion (`LocDiT`) is offloaded to an external accelerator.
    pub const fn offloads_loc_dit(&self) -> bool {
        matches!(self, Self::HybridAccel(_) | Self::FullAccel(_))
    }

    /// Returns true when the autoregressive LM backbone is offloaded to an external accelerator.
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

/// Performance hint passed down to the accelerator plugin per subgraph invocation.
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

/// Typed accelerator offload policy replacing ad-hoc boolean combinations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AccelPolicy {
    /// HAL + staged bundle manifest driven best-effort selection:
    /// FullAccel > Hybrid B4 > Hybrid B1 > CpuOnly.
    #[default]
    Auto,
    /// Never touch plugins or filesystem; immediately stay on `CpuOnly`.
    CpuOnly,
    /// Never load full-LM shards; open hybrid subgraphs according to policy flags.
    Hybrid {
        prefer_batch4: bool,
        offload_locenc: bool,
    },
    /// Attempt Full-Accel; if unavailable or any shard fails, fall back cleanly to Hybrid / CpuOnly.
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
    /// When `None`, explicit CLI defaults to `plugin_dir`, while Android staged discovery always
    /// uses each backend's isolated `gen_<16hex>` directory.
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

/// Model-agnostic handle to a compiled AOT accelerator subgraph (QNN HTP, LiteRT, Vulkan, etc.).
pub trait CompiledSubgraph: Send + Sync {
    fn subgraph_id(&self) -> &str;
    fn backend_name(&self) -> &str;
    fn info(&self) -> &AccelInfo;
    fn health(&self) -> &Arc<AccelBackendHealth>;
    fn run_raw(
        &self,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        params: &AccelRunParams,
    ) -> Result<(), String>;

    /// Invoke `run_raw` inside `self.health().execute_guarded(...)`, pre-filling every output
    /// tensor with `f32::NAN` sentinel and rejecting non-finite outputs.
    fn run_guarded(
        &self,
        stage: &str,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        params: &AccelRunParams,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        self.health()
            .execute_guarded(stage, self.backend_name(), cancel, || {
                for out in outputs.iter_mut() {
                    out.data.fill(f32::NAN);
                }
                self.run_raw(inputs, outputs, params)?;
                Ok(outputs
                    .iter()
                    .all(|out| out.data.iter().all(|v| v.is_finite())))
            })
    }
}

/// Concrete [`CompiledSubgraph`] backed by a `voice_accel_v3` [`AccelSubgraphHandle`].
pub struct PluginCompiledSubgraph {
    subgraph_id: String,
    handle: AccelSubgraphHandle,
    info: AccelInfo,
    health: Arc<AccelBackendHealth>,
}

impl PluginCompiledSubgraph {
    pub fn new(
        subgraph_id: impl Into<String>,
        handle: AccelSubgraphHandle,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        let info = handle.info().clone();
        Self {
            subgraph_id: subgraph_id.into(),
            handle,
            info,
            health,
        }
    }

    pub fn handle(&self) -> &AccelSubgraphHandle {
        &self.handle
    }

    pub fn into_handle(self) -> AccelSubgraphHandle {
        self.handle
    }
}

impl CompiledSubgraph for PluginCompiledSubgraph {
    fn subgraph_id(&self) -> &str {
        &self.subgraph_id
    }

    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn info(&self) -> &AccelInfo {
        &self.info
    }

    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }

    fn run_raw(
        &self,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        params: &AccelRunParams,
    ) -> Result<(), String> {
        self.handle.run(params, inputs, outputs)
    }
}

/// Subgraph-level accelerator backend factory (opens AOT subgraphs sharing one backend health latch).
pub trait AccelBackend: Send + Sync {
    fn backend_id(&self) -> &str;
    fn target(&self) -> AccelTarget;
    fn health(&self) -> &Arc<AccelBackendHealth>;
    fn open_subgraph(
        &self,
        subgraph_id: &str,
        graph_dir: &Path,
        model_fp: [u8; 16],
        initial_perf_hint: PerfHint,
    ) -> Result<Arc<dyn CompiledSubgraph>, TtsError>;
}

/// Concrete [`AccelBackend`] wrapping a lazily loaded ABI v3 [`AccelPluginLibrary`].
pub struct PluginAccelBackend {
    library: Arc<AccelPluginLibrary>,
    runtime_dir: PathBuf,
    target: AccelTarget,
    health: Arc<AccelBackendHealth>,
}

impl PluginAccelBackend {
    /// Resolve a mandatory plugin and graph directory without silent CPU fallback.
    /// Explicit deployments supply both paths. Android discovery is manifest-gated.
    pub fn required(
        npu: &NpuCapability,
        config: &AccelOffloadConfig,
        cache: &Path,
        id: &str,
    ) -> Result<(Self, PathBuf), TtsError> {
        if config.policy == AccelPolicy::CpuOnly {
            return Err(TtsError::InvalidArgument(
                "model requires an accelerator".into(),
            ));
        }
        let auth = |tag| {
            npu.auth_policy
                .authorize_backend(id, npu.fast_rpc_accessible, tag)
                .map_err(|e| TtsError::InvalidModel(format!("HAL denied {id}: {e}")))
        };
        let expected = auth(None)?;
        let (plugin, graphs) = match &config.plugin_dir {
            Some(dir) => (
                dir.clone(),
                config.graph_dir.clone().unwrap_or_else(|| dir.clone()),
            ),
            None => {
                let dir = parse_android_staged_manifest(cache)
                    .and_then(|list| list.into_iter().find(|(name, _)| name == id))
                    .ok_or_else(|| TtsError::InvalidModel(format!("missing staged {id} graphs")))?
                    .1;
                let plugin = voice_hal::plugin_abi::discover_sibling_plugin_dir()
                    .ok_or_else(|| TtsError::InvalidModel("missing sibling plugins".into()))?;
                (plugin, dir)
            }
        };
        let lib =
            AccelPluginLibrary::load_backend(&plugin, id, expected).map_err(TtsError::Internal)?;
        auth(Some(&lib.info().target_tag))?;
        let target = AccelTarget::from_tag(&lib.info().target_tag)
            .ok_or_else(|| TtsError::InvalidModel("invalid accelerator target".into()))?;
        Ok((
            Self::new(
                Arc::new(lib),
                plugin,
                target,
                Arc::new(AccelBackendHealth::new()),
            ),
            graphs,
        ))
    }

    pub fn new(
        library: Arc<AccelPluginLibrary>,
        runtime_dir: PathBuf,
        target: AccelTarget,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        Self {
            library,
            runtime_dir,
            target,
            health,
        }
    }

    pub fn library(&self) -> &Arc<AccelPluginLibrary> {
        &self.library
    }

    pub fn runtime_dir(&self) -> &Path {
        &self.runtime_dir
    }

    pub fn open_plugin_subgraph(
        &self,
        subgraph_id: &str,
        graph_dir: &Path,
        model_fp: [u8; 16],
        initial_perf_hint: PerfHint,
    ) -> Result<PluginCompiledSubgraph, TtsError> {
        let handle = AccelSubgraphHandle::open_with_perf(
            Arc::clone(&self.library),
            &self.runtime_dir,
            graph_dir,
            model_fp,
            subgraph_id,
            initial_perf_hint.to_abi(),
        )
        .map_err(TtsError::Internal)?;
        Ok(PluginCompiledSubgraph::new(
            subgraph_id,
            handle,
            Arc::clone(&self.health),
        ))
    }
}

impl AccelBackend for PluginAccelBackend {
    fn backend_id(&self) -> &str {
        &self.library.info().backend_id
    }

    fn target(&self) -> AccelTarget {
        self.target
    }

    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }

    fn open_subgraph(
        &self,
        subgraph_id: &str,
        graph_dir: &Path,
        model_fp: [u8; 16],
        initial_perf_hint: PerfHint,
    ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
        let sg = self.open_plugin_subgraph(subgraph_id, graph_dir, model_fp, initial_perf_hint)?;
        Ok(Arc::new(sg))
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

#[cfg(test)]
mod tests {
    use super::*;
    use voice_hal::plugin_abi::VOICE_ACCEL_ABI_VERSION;

    struct FakeSubgraph {
        id: String,
        info: AccelInfo,
        health: Arc<AccelBackendHealth>,
        mode: FakeMode,
    }

    #[derive(Clone, Copy)]
    enum FakeMode {
        DoubleInput,
        SkipWrite,
        EmitError,
    }

    impl CompiledSubgraph for FakeSubgraph {
        fn subgraph_id(&self) -> &str {
            &self.id
        }

        fn backend_name(&self) -> &str {
            &self.info.backend_name
        }

        fn info(&self) -> &AccelInfo {
            &self.info
        }

        fn health(&self) -> &Arc<AccelBackendHealth> {
            &self.health
        }

        fn run_raw(
            &self,
            inputs: &[TensorIn],
            outputs: &mut [TensorOut],
            _params: &AccelRunParams,
        ) -> Result<(), String> {
            match self.mode {
                FakeMode::DoubleInput => {
                    for (dst, &src) in outputs[0].data.iter_mut().zip(inputs[0].data.iter()) {
                        *dst = src * 2.0;
                    }
                    Ok(())
                }
                FakeMode::SkipWrite => Ok(()),
                FakeMode::EmitError => Err("device fault".into()),
            }
        }
    }

    struct FakeBackend {
        target: AccelTarget,
        health: Arc<AccelBackendHealth>,
        mode: FakeMode,
    }

    impl AccelBackend for FakeBackend {
        fn backend_id(&self) -> &str {
            self.target.backend_id()
        }

        fn target(&self) -> AccelTarget {
            self.target
        }

        fn health(&self) -> &Arc<AccelBackendHealth> {
            &self.health
        }

        fn open_subgraph(
            &self,
            subgraph_id: &str,
            _graph_dir: &Path,
            _model_fp: [u8; 16],
            _initial_perf_hint: PerfHint,
        ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            Ok(Arc::new(FakeSubgraph {
                id: subgraph_id.to_string(),
                info: AccelInfo {
                    abi_version: VOICE_ACCEL_ABI_VERSION,
                    max_batch: 4,
                    flags: 0,
                    backend_id: self.target.backend_id().to_string(),
                    target_tag: self.target.as_str().to_string(),
                    backend_name: "fake-accel".to_string(),
                },
                health: Arc::clone(&self.health),
                mode: self.mode,
            }))
        }
    }

    #[test]
    fn compiled_subgraph_run_guarded_checks_nan_sentinel_error_poison_and_cancel() {
        let target = AccelTarget::from_tag("qnn:v79").unwrap();
        let params = AccelRunParams::new(1, PerfHint::Balanced.to_abi());
        let cancel = CancelToken::new();

        // 1. Happy path through AccelBackend -> CompiledSubgraph::run_guarded
        let backend = FakeBackend {
            target,
            health: Arc::new(AccelBackendHealth::new()),
            mode: FakeMode::DoubleInput,
        };
        let sg = backend
            .open_subgraph("demo.sg", Path::new("."), [0; 16], PerfHint::Balanced)
            .unwrap();
        assert_eq!(sg.subgraph_id(), "demo.sg");
        let input = [1.5f32, -2.0];
        let mut out = [0.0f32; 2];
        sg.run_guarded(
            "Demo",
            &[TensorIn::new(c"x", &input, 1, [2, 0, 0, 0])],
            &mut [TensorOut::new(c"y", &mut out, 1, [2, 0, 0, 0])],
            &params,
            &cancel,
        )
        .unwrap();
        assert_eq!(out, [3.0, -4.0]);
        assert!(!backend.health().is_poisoned());

        // 2. Partial/skipped write caught by NaN sentinel and poisons health latch
        let skip_backend = FakeBackend {
            target,
            health: Arc::new(AccelBackendHealth::new()),
            mode: FakeMode::SkipWrite,
        };
        let skip_sg = skip_backend
            .open_subgraph("demo.skip", Path::new("."), [0; 16], PerfHint::Balanced)
            .unwrap();
        let mut out2 = [0.0f32; 2];
        let err = skip_sg.run_guarded(
            "Demo",
            &[TensorIn::new(c"x", &input, 1, [2, 0, 0, 0])],
            &mut [TensorOut::new(c"y", &mut out2, 1, [2, 0, 0, 0])],
            &params,
            &cancel,
        );
        assert!(matches!(err, Err(TtsError::Internal(_))));
        assert!(skip_backend.health().is_poisoned());

        // 3. Backend runtime error poisons health latch
        let err_backend = FakeBackend {
            target,
            health: Arc::new(AccelBackendHealth::new()),
            mode: FakeMode::EmitError,
        };
        let err_sg = err_backend
            .open_subgraph("demo.err", Path::new("."), [0; 16], PerfHint::Balanced)
            .unwrap();
        let err = err_sg.run_guarded(
            "Demo",
            &[TensorIn::new(c"x", &input, 1, [2, 0, 0, 0])],
            &mut [TensorOut::new(c"y", &mut out2, 1, [2, 0, 0, 0])],
            &params,
            &cancel,
        );
        assert!(matches!(err, Err(TtsError::Internal(_))));
        assert!(err_backend.health().is_poisoned());

        // 4. Cancellation does not poison healthy backend
        cancel.cancel();
        let cancelled = sg.run_guarded(
            "Demo",
            &[TensorIn::new(c"x", &input, 1, [2, 0, 0, 0])],
            &mut [TensorOut::new(c"y", &mut out, 1, [2, 0, 0, 0])],
            &params,
            &cancel,
        );
        assert_eq!(cancelled, Err(TtsError::Cancelled));
        assert!(!backend.health().is_poisoned());
    }
}
