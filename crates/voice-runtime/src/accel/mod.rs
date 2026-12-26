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
    BundleManifestStatus, BundleRequirements, GraphVariant, ACCEL_STAGED_MANIFEST_FILENAME,
    MAX_BUNDLE_MANIFEST_BYTES, MAX_MANIFEST_LM_MAX_SEQ, MIN_MANIFEST_LM_MAX_SEQ,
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
    /// Returns true when any subgraph is offloaded to an external accelerator.
    pub const fn uses_accel(&self) -> bool {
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
            "eco" | "low_balanced" => Some(Self::Eco),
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
        offload_encoder: bool,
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
                offload_encoder: true,
            }),
            "hybrid-b4" => Ok(Self::Hybrid {
                prefer_batch4: true,
                offload_encoder: true,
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
                offload_encoder: true,
            } => f.write_str("hybrid"),
            Self::Hybrid {
                prefer_batch4: true,
                offload_encoder: true,
            } => f.write_str("hybrid-b4"),
            Self::Hybrid {
                prefer_batch4: false,
                offload_encoder: false,
            } => f.write_str("hybrid-b1(no-locenc)"),
            Self::Hybrid {
                prefer_batch4: true,
                offload_encoder: false,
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

/// Fast IEEE-754 float32 finiteness check (exponent bits 23..30 are all-ones iff NaN or Inf).
#[inline]
pub(crate) fn all_f32_finite(vals: &[f32]) -> bool {
    voice_hal::f16_kernels::all_f32_finite(vals)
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
                let finite = outputs.iter().all(|out| all_f32_finite(out.data));
                if !finite {
                    crate::diagnostics::emit_accel_fault(
                        "run",
                        &self.info().target_tag,
                        self.subgraph_id(),
                        &crate::observation::Fault {
                            kind: crate::observation::FaultKind::NonFinite,
                            op: None,
                            rc_abs: 0,
                            vendor_code: 0,
                        },
                    );
                }
                Ok(finite)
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
        self.handle.run(params, inputs, outputs).inspect_err(|msg| {
            let fault = crate::observation::Fault::from_error_message(None, msg);
            crate::diagnostics::emit_accel_fault(
                "run",
                &self.info.target_tag,
                &self.subgraph_id,
                &fault,
            );
        })
    }
}

/// Capability flags describing optional sibling or multi-function variants of a compiled subgraph
/// discovered by an accelerator backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SubgraphVariantCapabilities {
    pub has_prefill: bool,
    pub has_verify8: bool,
    pub has_append: bool,
    pub max_append_seq: usize,
}

#[doc(hidden)]
pub fn probe_qnn_ctx_onnx_variants(
    subgraph_id: &str,
    graph_dir: &Path,
) -> SubgraphVariantCapabilities {
    let file_nonempty = |p: PathBuf| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0);
    let has_prefill = file_nonempty(graph_dir.join(format!("{subgraph_id}.pf16.ctx.onnx")));
    let has_verify8 = file_nonempty(graph_dir.join(format!("{subgraph_id}.v8.ctx.onnx")));
    // Mirrors plugin sibling precedence: `.v8.ctx.onnx` shadows `.append*.ctx.onnx`.
    let has_append =
        !has_verify8 && file_nonempty(graph_dir.join(format!("{subgraph_id}.append.ctx.onnx")));
    let mut max_append_seq = 1usize;
    if has_append {
        if file_nonempty(graph_dir.join(format!("{subgraph_id}.append4.ctx.onnx"))) {
            max_append_seq = max_append_seq.max(4);
        }
        if file_nonempty(graph_dir.join(format!("{subgraph_id}.append16.ctx.onnx"))) {
            max_append_seq = max_append_seq.max(16);
        }
    }
    SubgraphVariantCapabilities {
        has_prefill,
        has_verify8,
        has_append,
        max_append_seq,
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
    /// Probe backend-specific subgraph variants (e.g. QNN `.pf16/.v8/.append*.ctx.onnx` files).
    /// Returns `None` by default for backends that declare variants via metadata instead of
    /// filesystem filename suffixes.
    fn probe_subgraph_variants(
        &self,
        _subgraph_id: &str,
        _graph_dir: &Path,
    ) -> Option<SubgraphVariantCapabilities> {
        None
    }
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
        Self::required_any(npu, config, cache, &[id])
    }

    /// Resolve the first authorized mandatory plugin and graph directory from `candidates`
    /// in priority order without silent CPU fallback.
    ///
    /// Explicit deployments (`config.plugin_dir = Some(dir)`) check co-located plugin binaries
    /// in `dir` and pair them with `config.graph_dir.unwrap_or(dir)`. Android deployments
    /// (`config.plugin_dir = None`) consult the staged manifest under `cache` and sibling
    /// plugins next to `libvoice_engine.so`.
    pub fn required_any(
        npu: &NpuCapability,
        config: &AccelOffloadConfig,
        cache: &Path,
        candidates: &[&str],
    ) -> Result<(Self, PathBuf), TtsError> {
        let (lib, plugin, graphs, target) = Self::resolve_any_with_loader(
            npu,
            config,
            cache,
            candidates,
            |plugin_dir, id, expected| {
                let lib = AccelPluginLibrary::load_backend(plugin_dir, id, expected)?;
                let tag = lib.info().target_tag.clone();
                Ok((Arc::new(lib), tag))
            },
        )?;
        Ok((
            Self::new(lib, plugin, target, Arc::new(AccelBackendHealth::new())),
            graphs,
        ))
    }

    fn validate_candidate_bundle_manifest(
        id: &str,
        graphs: &Path,
        from_staged_manifest: bool,
        npu: &NpuCapability,
    ) -> Result<(), String> {
        match read_bundle_manifest_catalog(
            graphs,
            &mut crate::observation::Catalog::default(),
            &[],
        ) {
            BundleManifestStatus::Invalid => Err(format!(
                "invalid accel_bundle_manifest.json for {id} in {}",
                graphs.display()
            )),
            BundleManifestStatus::Absent
                if from_staged_manifest && matches!(id, "qnn" | "litert") =>
            {
                Err(format!(
                    "missing required accel_bundle_manifest.json for staged {id} in {}",
                    graphs.display()
                ))
            }
            BundleManifestStatus::Absent => Ok(()),
            BundleManifestStatus::Valid(meta) => meta
                .requirements
                .check_device(npu)
                .map_err(|cap_err| format!("device capability mismatch for {id}: {cap_err}")),
        }
    }

    fn resolve_any_with_loader<T, F>(
        npu: &NpuCapability,
        config: &AccelOffloadConfig,
        cache: &Path,
        candidates: &[&str],
        mut load_backend: F,
    ) -> Result<(T, PathBuf, PathBuf, AccelTarget), TtsError>
    where
        F: FnMut(&Path, &str, Option<&str>) -> Result<(T, String), String>,
    {
        if config.policy == AccelPolicy::CpuOnly {
            return Err(TtsError::InvalidArgument(
                "model requires an accelerator".into(),
            ));
        }
        if candidates.is_empty() {
            return Err(TtsError::InvalidModel(
                "no accelerator backends configured".into(),
            ));
        }
        let staged_manifest = if config.plugin_dir.is_none() {
            parse_android_staged_manifest(cache)
        } else {
            None
        };
        let mut errors: Vec<String> = Vec::new();
        for &id in candidates {
            let expected = match npu
                .auth_policy
                .authorize_backend(id, npu.fast_rpc_accessible, None)
            {
                Ok(exp) => exp,
                Err(e) => {
                    errors.push(format!("HAL denied {id}: {e}"));
                    continue;
                }
            };
            let (plugin, graphs, from_staged_manifest) = match &config.plugin_dir {
                Some(dir) => {
                    let filename = match voice_hal::plugin_abi::plugin_filename_for_backend(id) {
                        Ok(name) => name,
                        Err(e) => {
                            errors.push(e);
                            continue;
                        }
                    };
                    if !dir.join(&filename).is_file() {
                        errors.push(format!("missing {filename} in {}", dir.display()));
                        continue;
                    }
                    (
                        dir.clone(),
                        config.graph_dir.clone().unwrap_or_else(|| dir.clone()),
                        false,
                    )
                }
                None => {
                    let Some(dir) = staged_manifest
                        .as_ref()
                        .and_then(|list| list.iter().find(|(name, _)| name == id))
                        .map(|(_, path)| path.clone())
                    else {
                        errors.push(format!("missing staged {id} graphs"));
                        continue;
                    };
                    let Some(plugin) = voice_hal::plugin_abi::discover_sibling_plugin_dir() else {
                        errors.push("missing sibling plugins".into());
                        continue;
                    };
                    (plugin, dir, true)
                }
            };
            if let Err(err) =
                Self::validate_candidate_bundle_manifest(id, &graphs, from_staged_manifest, npu)
            {
                errors.push(err);
                continue;
            }
            let (lib, target_tag) = match load_backend(&plugin, id, expected) {
                Ok(res) => res,
                Err(e) => {
                    errors.push(format!("failed to load {id}: {e}"));
                    continue;
                }
            };
            if let Err(e) =
                npu.auth_policy
                    .authorize_backend(id, npu.fast_rpc_accessible, Some(&target_tag))
            {
                errors.push(format!("HAL denied {id}: {e}"));
                continue;
            }
            let Some(target) = AccelTarget::from_tag(&target_tag) else {
                errors.push(format!("invalid accelerator target for {id}"));
                continue;
            };
            if target.backend_id() != id {
                errors.push(format!(
                    "backend tag mismatch for {id}: reported `{target_tag}`"
                ));
                continue;
            }
            return Ok((lib, plugin, graphs, target));
        }
        Err(TtsError::InvalidModel(if errors.is_empty() {
            "no authorized accelerator backend available".into()
        } else {
            errors.join("; ")
        }))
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
        .map_err(|msg| {
            let fault = crate::observation::Fault::from_open_error_message(subgraph_id, &msg);
            crate::diagnostics::emit_accel_fault(
                "open",
                self.target.as_str(),
                subgraph_id,
                &fault,
            );
            TtsError::Internal(msg)
        })?;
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

    fn probe_subgraph_variants(
        &self,
        subgraph_id: &str,
        graph_dir: &Path,
    ) -> Option<SubgraphVariantCapabilities> {
        (self.backend_id() == "qnn").then(|| probe_qnn_ctx_onnx_variants(subgraph_id, graph_dir))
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
        let _capture_lock = crate::diagnostics::test_capture_lock();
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

    #[test]
    fn required_any_respects_hal_auth_priority_and_fails_closed() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_required_any_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("libvoice_plugin_qnn.so"), b"").unwrap();
        std::fs::write(dir.join("libvoice_plugin_litert.so"), b"").unwrap();

        let cfg = AccelOffloadConfig {
            plugin_dir: Some(dir.clone()),
            graph_dir: Some(dir.clone()),
            ..AccelOffloadConfig::default()
        };

        // 1. AllowSelfProbe skips qnn before loader runs and selects litert.
        let mut probed = Vec::new();
        let (picked, _, _, target) = PluginAccelBackend::resolve_any_with_loader(
            &NpuCapability::allow_self_probe("mediatek"),
            &cfg,
            &dir,
            voice_hal::plugin_abi::DEFAULT_PLUGIN_BACKENDS,
            |_, id, expected| {
                probed.push((id.to_string(), expected.map(str::to_string)));
                Ok((id.to_string(), "litert:npu".to_string()))
            },
        )
        .unwrap();
        assert_eq!(picked, "litert");
        assert_eq!(target.as_str(), "litert:npu");
        assert_eq!(probed, vec![("litert".to_string(), None)]);

        // 2. Qualcomm authoritative selects qnn first and passes expected tag.
        let mut probed = Vec::new();
        let (picked, _, _, target) = PluginAccelBackend::resolve_any_with_loader(
            &NpuCapability::qualcomm(79, true),
            &cfg,
            &dir,
            voice_hal::plugin_abi::DEFAULT_PLUGIN_BACKENDS,
            |_, id, expected| {
                probed.push((id.to_string(), expected.map(str::to_string)));
                Ok((id.to_string(), "qnn:v79".to_string()))
            },
        )
        .unwrap();
        assert_eq!(picked, "qnn");
        assert_eq!(target.as_str(), "qnn:v79");
        assert_eq!(
            probed,
            vec![("qnn".to_string(), Some("qnn:v79".to_string()))]
        );

        // 3. Qualcomm without FastRPC fails closed without invoking loader.
        let mut called = false;
        let err = PluginAccelBackend::resolve_any_with_loader(
            &NpuCapability::qualcomm(79, false),
            &cfg,
            &dir,
            voice_hal::plugin_abi::DEFAULT_PLUGIN_BACKENDS,
            |_, _, _| {
                called = true;
                Ok((String::new(), String::new()))
            },
        );
        assert!(matches!(err, Err(TtsError::InvalidModel(_))));
        assert!(!called);

        // 4. Denied SoC fails closed without invoking loader.
        let err = PluginAccelBackend::resolve_any_with_loader(
            &NpuCapability::denied("soc_detect_only"),
            &cfg,
            &dir,
            voice_hal::plugin_abi::DEFAULT_PLUGIN_BACKENDS,
            |_, _, _| {
                called = true;
                Ok((String::new(), String::new()))
            },
        );
        assert!(matches!(err, Err(TtsError::InvalidModel(_))));
        assert!(!called);

        // 5. CpuOnly policy fails closed.
        let cpu_cfg = AccelOffloadConfig {
            policy: AccelPolicy::CpuOnly,
            ..cfg.clone()
        };
        assert!(matches!(
            PluginAccelBackend::resolve_any_with_loader(
                &NpuCapability::allow_self_probe("mediatek"),
                &cpu_cfg,
                &dir,
                voice_hal::plugin_abi::DEFAULT_PLUGIN_BACKENDS,
                |_, _, _| Ok((String::new(), String::new())),
            ),
            Err(TtsError::InvalidArgument(_))
        ));

        // 6. Empty candidates fails closed.
        assert!(matches!(
            PluginAccelBackend::resolve_any_with_loader(
                &NpuCapability::allow_self_probe("mediatek"),
                &cfg,
                &dir,
                &[],
                |_, _, _| Ok((String::new(), String::new())),
            ),
            Err(TtsError::InvalidModel(_))
        ));

        // 7. Mismatched reported backend tag is rejected fail-closed.
        let err = PluginAccelBackend::resolve_any_with_loader(
            &NpuCapability::allow_self_probe("mediatek"),
            &cfg,
            &dir,
            &["litert"],
            |_, id, _| Ok((id.to_string(), "vulkan:mali".to_string())),
        );
        assert!(matches!(err, Err(TtsError::InvalidModel(_))));

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn npu_for_soc(model: &str, soc_id: Option<&str>) -> NpuCapability {
        let sigs = voice_hal::soc_registry::SocSignals { soc_manufacturer: Some("Qualcomm"), soc_model: Some(model), soc_id, ..Default::default() };
        let voice_hal::soc_registry::SocIdentityResolution::Matched(e) = voice_hal::soc_registry::resolve_soc_identity(&sigs) else { panic!("no match for {model}"); };
        NpuCapability {
            vendor: voice_hal::NpuVendor::QualcommHexagon { arch: e.hexagon_arch },
            fast_rpc_accessible: true,
            auth_policy: voice_hal::AccelAuthPolicy::Authoritative { soc_id: e.id, backend_id: e.backend, target_tag: e.target_tag, hexagon_arch: e.hexagon_arch, native_w4a16: true, native_fp16: e.native_fp16, physical_vtcm_mb: e.physical_vtcm_mb },
        }
    }

    #[test]
    fn resolve_any_enforces_bundle_capabilities_before_dlopen() {
        let dir = std::env::temp_dir().join(format!("bellbird_resolve_caps_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("libvoice_plugin_qnn.so"), b"").unwrap();
        let cfg = AccelOffloadConfig { plugin_dir: Some(dir.clone()), graph_dir: Some(dir.clone()), ..AccelOffloadConfig::default() };
        let manifest_path = dir.join("accel_bundle_manifest.json");
        let run = |npu: NpuCapability, tag: &'static str| {
            let mut called = false;
            let res = PluginAccelBackend::resolve_any_with_loader(&npu, &cfg, &dir, &["qnn"], |_, id, _| { called = true; Ok((id.to_string(), tag.to_string())) });
            (res, called)
        };

        std::fs::write(&manifest_path, r#"{"schema_version":1,"backend_id":"qnn","target_tag":"qnn:v73","subgraphs":{"sg.a":{}}}"#).unwrap();
        let (r, c) = run(npu_for_soc("SM7675", Some("632")), "qnn:v73");
        assert!(!c && r.unwrap_err().to_string().contains("fp16_unsupported"));
        let (r, c) = run(npu_for_soc("SM8550", Some("519")), "qnn:v73");
        assert!(c && r.is_ok());

        std::fs::write(&manifest_path, r#"{"schema_version":1,"backend_id":"qnn","target_tag":"qnn:v85","requires":{"fp16":true,"min_vtcm_mb":12},"subgraphs":{"sg.a":{}}}"#).unwrap();
        let (r, c) = run(npu_for_soc("SM8950", Some("735")), "qnn:v85");
        assert!(!c && r.unwrap_err().to_string().contains("vtcm_insufficient"));
        let (r, c) = run(npu_for_soc("SM8975", Some("707")), "qnn:v85");
        assert!(c && r.is_ok());

        std::fs::write(&manifest_path, r#"{"broken":true}"#).unwrap();
        let (r, c) = run(npu_for_soc("SM8750", Some("618")), "qnn:v79");
        assert!(!c && r.unwrap_err().to_string().contains("invalid accel_bundle_manifest.json"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn all_f32_finite_covers_edges_and_tails() {
        assert!(all_f32_finite(&[]));
        let finite_vals = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),                  // positive subnormal
            f32::from_bits(0x8000_0001),        // negative subnormal
            f32::MAX,
            f32::MIN,
        ];
        for len in 0..=finite_vals.len() {
            assert!(all_f32_finite(&finite_vals[..len]), "finite len={len}");
        }
        for len in [1usize, 3, 4, 7, 15, 16, 17, 31, 32, 37] {
            let mut buf = vec![1.25f32; len];
            buf[0] = -0.0;
            buf[len - 1] = f32::from_bits(0x007F_FFFF); // max subnormal
            assert!(all_f32_finite(&buf), "all finite len={len}");
            for bad in [
                f32::NAN,
                f32::from_bits(0x7FC0_0001), // quiet NaN
                f32::from_bits(0x7F80_0001), // signaling NaN
                f32::INFINITY,
                f32::NEG_INFINITY,
            ] {
                for pos in [0usize, len / 2, len - 1] {
                    buf[pos] = bad;
                    assert!(!all_f32_finite(&buf), "bad={bad:?} len={len} pos={pos}");
                    buf[pos] = 1.25;
                }
            }
        }
    }

    #[test]
    fn perf_hint_from_str_name_supports_aliases_case_and_whitespace() {
        assert_eq!(PerfHint::from_str_name("burst"), Some(PerfHint::Burst));
        assert_eq!(PerfHint::from_str_name("  Sustained\t"), Some(PerfHint::Sustained));
        assert_eq!(PerfHint::from_str_name("BALANCED"), Some(PerfHint::Balanced));
        assert_eq!(PerfHint::from_str_name("eco"), Some(PerfHint::Eco));
        assert_eq!(PerfHint::from_str_name("low_balanced"), Some(PerfHint::Eco));
        assert_eq!(PerfHint::from_str_name("  LOW_BALANCED "), Some(PerfHint::Eco));
        assert_eq!(PerfHint::from_str_name(""), None);
        assert_eq!(PerfHint::from_str_name("   "), None);
        assert_eq!(PerfHint::from_str_name("unknown"), None);
    }

    #[test]
    fn staged_absent_bundle_manifest_fails_closed_while_explicit_dir_stays_compatible() {
        let dir = std::env::temp_dir().join(format!(
            "voice_rt_staged_absent_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let npu = NpuCapability::apple_ane();

        for id in ["qnn", "litert"] {
            let err = PluginAccelBackend::validate_candidate_bundle_manifest(id, &dir, true, &npu)
                .expect_err("staged backend without accel_bundle_manifest.json must fail closed");
            assert!(err.contains("missing required accel_bundle_manifest.json"), "{err}");
            assert!(PluginAccelBackend::validate_candidate_bundle_manifest(id, &dir, false, &npu).is_ok());
        }

        let mut load_calls = 0usize;
        let res = PluginAccelBackend::resolve_any_with_loader::<(), _>(
            &NpuCapability::qualcomm(79, true),
            &AccelOffloadConfig::default(),
            &dir,
            &["qnn"],
            |_, _, _| {
                load_calls += 1;
                Err("must not load".into())
            },
        );
        assert!(res.is_err());
        assert_eq!(load_calls, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_probe_subgraph_variants_returns_none_and_qnn_helper_sniffs_ctx_onnx() {
        struct VariantMockBe {
            id: &'static str,
            tag: &'static str,
            health: Arc<AccelBackendHealth>,
        }
        impl AccelBackend for VariantMockBe {
            fn backend_id(&self) -> &str { self.id }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag(self.tag).unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                Err(TtsError::Internal("unused".into()))
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "voice_rt_probe_variants_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("music0.pf16.ctx.onnx"), b"pf").unwrap();
        std::fs::write(dir.join("music0.v8.ctx.onnx"), b"v8").unwrap();
        std::fs::write(dir.join("music0.append.ctx.onnx"), b"ap").unwrap();
        std::fs::write(dir.join("dspark_draft.append.ctx.onnx"), b"ap").unwrap();
        std::fs::write(dir.join("dspark_draft.append4.ctx.onnx"), b"a4").unwrap();
        std::fs::write(dir.join("dspark_draft.append16.ctx.onnx"), b"a16").unwrap();

        let qnn = VariantMockBe { id: "qnn", tag: "qnn:v79", health: Arc::new(AccelBackendHealth::new()) };
        assert_eq!(qnn.probe_subgraph_variants("music0", &dir), None);
        assert_eq!(
            probe_qnn_ctx_onnx_variants("music0", &dir),
            SubgraphVariantCapabilities {
                has_prefill: true,
                has_verify8: true,
                has_append: false,
                max_append_seq: 1,
            }
        );
        assert_eq!(
            probe_qnn_ctx_onnx_variants("dspark_draft", &dir),
            SubgraphVariantCapabilities {
                has_prefill: false,
                has_verify8: false,
                has_append: true,
                max_append_seq: 16,
            }
        );

        let other = VariantMockBe { id: "litert", tag: "litert:npu", health: Arc::new(AccelBackendHealth::new()) };
        assert_eq!(other.probe_subgraph_variants("music0", &dir), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
