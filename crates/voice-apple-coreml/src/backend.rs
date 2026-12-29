//! CoreML ANE [`AccelBackend`] implementation for Bellbird ACE Music.
//!
//! Enforced hardware rules (empirically verified on Apple M3 Pro / M4 Pro):
//! - Always locks `CoreMlComputeUnits::CpuAndNeuralEngine` (never `.all`, never `CpuAndGpu`
//!   under the `coreml:ane` target).
//! - Lazily acquires CoreML functions via [`StagedCoreMlFn`] backed by a shared
//!   [`CoreMlStageResidency`] so unused variants never consume Apple's per-app
//!   `com.apple.e5rt.e5bundlecache` LRU budget and `Text`/`Lm`/`Dit`/vocoder stages never
//!   co-reside in RAM.
//! - Chains transparent physical sub-shards (`<id>_a.mlmodelc`, `<id>_b.mlmodelc`, ...) strictly
//!   in 4D FP16 with zero host transpose/roundtrip.
//! - Reuses pre-allocated per-slot FP16 state & scratch banks with stack-allocated I/O arrays
//!   in hot LM steps (`m1`).
//! - Strictly validates tensor rank, non-zero dims, and slice lengths before calling layout
//!   primitives (`M6`), returning `Err(...)` instead of panicking.

use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use voice_ace::config::{
    AceConfig, DIT_HIDDEN_DIM, LATENT_DIM, LM_WIDTH, MUSIC_EMB_DIM, RECURRENT_MAX_SLOTS,
    RECURRENT_SEQ_POS_MAX, RECURRENT_SLOT_SHIFT,
};
use voice_ace::dspark::{DSPARK_HEAD_DIM, DSPARK_TRACE_ROWS_PER_SHARD};
use voice_ace::dspark_flash::DSPARK_TAP_TOTAL_DIM;
use voice_contract::TtsError;
use voice_hal::plugin_abi::{
    AccelInfo, AccelRunParams, TensorIn, TensorOut, VOICE_ACCEL_ABI_VERSION,
};
use voice_runtime::{AccelBackend, AccelBackendHealth, AccelTarget, CompiledSubgraph, PerfHint};

use crate::bundle::{
    read_lm_align_attn_cap, resolve_subgraph_model_paths, supports_physical_subshard_chain,
    DEFAULT_MAX_CHAIN_SHARDS,
};
use crate::common::ANE_UNITS;
use crate::cpu_stages::{
    is_cpu_hosted_subgraph, is_regular_cpu_stages_file, CpuStagesStore, CPU_STAGES_FILENAME,
};
use crate::ffi::{CoreMlComputeUnits, CoreMlInput, CoreMlOutput};
use crate::layout::{
    check_dspark_kv_valid_rows_finite, check_f16_slice_finite, checked_f16_to_f32,
    checked_f32_to_f16, pack_2d_f32_to_4d_f16, pack_ane_f16_to_gdn_out, scatter_dspark_kv_f16,
    scatter_lm_kv_f16, unpack_4d_f16_to_2d_f32, unpack_dspark_ctrl_to_f16,
    unpack_gdn_override_to_ane_f16, unpack_lm_ctrl_chunk_to_f16, unpack_lm_ctrl_to_f16,
    LM_CONV_ELEMS, LM_CONV_TAPS, LM_CONV_WIDTH, LM_GDN_LAYERS, LM_GDN_SHARD_ELEMS,
    LM_GDN_STATE_ELEMS,
};
use crate::residency::{CoreMlModelKey, CoreMlStage, CoreMlStageResidency, StagedCoreMlFn};

/// Typed configuration for [`CoreMlAccelBackend`].
///
/// Compute units are unconditionally locked to `CpuAndNeuralEngine` to match `coreml:ane`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreMlBackendConfig {
    pub capacity: usize,
    pub frames: usize,
    pub max_chain_shards: usize,
}

impl CoreMlBackendConfig {
    pub fn new(capacity: usize, frames: usize) -> Self {
        Self {
            capacity,
            frames,
            max_chain_shards: DEFAULT_MAX_CHAIN_SHARDS,
        }
    }

    pub fn from_ace_config(cfg: &AceConfig) -> Self {
        Self::new(cfg.capacity, cfg.frames)
    }

    pub const fn compute_units(&self) -> CoreMlComputeUnits {
        ANE_UNITS
    }
}

/// Binding mode for the optional 16-slot `cpu_stages.qtts` pure-Rust CPU stages.
enum CpuStagesBinding {
    /// Validated hybrid store injected by `AppleAceModelFactory` (single shared handle).
    Bound(Arc<CpuStagesStore>),
    /// Validated full-ANE bundle injected by `AppleAceModelFactory` (never switches modes).
    Disabled,
    /// Direct constructor mode (tests/tools): lazily binds once if `cpu_stages.qtts` exists.
    Auto(OnceLock<Arc<CpuStagesStore>>),
}

/// CoreML ANE [`AccelBackend`] for Bellbird ACE Music `.mlmodelc` bundles.
pub struct CoreMlAccelBackend {
    target: AccelTarget,
    health: Arc<AccelBackendHealth>,
    cfg: CoreMlBackendConfig,
    cpu_stages: CpuStagesBinding,
    cpu_stages_open_mu: Mutex<()>,
    residency: Arc<CoreMlStageResidency>,
}

impl CoreMlAccelBackend {
    pub fn new(cfg: CoreMlBackendConfig) -> Self {
        Self {
            target: AccelTarget::from_tag("coreml:ane").expect("valid coreml:ane tag"),
            health: Arc::new(AccelBackendHealth::new()),
            cfg,
            cpu_stages: CpuStagesBinding::Auto(OnceLock::new()),
            cpu_stages_open_mu: Mutex::new(()),
            residency: Arc::new(CoreMlStageResidency::new()),
        }
    }

    pub fn from_ace_config(cfg: &AceConfig) -> Self {
        Self::new(CoreMlBackendConfig::from_ace_config(cfg))
    }

    /// Construct a backend pinned to the exact validated `cpu_stages` decision from
    /// [`crate::bundle::validate_coreml_bundle`] (reusing the same `Arc<CpuStagesStore>`).
    pub fn from_ace_config_with_cpu_stages(
        cfg: &AceConfig,
        cpu_stages: Option<Arc<CpuStagesStore>>,
    ) -> Self {
        Self::from_ace_config_with_cpu_stages_and_residency(
            cfg,
            cpu_stages,
            Arc::new(CoreMlStageResidency::new()),
        )
    }

    /// Construct a backend pinned to the validated `cpu_stages` decision and sharing a
    /// [`CoreMlStageResidency`] coordinator with [`crate::vocoder::CoreMlLatentDecoder`].
    pub(crate) fn from_ace_config_with_cpu_stages_and_residency(
        cfg: &AceConfig,
        cpu_stages: Option<Arc<CpuStagesStore>>,
        residency: Arc<CoreMlStageResidency>,
    ) -> Self {
        let binding = match cpu_stages {
            Some(store) => CpuStagesBinding::Bound(store),
            None => CpuStagesBinding::Disabled,
        };
        Self {
            target: AccelTarget::from_tag("coreml:ane").expect("valid coreml:ane tag"),
            health: Arc::new(AccelBackendHealth::new()),
            cfg: CoreMlBackendConfig::from_ace_config(cfg),
            cpu_stages: binding,
            cpu_stages_open_mu: Mutex::new(()),
            residency,
        }
    }

    #[cfg(test)]
    pub(crate) fn residency(&self) -> &Arc<CoreMlStageResidency> {
        &self.residency
    }

    pub fn config(&self) -> &CoreMlBackendConfig {
        &self.cfg
    }

    #[inline]
    pub fn has_bound_cpu_stages(&self) -> bool {
        matches!(self.cpu_stages, CpuStagesBinding::Bound(_))
    }

    fn resolve_cpu_stages(
        &self,
        graph_dir: &Path,
        model_fp: [u8; 16],
    ) -> Result<Option<Arc<CpuStagesStore>>, TtsError> {
        let store_opt = match &self.cpu_stages {
            CpuStagesBinding::Bound(store) => {
                let qtts_path = graph_dir.join(CPU_STAGES_FILENAME);
                if store.path() != qtts_path {
                    return Err(TtsError::InvalidModel(format!(
                        "CoreMlAccelBackend bound to {}, cannot serve {}",
                        store.path().display(),
                        qtts_path.display()
                    )));
                }
                Some(Arc::clone(store))
            }
            CpuStagesBinding::Disabled => None,
            CpuStagesBinding::Auto(cell) => {
                let qtts_path = graph_dir.join(CPU_STAGES_FILENAME);
                if !is_regular_cpu_stages_file(&qtts_path)? {
                    return Ok(None);
                }
                if let Some(store) = cell.get() {
                    if store.path() != qtts_path {
                        return Err(TtsError::InvalidModel(format!(
                            "CoreMlAccelBackend already bound to {}, cannot switch to {}",
                            store.path().display(),
                            qtts_path.display()
                        )));
                    }
                    Some(Arc::clone(store))
                } else {
                    let _guard = self
                        .cpu_stages_open_mu
                        .lock()
                        .map_err(|_| TtsError::Internal("cpu_stages open lock poisoned".into()))?;
                    if let Some(store) = cell.get() {
                        if store.path() != qtts_path {
                            return Err(TtsError::InvalidModel(format!(
                                "CoreMlAccelBackend already bound to {}, cannot switch to {}",
                                store.path().display(),
                                qtts_path.display()
                            )));
                        }
                        Some(Arc::clone(store))
                    } else {
                        let store = Arc::new(CpuStagesStore::open_with_fingerprint(
                            &qtts_path,
                            Some(model_fp),
                        )?);
                        let _ = cell.set(Arc::clone(&store));
                        Some(store)
                    }
                }
            }
        };

        // Unconditionally pin `model_fp` on BOTH `Auto` and `Bound` modes, first open AND cache hit.
        if let Some(ref store) = store_opt {
            if store.model_fp() != model_fp {
                return Err(TtsError::InvalidModel(format!(
                    "{CPU_STAGES_FILENAME} model_fp mismatch against requested subgraph fingerprint"
                )));
            }
        }
        Ok(store_opt)
    }
}

fn decode_slot_pos(seq_pos: u32) -> (usize, usize) {
    let slot = (seq_pos >> RECURRENT_SLOT_SHIFT) as usize;
    let pos = (seq_pos & (RECURRENT_SEQ_POS_MAX as u32)) as usize;
    (slot, pos)
}

fn find_in<'a>(ins: &'a [TensorIn<'a>], name: &str) -> Result<&'a TensorIn<'a>, String> {
    ins.iter()
        .find(|t| t.name.to_str().ok() == Some(name))
        .ok_or_else(|| format!("missing input tensor `{name}`"))
}

fn find_in_opt<'a>(ins: &'a [TensorIn<'a>], name: &str) -> Option<&'a TensorIn<'a>> {
    ins.iter().find(|t| t.name.to_str().ok() == Some(name))
}

fn validate_2d(
    label: &str,
    rank: u32,
    dims: [u32; 4],
    data_len: usize,
) -> Result<(usize, usize), String> {
    if rank != 2 {
        return Err(format!("{label}: expected rank 2, got rank {rank}"));
    }
    let (n, c) = (dims[0] as usize, dims[1] as usize);
    if n == 0 || c == 0 {
        return Err(format!("{label}: zero dimension ({n}x{c})"));
    }
    let total = n
        .checked_mul(c)
        .ok_or_else(|| format!("{label}: dimension overflow ({n}x{c})"))?;
    if total != data_len {
        return Err(format!(
            "{label}: data len {data_len} != expected {n}x{c} ({total})"
        ));
    }
    Ok((n, c))
}

fn validate_valid_mask(
    label: &str,
    rank: u32,
    dims: [u32; 4],
    data_len: usize,
    expected: usize,
) -> Result<(), String> {
    let valid_shape = match rank {
        1 => dims[0] as usize == expected,
        2 => dims[0] as usize == expected && dims[1] == 1,
        _ => false,
    };
    if expected == 0 || !valid_shape || data_len != expected {
        return Err(format!(
            "{label}: valid_mask must be [{expected}] or [{expected}, 1], got rank={rank} dims={dims:?} data_len={data_len}"
        ));
    }
    Ok(())
}

fn open_single_model_path(graph_dir: &Path, subgraph_id: &str) -> Result<PathBuf, TtsError> {
    let mut paths = resolve_subgraph_model_paths(graph_dir, subgraph_id, 1)?;
    if paths.len() != 1 {
        return Err(TtsError::InvalidModel(format!(
            "CoreML subgraph `{subgraph_id}` must resolve to a single directory"
        )));
    }
    Ok(paths.pop().expect("len == 1"))
}

fn staged_chained_models(
    residency: &Arc<CoreMlStageResidency>,
    stage: CoreMlStage,
    graph_dir: &Path,
    subgraph_id: &str,
    cfg: &CoreMlBackendConfig,
) -> Result<Vec<StagedCoreMlFn>, TtsError> {
    debug_assert!(supports_physical_subshard_chain(subgraph_id));
    let paths = resolve_subgraph_model_paths(graph_dir, subgraph_id, cfg.max_chain_shards)?;
    Ok(paths
        .into_iter()
        .map(|p| StagedCoreMlFn::new_tagged(Arc::clone(residency), stage, p, None, subgraph_id, "pri"))
        .collect())
}

impl AccelBackend for CoreMlAccelBackend {
    fn backend_id(&self) -> &str {
        "coreml"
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
        _initial_perf_hint: PerfHint,
    ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
        if is_cpu_hosted_subgraph(subgraph_id) {
            if let Some(store) = self.resolve_cpu_stages(graph_dir, model_fp)? {
                return store.open_subgraph(subgraph_id, Arc::clone(&self.health));
            }
        }
        Ok(Arc::new(self.open_subgraph_inner(subgraph_id, graph_dir)?))
    }
}

/// Unique `(model_path, function_name)` key identifying one compiled CoreML ANE function slot
/// (each occupies 2 entries in Apple's per-app `com.apple.e5rt.e5bundlecache`).
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct CoreMlFnKey {
    pub model_path: PathBuf,
    pub function_name: Option<String>,
}

impl CoreMlAccelBackend {
    /// Resolve the exact `(model_path, function_name)` targets that `open_subgraph` routes
    /// through CoreML ANE for `subgraph_id` (empty when routed to CPU stages).
    #[cfg(test)]
    pub(crate) fn coreml_fn_targets_for(
        &self,
        graph_dir: &Path,
        subgraph_id: &str,
        model_fp: [u8; 16],
        include_lm_decode_1: bool,
    ) -> Result<Vec<CoreMlFnKey>, TtsError> {
        if is_cpu_hosted_subgraph(subgraph_id) && self.resolve_cpu_stages(graph_dir, model_fp)?.is_some() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        match subgraph_id {
            "prompt0" | "prompt1" | "lyrics0" | "lyrics1" | "dit0" | "dit1" | "dit2" | "tail" => {
                for p in resolve_subgraph_model_paths(graph_dir, subgraph_id, self.cfg.max_chain_shards)? {
                    out.push(CoreMlFnKey {
                        model_path: p,
                        function_name: None,
                    });
                }
            }
            "head" => {
                // Lazy in DSpark mode (never opened during normal execution).
                let _ = open_single_model_path(graph_dir, "head")?;
            }
            "write" | "head_raw" => {
                out.push(CoreMlFnKey {
                    model_path: open_single_model_path(graph_dir, subgraph_id)?,
                    function_name: Some("n8".to_string()),
                });
            }
            "front_cond" | "front_step" => {
                out.push(CoreMlFnKey {
                    model_path: open_single_model_path(graph_dir, subgraph_id)?,
                    function_name: None,
                });
            }
            "music0" | "music1" | "music2" | "music3" | "music4" | "music5" => {
                let mlc = open_single_model_path(graph_dir, subgraph_id)?;
                out.push(CoreMlFnKey {
                    model_path: mlc.clone(),
                    function_name: Some("verify_8".to_string()),
                });
                if include_lm_decode_1 {
                    out.push(CoreMlFnKey {
                        model_path: mlc,
                        function_name: Some("decode_1".to_string()),
                    });
                }
            }
            "dspark_draft" => {
                out.push(CoreMlFnKey {
                    model_path: open_single_model_path(graph_dir, "dspark_draft")?,
                    function_name: None,
                });
                out.push(CoreMlFnKey {
                    model_path: open_single_model_path(graph_dir, "dspark_append")?,
                    function_name: Some("n4".to_string()),
                });
            }
            other => {
                return Err(TtsError::InvalidModel(format!(
                    "unsupported CoreML ACE subgraph id `{other}`"
                )));
            }
        }
        Ok(out)
    }
    fn open_subgraph_inner(
        &self,
        subgraph_id: &str,
        graph_dir: &Path,
    ) -> Result<CoreMlCompiledSubgraph, TtsError> {
        let mut owned_keys = Vec::new();
        let kind = match subgraph_id {
            "prompt0" | "prompt1" | "lyrics0" | "lyrics1" => {
                let models = staged_chained_models(
                    &self.residency,
                    CoreMlStage::Text,
                    graph_dir,
                    subgraph_id,
                    &self.cfg,
                )?;
                owned_keys.extend(models.iter().map(|m| m.key().clone()));
                SubgraphKind::Single4D { models }
            }
            // Keep `head` strictly lazy so normal DSpark execution incurs zero load / E5RT cache
            // cost while capacity-fallback paths can still execute `head` safely.
            "head" => {
                let mlc = open_single_model_path(graph_dir, "head")?;
                let model = StagedCoreMlFn::new_tagged(
                    Arc::clone(&self.residency),
                    CoreMlStage::Lm,
                    mlc,
                    None,
                    "head",
                    "pri",
                );
                owned_keys.push(model.key().clone());
                SubgraphKind::Single4D {
                    models: vec![model],
                }
            }
            "dit0" | "dit1" | "dit2" => {
                let models = staged_chained_models(
                    &self.residency,
                    CoreMlStage::Dit,
                    graph_dir,
                    subgraph_id,
                    &self.cfg,
                )?;
                owned_keys.extend(models.iter().map(|m| m.key().clone()));
                SubgraphKind::Masked4D {
                    models,
                    out_name: c"y",
                }
            }
            "tail" => {
                let models = staged_chained_models(
                    &self.residency,
                    CoreMlStage::Dit,
                    graph_dir,
                    subgraph_id,
                    &self.cfg,
                )?;
                owned_keys.extend(models.iter().map(|m| m.key().clone()));
                SubgraphKind::Masked4D {
                    models,
                    out_name: c"vel",
                }
            }
            "front_cond" => {
                let mlc = open_single_model_path(graph_dir, "front_cond")?;
                let model = StagedCoreMlFn::new_tagged(
                    Arc::clone(&self.residency),
                    CoreMlStage::Dit,
                    mlc,
                    None,
                    "front_cond",
                    "pri",
                );
                owned_keys.push(model.key().clone());
                SubgraphKind::FrontCond {
                    model,
                    frames: self.cfg.frames,
                }
            }
            "front_step" => {
                let mlc = open_single_model_path(graph_dir, "front_step")?;
                let model = StagedCoreMlFn::new_tagged(
                    Arc::clone(&self.residency),
                    CoreMlStage::Dit,
                    mlc,
                    None,
                    "front_step",
                    "pri",
                );
                owned_keys.push(model.key().clone());
                SubgraphKind::FrontStep {
                    model,
                    frames: self.cfg.frames,
                }
            }
            "write" | "head_raw" => {
                let mlc = open_single_model_path(graph_dir, subgraph_id)?;
                let model = StagedCoreMlFn::new_tagged(
                    Arc::clone(&self.residency),
                    CoreMlStage::Lm,
                    mlc,
                    Some("n8"),
                    subgraph_id,
                    "pri",
                );
                owned_keys.push(model.key().clone());
                SubgraphKind::FixedBatch4D { model, batch_n: 8 }
            }
            "music0" | "music1" | "music2" | "music3" | "music4" | "music5" => {
                let mlc = open_single_model_path(graph_dir, subgraph_id)?;
                let decode_1 = StagedCoreMlFn::new_tagged(
                    Arc::clone(&self.residency),
                    CoreMlStage::Lm,
                    mlc.clone(),
                    Some("decode_1"),
                    subgraph_id,
                    "pri",
                );
                let verify_8 = StagedCoreMlFn::new_tagged(
                    Arc::clone(&self.residency),
                    CoreMlStage::Lm,
                    mlc,
                    Some("verify_8"),
                    subgraph_id,
                    "pri",
                );
                owned_keys.push(decode_1.key().clone());
                owned_keys.push(verify_8.key().clone());
                let has_tap = matches!(subgraph_id, "music0" | "music1" | "music4" | "music5");
                let align_attn_cap = read_lm_align_attn_cap(graph_dir, subgraph_id, self.cfg.capacity)?;
                let cap = self.cfg.capacity;
                let slots = Box::new(Mutex::new([const { None }; RECURRENT_MAX_SLOTS as usize]));
                SubgraphKind::RecurrentLm {
                    decode_1,
                    verify_8,
                    capacity: cap,
                    has_tap,
                    align_attn_cap,
                    slots,
                }
            }
            "dspark_draft" => {
                let mlc = open_single_model_path(graph_dir, "dspark_draft")?;
                let app_mlc = open_single_model_path(graph_dir, "dspark_append")?;
                let draft = StagedCoreMlFn::new_tagged(
                    Arc::clone(&self.residency),
                    CoreMlStage::Lm,
                    mlc,
                    None,
                    "dspark_draft",
                    "pri",
                );
                let append_n4 = StagedCoreMlFn::new_tagged(
                    Arc::clone(&self.residency),
                    CoreMlStage::Lm,
                    app_mlc,
                    Some("n4"),
                    "dspark_append",
                    "pri",
                );
                owned_keys.push(draft.key().clone());
                owned_keys.push(append_n4.key().clone());
                let cap = self.cfg.capacity;
                let slots = Box::new(Mutex::new([const { None }; RECURRENT_MAX_SLOTS as usize]));
                SubgraphKind::DsparkKvPair {
                    draft,
                    append_n4,
                    capacity: cap,
                    slots,
                }
            }
            other => {
                return Err(TtsError::InvalidModel(format!(
                    "unsupported CoreML ACE subgraph id `{other}`"
                )));
            }
        };

        let info = AccelInfo {
            abi_version: VOICE_ACCEL_ABI_VERSION,
            max_batch: 1,
            flags: 0,
            backend_id: "coreml".to_string(),
            target_tag: "coreml:ane".to_string(),
            backend_name: "AppleANE".to_string(),
        };

        Ok(CoreMlCompiledSubgraph {
            subgraph_id: subgraph_id.to_string(),
            info,
            health: Arc::clone(&self.health),
            residency: Arc::clone(&self.residency),
            owned_keys,
            kind,
        })
    }
}

struct LmSlotState {
    c: [Vec<u16>; LM_GDN_LAYERS],
    g: [Vec<u16>; LM_GDN_LAYERS],
    co: [Vec<u16>; LM_GDN_LAYERS],
    go: [Vec<u16>; LM_GDN_LAYERS],
    k: Vec<u16>,
    v: Vec<u16>,
    x_f16: Vec<u16>,
    ho_f16: Vec<u16>,
    rcos: Vec<u16>,
    rsin: Vec<u16>,
    mask: Vec<u16>,
    k_new: Vec<u16>,
    v_new: Vec<u16>,
    trace_f16: Vec<u16>,
    tap_f16: Vec<u16>,
    align_f16: Vec<u16>,
}

impl LmSlotState {
    fn new(capacity: usize, align_attn_cap: Option<usize>) -> Self {
        Self {
            c: std::array::from_fn(|_| vec![0u16; LM_CONV_ELEMS]),
            g: std::array::from_fn(|_| vec![0u16; LM_GDN_STATE_ELEMS]),
            co: std::array::from_fn(|_| vec![0u16; LM_CONV_ELEMS]),
            go: std::array::from_fn(|_| vec![0u16; LM_GDN_STATE_ELEMS]),
            k: vec![0u16; 2 * capacity * 256],
            v: vec![0u16; 2 * capacity * 256],
            x_f16: vec![0u16; 16 * LM_WIDTH],
            ho_f16: vec![0u16; 16 * LM_WIDTH],
            rcos: vec![0u16; 16 * 32],
            rsin: vec![0u16; 16 * 32],
            mask: vec![0u16; 16 * (capacity + 16)],
            k_new: vec![0u16; 2 * 16 * 256],
            v_new: vec![0u16; 2 * 16 * 256],
            trace_f16: vec![0u16; DSPARK_TRACE_ROWS_PER_SHARD * 128],
            tap_f16: vec![0u16; 8 * LM_WIDTH],
            align_f16: vec![0u16; align_attn_cap.map_or(0, |cap| 8 * cap)],
        }
    }

    fn zero(&mut self) {
        for c in &mut self.c {
            c.fill(0);
        }
        for g in &mut self.g {
            g.fill(0);
        }
        self.k.fill(0);
        self.v.fill(0);
    }
}

const DSPARK_APPEND_CHUNK: usize = 4;

struct DsparkSlotState {
    k: Vec<u16>,
    v: Vec<u16>,
    taps_pad: Vec<f32>,
    taps_f16: Vec<u16>,
    app_rcos: Vec<u16>,
    app_rsin: Vec<u16>,
    k_new: Vec<u16>,
    v_new: Vec<u16>,
    draft_x_f16: Vec<u16>,
    draft_ho_f16: Vec<u16>,
    draft_rcos: Vec<u16>,
    draft_rsin: Vec<u16>,
    draft_mask: Vec<u16>,
}

impl DsparkSlotState {
    fn new(capacity: usize) -> Self {
        Self {
            k: vec![0u16; 5 * 2 * capacity * DSPARK_HEAD_DIM],
            v: vec![0u16; 5 * 2 * capacity * DSPARK_HEAD_DIM],
            taps_pad: vec![0.0f32; DSPARK_APPEND_CHUNK * DSPARK_TAP_TOTAL_DIM],
            taps_f16: vec![0u16; DSPARK_APPEND_CHUNK * DSPARK_TAP_TOTAL_DIM],
            app_rcos: vec![0u16; DSPARK_APPEND_CHUNK * 128],
            app_rsin: vec![0u16; DSPARK_APPEND_CHUNK * 128],
            k_new: vec![0u16; 5 * 2 * DSPARK_APPEND_CHUNK * DSPARK_HEAD_DIM],
            v_new: vec![0u16; 5 * 2 * DSPARK_APPEND_CHUNK * DSPARK_HEAD_DIM],
            draft_x_f16: vec![0u16; 8 * LM_WIDTH],
            draft_ho_f16: vec![0u16; 8 * LM_WIDTH],
            draft_rcos: vec![0u16; 8 * 128],
            draft_rsin: vec![0u16; 8 * 128],
            draft_mask: vec![0u16; 8 * (capacity + 8)],
        }
    }

    fn zero(&mut self) {
        self.k.fill(0);
        self.v.fill(0);
    }
}

enum SubgraphKind {
    Single4D {
        models: Vec<StagedCoreMlFn>,
    },
    Masked4D {
        models: Vec<StagedCoreMlFn>,
        out_name: &'static CStr,
    },
    FrontCond {
        model: StagedCoreMlFn,
        frames: usize,
    },
    FrontStep {
        model: StagedCoreMlFn,
        frames: usize,
    },
    FixedBatch4D {
        model: StagedCoreMlFn,
        batch_n: usize,
    },
    RecurrentLm {
        decode_1: StagedCoreMlFn,
        verify_8: StagedCoreMlFn,
        capacity: usize,
        has_tap: bool,
        align_attn_cap: Option<usize>,
        slots: Box<Mutex<[Option<Box<LmSlotState>>; RECURRENT_MAX_SLOTS as usize]>>,
    },
    DsparkKvPair {
        draft: StagedCoreMlFn,
        append_n4: StagedCoreMlFn,
        capacity: usize,
        slots: Box<Mutex<[Option<Box<DsparkSlotState>>; RECURRENT_MAX_SLOTS as usize]>>,
    },
}

struct CoreMlCompiledSubgraph {
    subgraph_id: String,
    info: AccelInfo,
    health: Arc<AccelBackendHealth>,
    residency: Arc<CoreMlStageResidency>,
    owned_keys: Vec<CoreMlModelKey>,
    kind: SubgraphKind,
}

impl Drop for CoreMlCompiledSubgraph {
    fn drop(&mut self) {
        self.residency.evict_keys(&self.owned_keys);
    }
}

fn run_with_staged_model<R>(
    staged: &StagedCoreMlFn,
    f: impl FnOnce(&crate::ffi::CoreMlModel) -> Result<R, String>,
) -> Result<R, String> {
    staged
        .with_model(|model| f(model).map_err(TtsError::Internal))
        .map_err(|e| match e {
            TtsError::Internal(msg) => msg,
            other => other.to_string(),
        })
}

fn run_chained_4d(
    models: &[StagedCoreMlFn],
    mut cur_f16: Vec<u16>,
    vm_f16: Option<&[u16]>,
    in_nc: (usize, usize),
    out_nc: (usize, usize),
    out_name: &CStr,
) -> Result<Vec<u16>, String> {
    let (n, c_in) = in_nc;
    let (n_out, c_out) = out_nc;
    let last = models.len() - 1;
    let mut y_f16 = vec![0u16; n_out * c_out];
    let mut mid_f16 = if last > 0 {
        vec![0u16; n * c_in]
    } else {
        Vec::new()
    };
    for (idx, staged) in models.iter().enumerate() {
        run_with_staged_model(staged, |model| {
            let is_last = idx == last;
            let x_t = CoreMlInput::f16(c"x", &[1, c_in as u32, 1, n as u32], &cur_f16)?;
            if let Some(vm) = vm_f16 {
                let c_ins = [
                    x_t,
                    CoreMlInput::f16(c"valid_mask", &[1, 1, 1, n as u32], vm)?,
                ];
                if is_last {
                    let mut c_outs = [CoreMlOutput::f16(
                        out_name,
                        &[1, c_out as u32, 1, n_out as u32],
                        &mut y_f16,
                    )?];
                    model.predict(&c_ins, &mut c_outs)?;
                } else {
                    let mut c_outs = [CoreMlOutput::f16(
                        c"y",
                        &[1, c_in as u32, 1, n as u32],
                        &mut mid_f16,
                    )?];
                    model.predict(&c_ins, &mut c_outs)?;
                    std::mem::swap(&mut cur_f16, &mut mid_f16);
                }
            } else {
                let c_ins = [x_t];
                if is_last {
                    let mut c_outs = [CoreMlOutput::f16(
                        out_name,
                        &[1, c_out as u32, 1, n_out as u32],
                        &mut y_f16,
                    )?];
                    model.predict(&c_ins, &mut c_outs)?;
                } else {
                    let mut c_outs = [CoreMlOutput::f16(
                        c"y",
                        &[1, c_in as u32, 1, n as u32],
                        &mut mid_f16,
                    )?];
                    model.predict(&c_ins, &mut c_outs)?;
                    std::mem::swap(&mut cur_f16, &mut mid_f16);
                }
            }
            Ok(())
        })?;
    }
    Ok(y_f16)
}

impl CompiledSubgraph for CoreMlCompiledSubgraph {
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
        match &self.kind {
            SubgraphKind::Single4D { models } => {
                if inputs.len() != 1 || outputs.len() != 1 {
                    return Err(format!("{}: expected 1 input and 1 output", self.subgraph_id));
                }
                let inp = &inputs[0];
                let out = &mut outputs[0];
                let (n, c_in) = validate_2d(&self.subgraph_id, inp.rank, inp.dims, inp.data.len())?;
                let (n_out, c_out) =
                    validate_2d(&self.subgraph_id, out.rank, out.dims, out.data.len())?;
                let mut x_f16 = vec![0u16; n * c_in];
                pack_2d_f32_to_4d_f16(inp.data, n, c_in, &mut x_f16)?;
                let y_f16 = run_chained_4d(models, x_f16, None, (n, c_in), (n_out, c_out), c"y")?;
                unpack_4d_f16_to_2d_f32(&y_f16, n_out, c_out, out.data)?;
                Ok(())
            }

            SubgraphKind::Masked4D { models, out_name } => {
                let x_in = find_in(inputs, "x")?;
                let vm_in = find_in(inputs, "valid_mask")?;
                if outputs.len() != 1 {
                    return Err(format!("{}: expected 1 output", self.subgraph_id));
                }
                let out = &mut outputs[0];
                let (n, c_in) = validate_2d(&self.subgraph_id, x_in.rank, x_in.dims, x_in.data.len())?;
                validate_valid_mask(&self.subgraph_id, vm_in.rank, vm_in.dims, vm_in.data.len(), n)?;
                let (n_out, c_out) =
                    validate_2d(&self.subgraph_id, out.rank, out.dims, out.data.len())?;
                let mut x_f16 = vec![0u16; n * c_in];
                let mut vm_f16 = vec![0u16; n];
                pack_2d_f32_to_4d_f16(x_in.data, n, c_in, &mut x_f16)?;
                checked_f32_to_f16(vm_in.data, &mut vm_f16)?;
                let y_f16 = run_chained_4d(
                    models,
                    x_f16,
                    Some(&vm_f16),
                    (n, c_in),
                    (n_out, c_out),
                    out_name,
                )?;
                unpack_4d_f16_to_2d_f32(&y_f16, n_out, c_out, out.data)?;
                Ok(())
            }

            SubgraphKind::FrontCond { model, frames } => {
                if inputs.len() != 1 || outputs.len() != 1 {
                    return Err("front_cond: expected 1 input and 1 output".into());
                }
                let f = *frames;
                if f == 0 {
                    return Err("front_cond: frames must be > 0".into());
                }
                let packed = inputs[0].data;
                let src_len = f * LATENT_DIM;
                let mask_off = src_len;
                let mark_off = mask_off + f * DIT_HIDDEN_DIM;
                let mus_off = mark_off + f * DIT_HIDDEN_DIM;
                let expected = mus_off + f * MUSIC_EMB_DIM;
                if packed.len() != expected || outputs[0].data.len() != f * DIT_HIDDEN_DIM {
                    return Err(format!(
                        "front_cond: shape mismatch (in={} exp {expected}, out={} exp {})",
                        packed.len(),
                        outputs[0].data.len(),
                        f * DIT_HIDDEN_DIM
                    ));
                }
                let mut src_f16 = vec![0u16; src_len];
                let mut mask_f16 = vec![0u16; f * DIT_HIDDEN_DIM];
                let mut time_f16 = vec![0u16; f * DIT_HIDDEN_DIM];
                let mut mus_f16 = vec![0u16; f * MUSIC_EMB_DIM];
                pack_2d_f32_to_4d_f16(&packed[..src_len], f, LATENT_DIM, &mut src_f16)?;
                pack_2d_f32_to_4d_f16(
                    &packed[mask_off..mark_off],
                    f,
                    DIT_HIDDEN_DIM,
                    &mut mask_f16,
                )?;
                pack_2d_f32_to_4d_f16(
                    &packed[mark_off..mus_off],
                    f,
                    DIT_HIDDEN_DIM,
                    &mut time_f16,
                )?;
                pack_2d_f32_to_4d_f16(&packed[mus_off..expected], f, MUSIC_EMB_DIM, &mut mus_f16)?;

                let mut out_f16 = vec![0u16; f * DIT_HIDDEN_DIM];
                let c_ins = [
                    CoreMlInput::f16(c"src", &[1, LATENT_DIM as u32, 1, f as u32], &src_f16)?,
                    CoreMlInput::f16(
                        c"mask_emb",
                        &[1, DIT_HIDDEN_DIM as u32, 1, f as u32],
                        &mask_f16,
                    )?,
                    CoreMlInput::f16(
                        c"time_emb",
                        &[1, DIT_HIDDEN_DIM as u32, 1, f as u32],
                        &time_f16,
                    )?,
                    CoreMlInput::f16(
                        c"music_emb",
                        &[1, MUSIC_EMB_DIM as u32, 1, f as u32],
                        &mus_f16,
                    )?,
                ];
                let mut c_outs = [CoreMlOutput::f16(
                    c"audio_base",
                    &[1, DIT_HIDDEN_DIM as u32, 1, f as u32],
                    &mut out_f16,
                )?];
                run_with_staged_model(model, |m| {
                    m.predict(&c_ins, &mut c_outs)?;
                    Ok(())
                })?;
                unpack_4d_f16_to_2d_f32(&out_f16, f, DIT_HIDDEN_DIM, outputs[0].data)?;
                Ok(())
            }

            SubgraphKind::FrontStep { model, frames } => {
                if inputs.len() != 1 || outputs.len() != 1 {
                    return Err("front_step: expected 1 input and 1 output".into());
                }
                let f = *frames;
                if f == 0 {
                    return Err("front_step: frames must be > 0".into());
                }
                let packed = inputs[0].data;
                let x_len = f * LATENT_DIM;
                if packed.len() != x_len + 256 || outputs[0].data.len() != (1 + f) * DIT_HIDDEN_DIM
                {
                    return Err("front_step: buffer length mismatch".into());
                }
                let mut x_f16 = vec![0u16; x_len];
                let mut t_f16 = vec![0u16; 256];
                pack_2d_f32_to_4d_f16(&packed[..x_len], f, LATENT_DIM, &mut x_f16)?;
                checked_f32_to_f16(&packed[x_len..x_len + 256], &mut t_f16)?;
                let mut trow_f16 = vec![0u16; DIT_HIDDEN_DIM];
                let mut dx_f16 = vec![0u16; f * DIT_HIDDEN_DIM];
                let c_ins = [
                    CoreMlInput::f16(c"x_lat", &[1, LATENT_DIM as u32, 1, f as u32], &x_f16)?,
                    CoreMlInput::f16(c"time_256", &[1, 256, 1, 1], &t_f16)?,
                ];
                let mut c_outs = [
                    CoreMlOutput::f16(
                        c"t_row",
                        &[1, DIT_HIDDEN_DIM as u32, 1, 1],
                        &mut trow_f16,
                    )?,
                    CoreMlOutput::f16(
                        c"dx",
                        &[1, DIT_HIDDEN_DIM as u32, 1, f as u32],
                        &mut dx_f16,
                    )?,
                ];
                run_with_staged_model(model, |m| {
                    m.predict(&c_ins, &mut c_outs)?;
                    Ok(())
                })?;
                let out_slice = &mut outputs[0].data;
                checked_f16_to_f32(&trow_f16, &mut out_slice[..DIT_HIDDEN_DIM])?;
                unpack_4d_f16_to_2d_f32(
                    &dx_f16,
                    f,
                    DIT_HIDDEN_DIM,
                    &mut out_slice[DIT_HIDDEN_DIM..],
                )?;
                Ok(())
            }

            SubgraphKind::FixedBatch4D { model, batch_n } => {
                if inputs.len() != 1 || outputs.len() != 1 {
                    return Err(format!("{}: expected 1 input and 1 output", self.subgraph_id));
                }
                let inp = &inputs[0];
                let out = &mut outputs[0];
                let (n, c_in) = validate_2d(&self.subgraph_id, inp.rank, inp.dims, inp.data.len())?;
                let (n_out, c_out) =
                    validate_2d(&self.subgraph_id, out.rank, out.dims, out.data.len())?;
                let fn_n = *batch_n;
                if n != n_out || (n > fn_n && n != fn_n * 2) {
                    return Err(format!(
                        "{}: unsupported batch n={n} (expected 1..={fn_n} or {}, out_rows={n_out})",
                        self.subgraph_id,
                        fn_n * 2
                    ));
                }
                run_with_staged_model(model, |model| {
                    let mut x_pad = if n < fn_n {
                        vec![0.0f32; fn_n * c_in]
                    } else {
                        Vec::new()
                    };
                    let mut y_pad = if n < fn_n {
                        vec![0.0f32; fn_n * c_out]
                    } else {
                        Vec::new()
                    };
                    let mut x_f16 = vec![0u16; fn_n * c_in];
                    let mut y_f16 = vec![0u16; fn_n * c_out];
                    let mut off = 0usize;
                    while off < n {
                        let take = (n - off).min(fn_n);
                        if take == fn_n {
                            pack_2d_f32_to_4d_f16(
                                &inp.data[off * c_in..(off + fn_n) * c_in],
                                fn_n,
                                c_in,
                                &mut x_f16,
                            )?;
                        } else {
                            x_pad.fill(0.0);
                            x_pad[..take * c_in]
                                .copy_from_slice(&inp.data[off * c_in..(off + take) * c_in]);
                            pack_2d_f32_to_4d_f16(&x_pad, fn_n, c_in, &mut x_f16)?;
                        }
                        let c_ins = [CoreMlInput::f16(
                            c"x",
                            &[1, c_in as u32, 1, fn_n as u32],
                            &x_f16,
                        )?];
                        let mut c_outs = [CoreMlOutput::f16(
                            c"y",
                            &[1, c_out as u32, 1, fn_n as u32],
                            &mut y_f16,
                        )?];
                        model.predict(&c_ins, &mut c_outs)?;
                        if take == fn_n {
                            unpack_4d_f16_to_2d_f32(
                                &y_f16,
                                fn_n,
                                c_out,
                                &mut out.data[off * c_out..(off + fn_n) * c_out],
                            )?;
                        } else {
                            unpack_4d_f16_to_2d_f32(&y_f16, fn_n, c_out, &mut y_pad)?;
                            out.data[off * c_out..(off + take) * c_out]
                                .copy_from_slice(&y_pad[..take * c_out]);
                        }
                        off += take;
                    }
                    Ok(())
                })?;
                Ok(())
            }

            SubgraphKind::RecurrentLm {
                decode_1,
                verify_8,
                capacity,
                has_tap,
                align_attn_cap,
                slots,
            } => self.run_recurrent_lm(
                decode_1, verify_8, *capacity, *has_tap, *align_attn_cap, slots, inputs, outputs, params,
            ),

            SubgraphKind::DsparkKvPair {
                draft,
                append_n4,
                capacity,
                slots,
            } => self.run_dspark_kv_pair(draft, append_n4, *capacity, slots, inputs, outputs, params),
        }
    }
}

impl CoreMlCompiledSubgraph {
    fn check_lm_step_outputs_finite(
        st: &LmSlotState,
        step: usize,
        check_trace: bool,
        check_tap: bool,
        check_align_cap: Option<usize>,
    ) -> Result<(), String> {
        check_f16_slice_finite("lm.hidden_out", &st.ho_f16[..step * LM_WIDTH])
            .map_err(|e| e.to_string())?;
        for l in 0..LM_GDN_LAYERS {
            check_f16_slice_finite("lm.co", &st.co[l]).map_err(|e| e.to_string())?;
            check_f16_slice_finite("lm.go", &st.go[l]).map_err(|e| e.to_string())?;
        }
        check_f16_slice_finite("lm.k_new", &st.k_new[..2 * step * 256])
            .map_err(|e| e.to_string())?;
        check_f16_slice_finite("lm.v_new", &st.v_new[..2 * step * 256])
            .map_err(|e| e.to_string())?;
        if check_trace {
            check_f16_slice_finite("lm.gdn_trace", &st.trace_f16).map_err(|e| e.to_string())?;
        }
        if check_tap {
            check_f16_slice_finite("lm.tap_out", &st.tap_f16[..step * LM_WIDTH])
                .map_err(|e| e.to_string())?;
        }
        if let Some(cap) = check_align_cap {
            check_f16_slice_finite("lm.align_attn", &st.align_f16[..step * cap])
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_recurrent_lm_tx(
        slot_opt: &mut Option<Box<LmSlotState>>,
        capacity: usize,
        pos: usize,
        n: usize,
        step: usize,
        is_verify: bool,
        has_tap: bool,
        align_attn_cap: Option<usize>,
        h_data: &[f32],
        c_data: &[f32],
        ctrl_w: usize,
        gdn_ov: Option<&[f32]>,
        outputs: &mut [TensorOut],
        mut predict_step: impl FnMut(&mut LmSlotState, usize, bool, Option<&([Vec<u16>; LM_GDN_LAYERS], [Vec<u16>; LM_GDN_LAYERS])>, bool, bool) -> Result<(), String>,
    ) -> Result<(), String> {
        let wants_trace = outputs.iter().any(|o| o.name.to_str().ok() == Some("gdn_trace"));
        let wants_tap = outputs.iter().any(|o| o.name.to_str().ok() == Some("tap_out"));
        let wants_align = outputs.iter().any(|o| o.name.to_str().ok() == Some("align_attn"));
        let ov_bufs = match gdn_ov {
            Some(ov) => {
                let mut ov_c = std::array::from_fn(|_| vec![0u16; LM_CONV_ELEMS]);
                let mut ov_g = std::array::from_fn(|_| vec![0u16; LM_GDN_STATE_ELEMS]);
                unpack_gdn_override_to_ane_f16(ov, &mut ov_c, &mut ov_g)?;
                Some((ov_c, ov_g))
            }
            None => None,
        };

        let had_existing = slot_opt.is_some();
        let st = slot_opt.get_or_insert_with(|| Box::new(LmSlotState::new(capacity, align_attn_cap)));
        let mask_w = capacity + step;
        let mut committed_any = false;
        let mut off = 0usize;
        while off < n {
            if let Err(err) = (|| -> Result<(), String> {
                pack_2d_f32_to_4d_f16(
                    &h_data[off * LM_WIDTH..(off + step) * LM_WIDTH],
                    step,
                    LM_WIDTH,
                    &mut st.x_f16[..step * LM_WIDTH],
                )?;
                if n == step {
                    unpack_lm_ctrl_to_f16(
                        c_data,
                        step,
                        ctrl_w,
                        capacity,
                        &mut st.rcos[..step * 32],
                        &mut st.rsin[..step * 32],
                        &mut st.mask[..step * mask_w],
                    )?;
                } else {
                    unpack_lm_ctrl_chunk_to_f16(
                        c_data,
                        ctrl_w,
                        capacity,
                        pos,
                        off,
                        step,
                        &mut st.rcos[..step * 32],
                        &mut st.rsin[..step * 32],
                        &mut st.mask[..step * mask_w],
                    )?;
                }
                let use_zero_state = off == 0 && pos == 0 && had_existing;
                let step_ov = if off == 0 { ov_bufs.as_ref() } else { None };
                predict_step(st, step, use_zero_state, step_ov, is_verify && has_tap, wants_align)?;
                Self::check_lm_step_outputs_finite(
                    st,
                    step,
                    is_verify && wants_trace,
                    is_verify && has_tap && wants_tap,
                    wants_align.then_some(align_attn_cap).flatten(),
                )?;
                Ok(())
            })() {
                if committed_any || !had_existing {
                    // Never leave half-committed multi-chunk state or an empty fresh allocation.
                    *slot_opt = None;
                }
                return Err(err);
            }

            // Transactional commit: only reached after prediction and finiteness validation pass.
            if off == 0 && pos == 0 && had_existing {
                st.zero();
            }
            std::mem::swap(&mut st.c, &mut st.co);
            std::mem::swap(&mut st.g, &mut st.go);
            scatter_lm_kv_f16(
                &st.k_new[..2 * step * 256],
                &st.v_new[..2 * step * 256],
                &mut st.k,
                &mut st.v,
                capacity,
                pos + off,
                step,
            )?;
            committed_any = true;

            for out in outputs.iter_mut() {
                match out.name.to_str().ok() {
                    Some("hidden_out") => {
                        unpack_4d_f16_to_2d_f32(
                            &st.ho_f16[..step * LM_WIDTH],
                            step,
                            LM_WIDTH,
                            &mut out.data[off * LM_WIDTH..(off + step) * LM_WIDTH],
                        )?;
                    }
                    Some("tap_out") => {
                        unpack_4d_f16_to_2d_f32(
                            &st.tap_f16[..step * LM_WIDTH],
                            step,
                            LM_WIDTH,
                            &mut out.data[off * LM_WIDTH..(off + step) * LM_WIDTH],
                        )?;
                    }
                    Some("align_attn") => {
                        let cap = align_attn_cap
                            .ok_or_else(|| "align_attn unavailable".to_string())?;
                        checked_f16_to_f32(
                            &st.align_f16[..step * cap],
                            &mut out.data[off * cap..(off + step) * cap],
                        )?;
                    }
                    _ => {}
                }
            }
            off += step;
        }

        for out in outputs.iter_mut() {
            match out.name.to_str().ok() {
                Some("hidden_out") | Some("tap_out") | Some("align_attn") => {}
                Some("gdn_out") => pack_ane_f16_to_gdn_out(&st.c, &st.g, out.data)?,
                Some("gdn_trace") => checked_f16_to_f32(&st.trace_f16, out.data)?,
                other => return Err(format!("unexpected LM output {other:?}")),
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dspark_append_tx(
        slot_opt: &mut Option<Box<DsparkSlotState>>,
        capacity: usize,
        pos: usize,
        taps_data: &[f32],
        rope_data: &[f32],
        total_n: usize,
        mut predict_chunk: impl FnMut(&[u16], &[u16], &[u16], &mut [u16], &mut [u16]) -> Result<(), String>,
    ) -> Result<(), String> {
        let had_existing = slot_opt.is_some();
        let st = slot_opt.get_or_insert_with(|| Box::new(DsparkSlotState::new(capacity)));
        let multi_chunk = total_n > DSPARK_APPEND_CHUNK;
        let mut staged: Vec<(Vec<u16>, Vec<u16>, usize)> = Vec::new();
        let mut done = 0usize;

        while done < total_n {
            let take = (total_n - done).min(DSPARK_APPEND_CHUNK);
            if let Err(err) = (|| -> Result<(), String> {
                let taps_slice =
                    &taps_data[done * DSPARK_TAP_TOTAL_DIM..(done + take) * DSPARK_TAP_TOTAL_DIM];
                let rope_slice =
                    &rope_data[done * DSPARK_HEAD_DIM..(done + take) * DSPARK_HEAD_DIM];
                if take == DSPARK_APPEND_CHUNK {
                    pack_2d_f32_to_4d_f16(
                        taps_slice,
                        DSPARK_APPEND_CHUNK,
                        DSPARK_TAP_TOTAL_DIM,
                        &mut st.taps_f16,
                    )?;
                } else {
                    st.taps_pad.fill(0.0);
                    st.taps_pad[..take * DSPARK_TAP_TOTAL_DIM].copy_from_slice(taps_slice);
                    pack_2d_f32_to_4d_f16(
                        &st.taps_pad,
                        DSPARK_APPEND_CHUNK,
                        DSPARK_TAP_TOTAL_DIM,
                        &mut st.taps_f16,
                    )?;
                }
                st.app_rcos.fill(0);
                st.app_rsin.fill(0);
                for r in 0..take {
                    let row = &rope_slice[r * DSPARK_HEAD_DIM..(r + 1) * DSPARK_HEAD_DIM];
                    checked_f32_to_f16(&row[..128], &mut st.app_rcos[r * 128..(r + 1) * 128])?;
                    checked_f32_to_f16(&row[128..256], &mut st.app_rsin[r * 128..(r + 1) * 128])?;
                }
                predict_chunk(
                    &st.taps_f16,
                    &st.app_rcos,
                    &st.app_rsin,
                    &mut st.k_new,
                    &mut st.v_new,
                )?;
                check_dspark_kv_valid_rows_finite(
                    "dspark_append.k_new",
                    &st.k_new,
                    take,
                    DSPARK_APPEND_CHUNK,
                )
                .map_err(|e| e.to_string())?;
                check_dspark_kv_valid_rows_finite(
                    "dspark_append.v_new",
                    &st.v_new,
                    take,
                    DSPARK_APPEND_CHUNK,
                )
                .map_err(|e| e.to_string())?;
                if multi_chunk {
                    staged.push((st.k_new.clone(), st.v_new.clone(), take));
                }
                Ok(())
            })() {
                if !had_existing {
                    *slot_opt = None;
                }
                return Err(err);
            }
            done += take;
        }

        // All chunks predicted and validated: commit atomically to persistent KV.
        if pos == 0 && had_existing {
            st.zero();
        }
        if multi_chunk {
            let mut offset = 0usize;
            for (kc, vc, take) in &staged {
                scatter_dspark_kv_f16(
                    kc,
                    vc,
                    &mut st.k,
                    &mut st.v,
                    capacity,
                    pos + offset,
                    DSPARK_APPEND_CHUNK,
                    *take,
                )?;
                offset += *take;
            }
        } else {
            scatter_dspark_kv_f16(
                &st.k_new,
                &st.v_new,
                &mut st.k,
                &mut st.v,
                capacity,
                pos,
                DSPARK_APPEND_CHUNK,
                total_n,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_recurrent_lm(
        &self,
        decode_1: &StagedCoreMlFn,
        verify_8: &StagedCoreMlFn,
        capacity: usize,
        has_tap: bool,
        align_attn_cap: Option<usize>,
        slots: &Mutex<[Option<Box<LmSlotState>>; RECURRENT_MAX_SLOTS as usize]>,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        params: &AccelRunParams,
    ) -> Result<(), String> {
        let (slot_idx, pos) = decode_slot_pos(params.seq_pos);
        if slot_idx >= RECURRENT_MAX_SLOTS as usize {
            return Err(format!("{}: invalid slot {slot_idx}", self.subgraph_id));
        }
        let h_in = find_in(inputs, "hidden_in")?;
        let c_in = find_in(inputs, "ctrl_in")?;
        let gdn_ov = find_in_opt(inputs, "gdn_in");
        let (n, h_dim) = validate_2d(&self.subgraph_id, h_in.rank, h_in.dims, h_in.data.len())?;
        let (ctrl_n, ctrl_w) =
            validate_2d(&self.subgraph_id, c_in.rank, c_in.dims, c_in.data.len())?;
        if h_dim != LM_WIDTH || ctrl_n != n || pos.checked_add(n).is_none_or(|e| e > capacity) {
            return Err(format!(
                "{}: invalid LM call n={n} ctrl_n={ctrl_n} h={h_dim} pos={pos} cap={capacity}",
                self.subgraph_id
            ));
        }
        let (step, lazy_model, is_verify) = match n {
            1 => (1usize, decode_1, false),
            8 | 16 => (8usize, verify_8, true),
            _ => return Err(format!("{}: unsupported LM n={n}", self.subgraph_id)),
        };
        for out in outputs.iter() {
            match out.name.to_str().ok() {
                Some("hidden_out") => {
                    let (on, oh) = validate_2d("hidden_out", out.rank, out.dims, out.data.len())?;
                    if on != n || oh != LM_WIDTH {
                        return Err(format!("{}: hidden_out shape mismatch", self.subgraph_id));
                    }
                }
                Some("tap_out") => {
                    if !is_verify || !has_tap {
                        return Err(format!("{}: tap_out unavailable", self.subgraph_id));
                    }
                    let (on, oh) = validate_2d("tap_out", out.rank, out.dims, out.data.len())?;
                    if on != n || oh != LM_WIDTH {
                        return Err(format!("{}: tap_out shape mismatch", self.subgraph_id));
                    }
                }
                Some("gdn_out") => {
                    if out.data.len() != LM_GDN_SHARD_ELEMS {
                        return Err(format!("{}: gdn_out len mismatch", self.subgraph_id));
                    }
                }
                Some("gdn_trace") => {
                    if n != 8 || out.data.len() != DSPARK_TRACE_ROWS_PER_SHARD * 128 {
                        return Err(format!("{}: gdn_trace shape mismatch", self.subgraph_id));
                    }
                }
                Some("align_attn") => {
                    let cap = align_attn_cap
                        .ok_or_else(|| format!("{}: align_attn unavailable", self.subgraph_id))?;
                    let (on, oc) = validate_2d("align_attn", out.rank, out.dims, out.data.len())?;
                    if on != n || oc != cap {
                        return Err(format!("{}: align_attn shape mismatch", self.subgraph_id));
                    }
                }
                other => {
                    return Err(format!("{}: unexpected output {other:?}", self.subgraph_id));
                }
            }
        }
        run_with_staged_model(lazy_model, |model| {
            let mut guard = slots
                .lock()
                .map_err(|_| "LM slot lock poisoned".to_string())?;
            let cap_u = capacity as u32;
            let res = Self::run_recurrent_lm_tx(
            &mut guard[slot_idx],
            capacity,
            pos,
            n,
            step,
            is_verify,
            has_tap,
            align_attn_cap,
            h_in.data,
            c_in.data,
            ctrl_w,
            gdn_ov.map(|ov| ov.data),
            outputs,
            |st, step, use_zero_state, step_ov, with_tap, wants_align| {
                let step_u = step as u32;
                let mask_w = capacity + step;
                let zero_c;
                let zero_g;
                let zero_kv;
                let (c0, c1, c2, g0, g1, g2) = if let Some((ov_c, ov_g)) = step_ov {
                    (
                        ov_c[0].as_slice(),
                        ov_c[1].as_slice(),
                        ov_c[2].as_slice(),
                        ov_g[0].as_slice(),
                        ov_g[1].as_slice(),
                        ov_g[2].as_slice(),
                    )
                } else if use_zero_state {
                    zero_c = vec![0u16; LM_CONV_ELEMS];
                    zero_g = vec![0u16; LM_GDN_STATE_ELEMS];
                    (
                        zero_c.as_slice(),
                        zero_c.as_slice(),
                        zero_c.as_slice(),
                        zero_g.as_slice(),
                        zero_g.as_slice(),
                        zero_g.as_slice(),
                    )
                } else {
                    (
                        st.c[0].as_slice(),
                        st.c[1].as_slice(),
                        st.c[2].as_slice(),
                        st.g[0].as_slice(),
                        st.g[1].as_slice(),
                        st.g[2].as_slice(),
                    )
                };
                let (k_in, v_in) = if use_zero_state {
                    zero_kv = vec![0u16; 2 * capacity * 256];
                    (zero_kv.as_slice(), zero_kv.as_slice())
                } else {
                    (st.k.as_slice(), st.v.as_slice())
                };

                // Stack-allocated input/output descriptor arrays (zero per-step heap alloc).
                let c_ins = [
                    CoreMlInput::f16(
                        c"hidden_in",
                        &[1, LM_WIDTH as u32, 1, step_u],
                        &st.x_f16[..step * LM_WIDTH],
                    )?,
                    CoreMlInput::f16(c"rope_cos", &[1, step_u, 32], &st.rcos[..step * 32])?,
                    CoreMlInput::f16(c"rope_sin", &[1, step_u, 32], &st.rsin[..step * 32])?,
                    CoreMlInput::f16(
                        c"attn_mask",
                        &[1, step_u, mask_w as u32],
                        &st.mask[..step * mask_w],
                    )?,
                    CoreMlInput::f16(c"c0", &[1, LM_CONV_WIDTH as u32, 1, LM_CONV_TAPS as u32], c0)?,
                    CoreMlInput::f16(c"c1", &[1, LM_CONV_WIDTH as u32, 1, LM_CONV_TAPS as u32], c1)?,
                    CoreMlInput::f16(c"c2", &[1, LM_CONV_WIDTH as u32, 1, LM_CONV_TAPS as u32], c2)?,
                    CoreMlInput::f16(c"g0", &[16, 128, 128], g0)?,
                    CoreMlInput::f16(c"g1", &[16, 128, 128], g1)?,
                    CoreMlInput::f16(c"g2", &[16, 128, 128], g2)?,
                    CoreMlInput::f16(c"k_in", &[2, cap_u, 256], k_in)?,
                    CoreMlInput::f16(c"v_in", &[2, cap_u, 256], v_in)?,
                ];

                let [co0, co1, co2] = &mut st.co;
                let [go0, go1, go2] = &mut st.go;
                let o_hidden = CoreMlOutput::f16(
                    c"hidden_out",
                    &[1, LM_WIDTH as u32, 1, step_u],
                    &mut st.ho_f16[..step * LM_WIDTH],
                )?;
                let o_co0 = CoreMlOutput::f16(
                    c"co0",
                    &[1, LM_CONV_WIDTH as u32, 1, LM_CONV_TAPS as u32],
                    co0,
                )?;
                let o_co1 = CoreMlOutput::f16(
                    c"co1",
                    &[1, LM_CONV_WIDTH as u32, 1, LM_CONV_TAPS as u32],
                    co1,
                )?;
                let o_co2 = CoreMlOutput::f16(
                    c"co2",
                    &[1, LM_CONV_WIDTH as u32, 1, LM_CONV_TAPS as u32],
                    co2,
                )?;
                let o_go0 = CoreMlOutput::f16(c"go0", &[16, 128, 128], go0)?;
                let o_go1 = CoreMlOutput::f16(c"go1", &[16, 128, 128], go1)?;
                let o_go2 = CoreMlOutput::f16(c"go2", &[16, 128, 128], go2)?;
                let o_kn =
                    CoreMlOutput::f16(c"k_new", &[2, step_u, 256], &mut st.k_new[..2 * step * 256])?;
                let o_vn =
                    CoreMlOutput::f16(c"v_new", &[2, step_u, 256], &mut st.v_new[..2 * step * 256])?;

                let with_align = align_attn_cap.filter(|_| wants_align);
                match (is_verify, with_tap, with_align) {
                    (false, _, None) => {
                        let mut c_outs = [o_hidden, o_co0, o_co1, o_co2, o_go0, o_go1, o_go2, o_kn, o_vn];
                        model.predict_no_flush(&c_ins, &mut c_outs)?;
                    }
                    (false, _, Some(cap)) => {
                        let o_al = CoreMlOutput::f16(
                            c"align_attn",
                            &[1, 1, step_u, cap as u32],
                            &mut st.align_f16[..step * cap],
                        )?;
                        let mut c_outs = [o_hidden, o_co0, o_co1, o_co2, o_go0, o_go1, o_go2, o_kn, o_vn, o_al];
                        model.predict_no_flush(&c_ins, &mut c_outs)?;
                    }
                    (true, false, None) => {
                        let o_tr = CoreMlOutput::f16(
                            c"gdn_trace",
                            &[DSPARK_TRACE_ROWS_PER_SHARD as u32, 128],
                            &mut st.trace_f16,
                        )?;
                        let mut c_outs = [o_hidden, o_co0, o_co1, o_co2, o_go0, o_go1, o_go2, o_kn, o_vn, o_tr];
                        model.predict_no_flush(&c_ins, &mut c_outs)?;
                    }
                    (true, false, Some(cap)) => {
                        let o_tr = CoreMlOutput::f16(
                            c"gdn_trace",
                            &[DSPARK_TRACE_ROWS_PER_SHARD as u32, 128],
                            &mut st.trace_f16,
                        )?;
                        let o_al = CoreMlOutput::f16(
                            c"align_attn",
                            &[1, 1, step_u, cap as u32],
                            &mut st.align_f16[..step * cap],
                        )?;
                        let mut c_outs = [o_hidden, o_co0, o_co1, o_co2, o_go0, o_go1, o_go2, o_kn, o_vn, o_tr, o_al];
                        model.predict_no_flush(&c_ins, &mut c_outs)?;
                    }
                    (true, true, None) => {
                        let o_tr = CoreMlOutput::f16(
                            c"gdn_trace",
                            &[DSPARK_TRACE_ROWS_PER_SHARD as u32, 128],
                            &mut st.trace_f16,
                        )?;
                        let o_tap = CoreMlOutput::f16(
                            c"tap_out",
                            &[1, LM_WIDTH as u32, 1, step_u],
                            &mut st.tap_f16[..step * LM_WIDTH],
                        )?;
                        let mut c_outs = [o_hidden, o_co0, o_co1, o_co2, o_go0, o_go1, o_go2, o_kn, o_vn, o_tr, o_tap];
                        model.predict_no_flush(&c_ins, &mut c_outs)?;
                    }
                    (true, true, Some(cap)) => {
                        let o_tr = CoreMlOutput::f16(
                            c"gdn_trace",
                            &[DSPARK_TRACE_ROWS_PER_SHARD as u32, 128],
                            &mut st.trace_f16,
                        )?;
                        let o_tap = CoreMlOutput::f16(
                            c"tap_out",
                            &[1, LM_WIDTH as u32, 1, step_u],
                            &mut st.tap_f16[..step * LM_WIDTH],
                        )?;
                        let o_al = CoreMlOutput::f16(
                            c"align_attn",
                            &[1, 1, step_u, cap as u32],
                            &mut st.align_f16[..step * cap],
                        )?;
                        let mut c_outs = [o_hidden, o_co0, o_co1, o_co2, o_go0, o_go1, o_go2, o_kn, o_vn, o_tr, o_tap, o_al];
                        model.predict_no_flush(&c_ins, &mut c_outs)?;
                    }
                }
                Ok(())
            },
        );
            drop(guard);
            model.flush_perf_if_due();
            res
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dspark_kv_pair(
        &self,
        draft: &StagedCoreMlFn,
        append_n4: &StagedCoreMlFn,
        capacity: usize,
        slots: &Mutex<[Option<Box<DsparkSlotState>>; RECURRENT_MAX_SLOTS as usize]>,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        params: &AccelRunParams,
    ) -> Result<(), String> {
        let (slot_idx, pos) = decode_slot_pos(params.seq_pos);
        if slot_idx >= RECURRENT_MAX_SLOTS as usize {
            return Err(format!("dspark_draft: invalid slot {slot_idx}"));
        }

        // Validate inputs and lazily load `append_n4` BEFORE acquiring `slots.lock()` so model
        // open / E5RT compilation never runs under the slot mutex (short-lock discipline).
        if let Some(taps_in) = find_in_opt(inputs, "taps_in") {
            let rope_in = find_in(inputs, "rope_in")?;
            let (total_n, t_dim) = validate_2d(
                "dspark_append.taps_in",
                taps_in.rank,
                taps_in.dims,
                taps_in.data.len(),
            )?;
            let (rope_n, r_dim) = validate_2d(
                "dspark_append.rope_in",
                rope_in.rank,
                rope_in.dims,
                rope_in.data.len(),
            )?;
            if rope_n != total_n
                || t_dim != DSPARK_TAP_TOTAL_DIM
                || r_dim != DSPARK_HEAD_DIM
                || pos.checked_add(total_n).is_none_or(|e| e > capacity)
            {
                return Err(format!("dspark_append: invalid shape n={total_n} pos={pos}"));
            }
            return run_with_staged_model(append_n4, |model| {
                let mut guard = slots
                    .lock()
                    .map_err(|_| "DSpark slot lock poisoned".to_string())?;
                let res = Self::run_dspark_append_tx(
                    &mut guard[slot_idx],
                    capacity,
                    pos,
                    taps_in.data,
                    rope_in.data,
                    total_n,
                    |taps_f16, rcos, rsin, k_new, v_new| {
                        let c_u = DSPARK_APPEND_CHUNK as u32;
                        let c_ins = [
                            CoreMlInput::f16(
                                c"taps_in",
                                &[1, DSPARK_TAP_TOTAL_DIM as u32, 1, c_u],
                                taps_f16,
                            )?,
                            CoreMlInput::f16(c"rope_cos", &[1, c_u, 128], rcos)?,
                            CoreMlInput::f16(c"rope_sin", &[1, c_u, 128], rsin)?,
                        ];
                        let mut c_outs = [
                            CoreMlOutput::f16(
                                c"k_new",
                                &[5, 2, c_u, DSPARK_HEAD_DIM as u32],
                                k_new,
                            )?,
                            CoreMlOutput::f16(
                                c"v_new",
                                &[5, 2, c_u, DSPARK_HEAD_DIM as u32],
                                v_new,
                            )?,
                        ];
                        model.predict_no_flush(&c_ins, &mut c_outs)?;
                        Ok(())
                    },
                );
                drop(guard);
                model.flush_perf_if_due();
                res
            });
        }

        let h_in = find_in(inputs, "hidden_in")?;
        let c_in = find_in(inputs, "ctrl_in")?;
        if outputs.len() != 1 {
            return Err("dspark_draft: expected 1 output".into());
        }
        let (n, h_dim) = validate_2d("dspark_draft.hidden_in", h_in.rank, h_in.dims, h_in.data.len())?;
        let (cn, ctrl_w) = validate_2d("dspark_draft.ctrl_in", c_in.rank, c_in.dims, c_in.data.len())?;
        let (on, oh) = validate_2d(
            "dspark_draft.hidden_out",
            outputs[0].rank,
            outputs[0].dims,
            outputs[0].data.len(),
        )?;
        if n != 8 || h_dim != LM_WIDTH || cn != n || on != n || oh != LM_WIDTH {
            return Err(format!("dspark_draft: invalid shape n={n} h={h_dim} out=({on},{oh})"));
        }
        run_with_staged_model(draft, |draft| {
            let mut guard = slots
                .lock()
                .map_err(|_| "DSpark slot lock poisoned".to_string())?;
            let is_new = guard[slot_idx].is_none();
            let st = guard[slot_idx].get_or_insert_with(|| Box::new(DsparkSlotState::new(capacity)));
            if pos == 0 && !is_new {
                st.zero();
            }
            pack_2d_f32_to_4d_f16(h_in.data, n, LM_WIDTH, &mut st.draft_x_f16)?;
            unpack_dspark_ctrl_to_f16(
                c_in.data,
                n,
                ctrl_w,
                capacity,
                &mut st.draft_rcos,
                &mut st.draft_rsin,
                &mut st.draft_mask,
            )?;
            let n_u = n as u32;
            let cap_u = capacity as u32;
            let c_ins = [
                CoreMlInput::f16(c"hidden_in", &[1, LM_WIDTH as u32, 1, n_u], &st.draft_x_f16)?,
                CoreMlInput::f16(c"rope_cos", &[1, n_u, 128], &st.draft_rcos)?,
                CoreMlInput::f16(c"rope_sin", &[1, n_u, 128], &st.draft_rsin)?,
                CoreMlInput::f16(
                    c"attn_mask",
                    &[1, n_u, (capacity + n) as u32],
                    &st.draft_mask,
                )?,
                CoreMlInput::f16(c"k_in", &[5, 2, cap_u, DSPARK_HEAD_DIM as u32], &st.k)?,
                CoreMlInput::f16(c"v_in", &[5, 2, cap_u, DSPARK_HEAD_DIM as u32], &st.v)?,
            ];
            let mut c_outs = [CoreMlOutput::f16(
                c"hidden_out",
                &[1, LM_WIDTH as u32, 1, n_u],
                &mut st.draft_ho_f16,
            )?];
            draft.predict_no_flush(&c_ins, &mut c_outs)?;
            check_f16_slice_finite("dspark_draft.hidden_out", &st.draft_ho_f16)
                .map_err(|e| e.to_string())?;
            unpack_4d_f16_to_2d_f32(&st.draft_ho_f16, n, LM_WIDTH, outputs[0].data)?;
            drop(guard);
            draft.flush_perf_if_due();
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_subgraph_leaves_lm_slots_unallocated_until_first_use() {
        let dir = std::env::temp_dir().join(format!(
            "voice_apple_coreml_lazy_slots_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let mlc = dir.join("music0.mlmodelc");
        std::fs::create_dir_all(&mlc).unwrap();
        std::fs::write(mlc.join("metadata.json"), br#"{"ok":true}"#).unwrap();

        let backend = CoreMlAccelBackend::new(CoreMlBackendConfig::new(1152, 256));
        let sg = backend
            .open_subgraph_inner("music0", &dir)
            .expect("open_subgraph music0 should stay lazy on non-Apple");
        match &sg.kind {
            SubgraphKind::RecurrentLm { slots, .. } => {
                assert!(
                    slots.lock().unwrap().iter().all(Option::is_none),
                    "LM slots must stay None until first access"
                );
            }
            _ => panic!("expected RecurrentLm subgraph"),
        }
        assert_eq!(sg.subgraph_id(), "music0");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dspark_append_tx_preserves_existing_kv_on_first_or_second_chunk_failure() {
        let cap = 16;
        let mut slot = Some(Box::new(DsparkSlotState::new(cap)));
        slot.as_mut().unwrap().k.fill(0x3800);
        slot.as_mut().unwrap().v.fill(0x3400);
        let orig_k = slot.as_ref().unwrap().k.clone();
        let orig_v = slot.as_ref().unwrap().v.clone();

        let taps = vec![0.25f32; 6 * DSPARK_TAP_TOTAL_DIM];
        let rope = vec![0.5f32; 6 * DSPARK_HEAD_DIM];

        // First chunk fails at pos=0 -> existing KV must NOT be zeroed or altered.
        let mut call = 0usize;
        assert!(CoreMlCompiledSubgraph::run_dspark_append_tx(
            &mut slot,
            cap,
            0,
            &taps,
            &rope,
            6,
            |_, _, _, k_new, v_new| {
                call += 1;
                k_new.fill(0x7E00); // NaN in valid row
                v_new.fill(0x3C00);
                Ok(())
            },
        )
        .is_err());
        assert_eq!(call, 1);
        assert_eq!(slot.as_ref().unwrap().k, orig_k);
        assert_eq!(slot.as_ref().unwrap().v, orig_v);

        // Second chunk fails (take=2) -> first chunk must NOT have been committed.
        call = 0;
        assert!(CoreMlCompiledSubgraph::run_dspark_append_tx(
            &mut slot,
            cap,
            0,
            &taps,
            &rope,
            6,
            |_, _, _, k_new, v_new| {
                call += 1;
                k_new.fill(0x4000);
                v_new.fill(0x4200);
                if call == 2 {
                    k_new[DSPARK_HEAD_DIM] = 0x7C00; // +Inf in valid row 1 of plane 0
                }
                Ok(())
            },
        )
        .is_err());
        assert_eq!(call, 2);
        assert_eq!(slot.as_ref().unwrap().k, orig_k);
        assert_eq!(slot.as_ref().unwrap().v, orig_v);

        // Padding rows containing NaN/Inf on second chunk (take=2) succeed and commit both chunks.
        call = 0;
        assert!(CoreMlCompiledSubgraph::run_dspark_append_tx(
            &mut slot,
            cap,
            0,
            &taps,
            &rope,
            6,
            |_, _, _, k_new, v_new| {
                call += 1;
                k_new.fill(0x4000);
                v_new.fill(0x4200);
                if call == 2 {
                    k_new[2 * DSPARK_HEAD_DIM] = 0x7E00; // padding row 2
                    v_new[3 * DSPARK_HEAD_DIM] = 0xFC00; // padding row 3
                }
                Ok(())
            },
        )
        .is_ok());
        assert_eq!(slot.as_ref().unwrap().k[0], 0x4000);
        assert_eq!(slot.as_ref().unwrap().k[5 * DSPARK_HEAD_DIM], 0x4000);
        assert_eq!(slot.as_ref().unwrap().k[6 * DSPARK_HEAD_DIM], 0);
    }

    #[test]
    fn recurrent_lm_tx_preserves_on_first_chunk_failure_and_invalidates_on_second() {
        let cap = 32;
        let ctrl_w = 64 + cap + 16;
        let h_in = vec![0.25f32; 16 * LM_WIDTH];
        let c_in = vec![0.0f32; 16 * ctrl_w];
        let gdn_ov = vec![0.5f32; LM_GDN_SHARD_ELEMS];

        let mut slot = Some(Box::new(LmSlotState::new(cap, None)));
        slot.as_mut().unwrap().c[0].fill(0x3800);
        slot.as_mut().unwrap().g[0].fill(0x3400);
        slot.as_mut().unwrap().k.fill(0x3200);
        let orig_c0 = slot.as_ref().unwrap().c[0].clone();
        let orig_g0 = slot.as_ref().unwrap().g[0].clone();
        let orig_k = slot.as_ref().unwrap().k.clone();

        // First chunk fails at pos=0 with gdn_override -> original state/KV untouched.
        let mut h_out = vec![0.0f32; 16 * LM_WIDTH];
        let mut outs = [TensorOut::new(c"hidden_out", &mut h_out, 2, [16, LM_WIDTH as u32, 0, 0])];
        let mut saw_ov = false;
        assert!(CoreMlCompiledSubgraph::run_recurrent_lm_tx(
            &mut slot,
            cap,
            0,
            16,
            8,
            true,
            false,
            None,
            &h_in,
            &c_in,
            ctrl_w,
            Some(&gdn_ov),
            &mut outs,
            |st, _step, _zero, ov, _with_tap, wants_align| {
                assert!(!wants_align);
                saw_ov = ov.is_some();
                st.co[0].fill(0x7E00); // NaN
                Ok(())
            },
        )
        .is_err());
        assert!(saw_ov);
        assert_eq!(slot.as_ref().unwrap().c[0], orig_c0);
        assert_eq!(slot.as_ref().unwrap().g[0], orig_g0);
        assert_eq!(slot.as_ref().unwrap().k, orig_k);

        // Second chunk fails -> slot is invalidated (None) so zero half-committed state remains.
        let mut chunk = 0usize;
        assert!(CoreMlCompiledSubgraph::run_recurrent_lm_tx(
            &mut slot,
            cap,
            0,
            16,
            8,
            true,
            false,
            None,
            &h_in,
            &c_in,
            ctrl_w,
            Some(&gdn_ov),
            &mut outs,
            |st, _step, _zero, _ov, _with_tap, _wants_align| {
                chunk += 1;
                st.ho_f16.fill(0x3C00);
                for l in 0..LM_GDN_LAYERS {
                    st.co[l].fill(0x3C00);
                    st.go[l].fill(0x3C00);
                }
                st.k_new.fill(0x3C00);
                st.v_new.fill(0x3C00);
                if chunk == 2 {
                    st.v_new[1] = 0x7C00; // +Inf in chunk 2
                }
                Ok(())
            },
        )
        .is_err());
        assert_eq!(chunk, 2);
        assert!(slot.is_none(), "half-committed LM slot must be invalidated");
    }

    #[test]
    fn check_lm_step_outputs_finite_catches_non_finite_before_commit() {
        let mut st = LmSlotState::new(32, Some(8));
        assert!(CoreMlCompiledSubgraph::check_lm_step_outputs_finite(&st, 8, true, true, Some(8)).is_ok());

        st.go[1][7] = 0x7E00; // quiet NaN
        assert!(CoreMlCompiledSubgraph::check_lm_step_outputs_finite(&st, 8, true, true, None).is_err());
        st.go[1][7] = 0;

        st.k_new[5] = 0x7C00; // +Inf
        assert!(CoreMlCompiledSubgraph::check_lm_step_outputs_finite(&st, 8, false, false, None).is_err());
        st.k_new[5] = 0;

        st.trace_f16[0] = 0xFC00; // -Inf (checked on verify path)
        assert!(CoreMlCompiledSubgraph::check_lm_step_outputs_finite(&st, 8, true, false, None).is_err());
        assert!(CoreMlCompiledSubgraph::check_lm_step_outputs_finite(&st, 8, false, false, None).is_ok());
        st.trace_f16[0] = 0;

        st.align_f16[7] = 0x7E00; // NaN in align_attn
        assert!(CoreMlCompiledSubgraph::check_lm_step_outputs_finite(&st, 8, false, false, Some(8)).is_err());
        assert!(CoreMlCompiledSubgraph::check_lm_step_outputs_finite(&st, 8, false, false, None).is_ok());
    }

    #[test]
    fn recurrent_lm_tx_unpacks_align_attn_f16_to_f32_and_validates_audit() {
        let cap = 32;
        let align_cap = 6usize;
        let ctrl_w = 64 + cap + 16;
        let h_in = vec![0.25f32; 16 * LM_WIDTH];
        let c_in = vec![0.0f32; 16 * ctrl_w];
        let mut h_out = vec![0.0f32; 16 * LM_WIDTH];
        let mut a_out = vec![0.0f32; 16 * align_cap];
        let mut outs = [
            TensorOut::new(c"hidden_out", &mut h_out, 2, [16, LM_WIDTH as u32, 0, 0]),
            TensorOut::new(c"align_attn", &mut a_out, 2, [16, align_cap as u32, 0, 0]),
        ];
        let mut slot = None;
        let mut chunk = 0usize;
        CoreMlCompiledSubgraph::run_recurrent_lm_tx(
            &mut slot, cap, 0, 16, 8, true, false, Some(align_cap),
            &h_in, &c_in, ctrl_w, None, &mut outs,
            |st, step, _zero, _ov, _tap, wants_align| {
                assert!(wants_align);
                chunk += 1;
                st.ho_f16[..step * LM_WIDTH].fill(0x3C00);
                for l in 0..LM_GDN_LAYERS {
                    st.co[l].fill(0x3C00);
                    st.go[l].fill(0x3C00);
                }
                st.k_new[..2 * step * 256].fill(0x3C00);
                st.v_new[..2 * step * 256].fill(0x3C00);
                let base_bits = if chunk == 1 { 0x3800u16 } else { 0x4000u16 }; // 0.5 vs 2.0
                st.align_f16[..step * align_cap].fill(base_bits);
                Ok(())
            },
        ).unwrap();
        assert!(a_out[..8 * align_cap].iter().all(|&v| v == 0.5));
        assert!(a_out[8 * align_cap..].iter().all(|&v| v == 2.0));

        // Zero allocation when align_attn_cap is None.
        assert!(LmSlotState::new(cap, None).align_f16.is_empty());

        // Bundle audit reader validates optional [1, cap] and v8 consistency.
        let dir = std::env::temp_dir().join(format!("voice_apple_coreml_align_audit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(read_lm_align_attn_cap(&dir, "music4", 64).unwrap(), None);
        std::fs::write(dir.join("music4.audit.json"), br#"{"outputs":{"hidden_out":[1,2048]}}"#).unwrap();
        assert_eq!(read_lm_align_attn_cap(&dir, "music4", 64).unwrap(), None);
        std::fs::write(dir.join("music4.audit.json"), br#"{"outputs":{"align_attn":[1,16]},"v8_outputs":{"align_attn":[8,16]}}"#).unwrap();
        assert_eq!(read_lm_align_attn_cap(&dir, "music4", 64).unwrap(), Some(16));
        std::fs::write(dir.join("music4.audit.json"), br#"{"outputs":{"align_attn":[1,16]},"v8_outputs":{"align_attn":[8,12]}}"#).unwrap();
        assert!(read_lm_align_attn_cap(&dir, "music4", 64).is_err());
        std::fs::write(dir.join("music4.audit.json"), br#"{"outputs":{"align_attn":[1,16]},"v8_outputs":{"align_attn":[4,16]}}"#).unwrap();
        assert!(read_lm_align_attn_cap(&dir, "music4", 64).is_err());
        std::fs::write(dir.join("music4.audit.json"), br#"{"outputs":{"align_attn":[1,99]}}"#).unwrap();
        assert!(read_lm_align_attn_cap(&dir, "music4", 64).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn backend_config_locks_ane_and_rejects_malformed_shapes() {
        let cfg = CoreMlBackendConfig::new(1152, 256);
        assert_eq!(cfg.compute_units(), CoreMlComputeUnits::CpuAndNeuralEngine);
        assert_eq!(cfg.max_chain_shards, DEFAULT_MAX_CHAIN_SHARDS);
        let backend = CoreMlAccelBackend::new(cfg);
        assert_eq!(backend.backend_id(), "coreml");
        assert_eq!(backend.target().as_str(), "coreml:ane");
        assert!(!backend.health().is_poisoned());

        // Malformed 1D, zero-dim, and mismatched-length tensors return Err instead of panicking.
        assert!(validate_2d("x", 1, [4, 0, 0, 0], 4).is_err());
        assert!(validate_2d("x", 2, [4, 0, 0, 0], 4).is_err());
        assert!(validate_2d("x", 2, [2, 3, 0, 0], 4).is_err());
        assert_eq!(validate_2d("x", 2, [2, 3, 0, 0], 6).unwrap(), (2, 3));
        // valid_mask accepts [N] and [N, 1], rejecting [N, 2], wrong N, or rank >= 3.
        assert!(validate_valid_mask("dit0", 1, [4, 0, 0, 0], 4, 4).is_ok());
        assert!(validate_valid_mask("dit0", 2, [4, 1, 0, 0], 4, 4).is_ok());
        assert!(validate_valid_mask("dit0", 2, [4, 2, 0, 0], 4, 4).is_err());
        assert!(validate_valid_mask("dit0", 2, [3, 1, 0, 0], 3, 4).is_err());
        assert!(validate_valid_mask("dit0", 3, [4, 1, 1, 0], 4, 4).is_err());
        assert!(validate_valid_mask("dit0", 1, [4, 0, 0, 0], 3, 4).is_err());
    }

    #[test]
    fn open_subgraph_routes_8_cpu_stages_without_mlmodelc_when_sidecar_present() {
        use voice_contract::CancelToken;
        use voice_hal::plugin_abi::AccelPerfHint;

        let dir = std::env::temp_dir().join(format!(
            "voice_apple_coreml_backend_cpu16_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        crate::cpu_stages::tests::write_sparse_full_cpu_stages_qtts(
            &dir.join(CPU_STAGES_FILENAME),
        );

        let fp_ok = [0xAA; 16];
        let fp_bad = [0x5A; 16];
        let backend = CoreMlAccelBackend::new(CoreMlBackendConfig::new(1152, 256));
        // Auto mode: first open with mismatched model_fp MUST fail closed (never opens sidecar).
        assert!(backend
            .open_subgraph("write", &dir, [0u8; 16], PerfHint::Balanced)
            .is_err());
        assert!(backend
            .open_subgraph("write", &dir, fp_bad, PerfHint::Balanced)
            .is_err());

        let cancel = CancelToken::new();
        let params = AccelRunParams::new(1, AccelPerfHint::Balanced);

        // Auto mode: first open with matching model_fp succeeds, populates OnceLock.
        for id in crate::cpu_stages::CPU_HOSTED_SUBGRAPHS {
            let sg = backend
                .open_subgraph(id, &dir, fp_ok, PerfHint::Balanced)
                .unwrap_or_else(|e| panic!("open_subgraph({id}) failed: {e}"));
            assert_eq!(sg.subgraph_id(), *id);
            assert_eq!(sg.backend_name(), "AppleCPU");
        }
        // Auto mode: cache hit with mismatched model_fp MUST still fail closed!
        assert!(backend
            .open_subgraph("write", &dir, [0u8; 16], PerfHint::Balanced)
            .is_err());
        assert!(backend
            .open_subgraph("write", &dir, fp_bad, PerfHint::Balanced)
            .is_err());

        // Execute `write` end-to-end on Linux via the hybrid backend (no CoreML needed).
        let write_sg = backend
            .open_subgraph("write", &dir, fp_ok, PerfHint::Balanced)
            .unwrap();
        let x = vec![0.5f32; LM_WIDTH];
        let mut y = vec![1.0f32; LM_WIDTH];
        write_sg
            .run_guarded(
                "write_test",
                &[TensorIn::new(c"x", &x, 2, [1, LM_WIDTH as u32, 0, 0])],
                &mut [TensorOut::new(c"y", &mut y, 2, [1, LM_WIDTH as u32, 0, 0])],
                &params,
                &cancel,
            )
            .unwrap();
        assert!(y.iter().all(|&v| v == 0.0));

        // Execute `tail` end-to-end on Linux via the hybrid backend (varlen requires valid_mask).
        let tail_sg = backend
            .open_subgraph("tail", &dir, fp_ok, PerfHint::Balanced)
            .unwrap();
        let tx = vec![0.25f32; 4 * DIT_HIDDEN_DIM];
        let tvm = vec![0.0f32, 0.0, 1.0, 1.0];
        let mut ty = vec![1.0f32; 2 * LATENT_DIM];
        tail_sg
            .run_guarded(
                "tail_test",
                &[
                    TensorIn::new(c"x", &tx, 2, [4, DIT_HIDDEN_DIM as u32, 0, 0]),
                    TensorIn::new(c"valid_mask", &tvm, 2, [4, 1, 0, 0]),
                ],
                &mut [TensorOut::new(c"y", &mut ty, 2, [2, LATENT_DIM as u32, 0, 0])],
                &params,
                &cancel,
            )
            .unwrap();
        assert!(ty.iter().all(|&v| v == 0.0));

        // Bound mode reuses the exact validated store handle, rejects mismatched model_fp on
        // first open AND repeated hits, and keeps music0..5 lazy.
        let fp = "aa".repeat(16);
        std::fs::write(
            dir.join("accel_bundle_manifest.json"),
            format!(
                r#"{{"schema_version":1,"backend_id":"coreml","target_tag":"coreml:ane","model_fp":"{fp}","ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16}},"subgraphs":["music0"]}}"#
            ),
        )
        .unwrap();
        let ace_cfg = AceConfig::from_bundle_dir(&dir).unwrap();
        let store = Arc::new(
            CpuStagesStore::open_with_fingerprint(&dir.join(CPU_STAGES_FILENAME), Some(fp_ok))
                .unwrap(),
        );
        let bound_backend = CoreMlAccelBackend::from_ace_config_with_cpu_stages(
            &ace_cfg,
            Some(Arc::clone(&store)),
        );
        assert!(bound_backend.has_bound_cpu_stages());
        // Bound first open with wrong fp fails closed
        assert!(bound_backend
            .open_subgraph("write", &dir, [0u8; 16], PerfHint::Balanced)
            .is_err());
        let w2 = bound_backend
            .open_subgraph("write", &dir, fp_ok, PerfHint::Balanced)
            .unwrap();
        assert_eq!(w2.backend_name(), "AppleCPU");
        // Bound subsequent call with wrong fp fails closed
        assert!(bound_backend
            .open_subgraph("write", &dir, fp_bad, PerfHint::Balanced)
            .is_err());

        // Disabled mode ignores sidecar even if present (never drifts from validated full-ANE mode).
        let disabled_backend = CoreMlAccelBackend::from_ace_config_with_cpu_stages(&ace_cfg, None);
        assert!(!disabled_backend.has_bound_cpu_stages());
        assert!(disabled_backend
            .open_subgraph("write", &dir, fp_ok, PerfHint::Balanced)
            .is_err());

        // Budget verification: build real 16-slot layout on disk and record exact unique
        // `(model_path, function_name)` sets across CPU stages, short/long songs, and tail step.
        let mk_mlc = |name: &str| {
            let p = dir.join(name);
            std::fs::create_dir_all(p.join("weights")).unwrap();
            std::fs::write(p.join("metadata.json"), br#"{"ok":true}"#).unwrap();
            std::fs::write(p.join("weights").join("weight.bin"), b"abcd").unwrap();
        };
        for i in 0..6 {
            mk_mlc(&format!("music{i}.mlmodelc"));
        }
        for name in [
            "head.mlmodelc",
            "head_raw.mlmodelc",
            "dspark_draft.mlmodelc",
            "dspark_append.mlmodelc",
            "dit0_a.mlmodelc",
            "dit0_b.mlmodelc",
            "dit1_a.mlmodelc",
            "dit1_b.mlmodelc",
            "dit2_a.mlmodelc",
            "dit2_b.mlmodelc",
            "vocoder_256.mlmodelc",
        ] {
            mk_mlc(name);
        }
        let m0 = bound_backend
            .open_subgraph_inner("music0", &dir)
            .expect("music0 lazy open");
        assert!(matches!(m0.kind, SubgraphKind::RecurrentLm { .. }));

        let all_subgraphs = [
            "prompt0",
            "prompt1",
            "lyrics0",
            "lyrics1",
            "write",
            "front_cond",
            "front_step",
            "tail",
            "music0",
            "music1",
            "music2",
            "music3",
            "music4",
            "music5",
            "head",
            "head_raw",
            "dspark_draft",
            "dit0",
            "dit1",
            "dit2",
        ];
        let mut steady_fns = std::collections::HashSet::new();
        let mut peak_fns = std::collections::HashSet::new();
        for id in all_subgraphs {
            for k in bound_backend
                .coreml_fn_targets_for(&dir, id, fp_ok, false)
                .unwrap()
            {
                assert!(
                    !crate::cpu_stages::is_cpu_hosted_subgraph(id),
                    "CPU-hosted subgraph `{id}` must produce 0 CoreML targets"
                );
                steady_fns.insert(k);
            }
            for k in bound_backend
                .coreml_fn_targets_for(&dir, id, fp_ok, true)
                .unwrap()
            {
                peak_fns.insert(k);
            }
        }
        // Both short songs (<=128f via decode_128_via_256) and long songs use vocoder_256 only.
        let (v256, v128) = crate::bundle::resolve_vocoder_paths(&dir, true).unwrap();
        assert!(v128.is_none());
        let voc_key = CoreMlFnKey {
            model_path: v256.expect("vocoder_256 present"),
            function_name: None,
        };
        steady_fns.insert(voc_key.clone());
        peak_fns.insert(voc_key);

        assert!(
            steady_fns
                .iter()
                .all(|k| !k.model_path.ends_with("vocoder_128.mlmodelc")),
            "vocoder_128 must never appear in 16-slot hybrid route"
        );
        assert_eq!(
            steady_fns.len(),
            crate::bundle::HYBRID_STEADY_ANE_FUNCTIONS,
            "steady unique ANE (model, fn) count must equal 16"
        );
        assert_eq!(
            peak_fns.len(),
            crate::bundle::HYBRID_PEAK_ANE_FUNCTIONS,
            "peak unique ANE (model, fn) count (with rare tail decode_1) must equal 22"
        );
        assert!(peak_fns.len() <= crate::bundle::HYBRID_PEAK_ANE_FUNCTIONS);

        // Stage assignment check across all CoreML-hosted subgraphs: opening subgraphs creates
        // ZERO live CoreML handles and pins every subgraph to its mutually-exclusive stage.
        assert_eq!(bound_backend.residency().current_stage(), CoreMlStage::Idle);
        assert_eq!(bound_backend.residency().resident_count(), 0);
        let stage_expectations: &[(&str, CoreMlStage)] = &[
            ("music0", CoreMlStage::Lm),
            ("head", CoreMlStage::Lm),
            ("head_raw", CoreMlStage::Lm),
            ("dspark_draft", CoreMlStage::Lm),
            ("dit0", CoreMlStage::Dit),
            ("dit1", CoreMlStage::Dit),
            ("dit2", CoreMlStage::Dit),
        ];
        for (id, expected_stage) in stage_expectations {
            let sg = bound_backend
                .open_subgraph_inner(id, &dir)
                .unwrap_or_else(|e| panic!("open_subgraph_inner({id}) failed: {e}"));
            match &sg.kind {
                SubgraphKind::Single4D { models } | SubgraphKind::Masked4D { models, .. } => {
                    assert!(models.iter().all(|m| m.stage() == *expected_stage));
                }
                SubgraphKind::FrontCond { model, .. }
                | SubgraphKind::FrontStep { model, .. }
                | SubgraphKind::FixedBatch4D { model, .. } => {
                    assert_eq!(model.stage(), *expected_stage);
                }
                SubgraphKind::RecurrentLm {
                    decode_1, verify_8, ..
                } => {
                    assert_eq!(decode_1.stage(), *expected_stage);
                    assert_eq!(verify_8.stage(), *expected_stage);
                }
                SubgraphKind::DsparkKvPair {
                    draft, append_n4, ..
                } => {
                    assert_eq!(draft.stage(), *expected_stage);
                    assert_eq!(append_n4.stage(), *expected_stage);
                }
            }
            drop(sg);
        }
        assert_eq!(bound_backend.residency().current_stage(), CoreMlStage::Idle);
        assert_eq!(bound_backend.residency().resident_count(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
