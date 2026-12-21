//! ACE Music Flash adapter for Bellbird's `EngineRuntime` and ABI v3 plugins.

pub mod assets;
pub mod audio;
pub mod config;
pub mod factory;
pub mod flow;
pub mod frontend;
pub mod music;
pub mod pipeline;
pub mod vk_decoder;

pub use config::AceConfig;
pub use factory::{AceLoadedModel, AceModelFactory, AceMusicRunner};
pub use pipeline::{AceMusicPipeline, GeneratedSong, GeneratedSongInfo, MusicProgress, MusicRequest, MusicStage, StageTimings};

use std::{any::Any, collections::BTreeMap, ffi::CString, path::{Path, PathBuf}, sync::{Arc, Mutex}, time::{SystemTime, UNIX_EPOCH}};

use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::{AccelPluginLibrary, AccelRunParams, TensorIn, TensorOut};
use voice_runtime::{AccelBackend, AccelBackendHealth, AccelTarget, CompiledSubgraph, LoadedModel, MemoryFootprint, NpuPolicy, PerfHint, PluginAccelBackend, ResidencyState};

use config::MAX_TENSOR_LEN;

pub(crate) fn invalid(msg: impl Into<String>) -> TtsError { TtsError::InvalidModel(msg.into()) }

pub fn wall_ms() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64() * 1000.0).unwrap_or(0.0)
}

pub fn load_f32(path: &Path, expected_len: usize) -> Result<Vec<f32>, TtsError> {
    let data = std::fs::read(path).map_err(|e| invalid(format!("read {}: {e}", path.display())))?;
    let expected_bytes = expected_len.checked_mul(4).ok_or_else(|| invalid("byte size overflow"))?;
    if data.len() != expected_bytes {
        return Err(invalid(format!("bad size for {}: {} != {expected_bytes}", path.display(), data.len())));
    }
    Ok(data.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
}

pub fn save_f32(path: &Path, x: &[f32]) -> Result<(), TtsError> {
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).map_err(|e| invalid(format!("write {}: {e}", path.display())))
}

/// Validate a subgraph directory ID, rejecting traversal and unsafe characters.
pub fn validate_subgraph_id(id: &str) -> Result<(), TtsError> {
    if id.is_empty() || id.contains("..") || !id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'.' || c == b'_') {
        return Err(invalid(format!("unsafe subgraph id: {id:?}")));
    }
    Ok(())
}

#[derive(Debug, serde::Deserialize)]
struct Spec {
    source_sha256: String,
    inputs: BTreeMap<String, Vec<u32>>,
    outputs: BTreeMap<String, Vec<u32>>,
    #[serde(default)] pf_inputs: Option<BTreeMap<String, Vec<u32>>>,
    #[serde(default)] pf_outputs: Option<BTreeMap<String, Vec<u32>>>,
    #[serde(default)] pf8_inputs: Option<BTreeMap<String, Vec<u32>>>,
    #[serde(default)] pf8_outputs: Option<BTreeMap<String, Vec<u32>>>,
}

#[derive(Debug, Clone)]
pub(crate) struct Shape { name: CString, rank: u32, dims: [u32; 4], len: usize }

impl Shape {
    pub(crate) fn parse_one(name: &str, d: &[u32]) -> Result<Self, TtsError> {
        if !(1..=4).contains(&d.len()) || d.contains(&0) {
            return Err(invalid("unsupported shape"));
        }
        let len = d.iter().try_fold(1usize, |a, &v| a.checked_mul(v as usize))
            .filter(|&l| l <= MAX_TENSOR_LEN).ok_or_else(|| invalid("oversize tensor shape"))?;
        let mut dims = [0; 4];
        dims[..d.len()].copy_from_slice(d);
        Ok(Self { name: CString::new(name).map_err(|_| invalid("invalid tensor name"))?, rank: d.len() as u32, dims, len })
    }

    pub(crate) fn parse(map: &BTreeMap<String, Vec<u32>>) -> Result<Self, TtsError> {
        let (name, d) = map.first_key_value().ok_or_else(|| invalid("missing tensor"))?;
        if map.len() != 1 {
            return Err(invalid("unsupported shape"));
        }
        Self::parse_one(name, d)
    }

    pub(crate) fn parse_all(map: &BTreeMap<String, Vec<u32>>) -> Result<Vec<Self>, TtsError> {
        if map.is_empty() {
            return Err(invalid("missing input tensor"));
        }
        map.iter().map(|(n, d)| Self::parse_one(n, d)).collect()
    }
}

/// Strictly match caller `(name, slice)` pairs against declared graph input shapes (order-independent).
fn build_multi_tensor_ins<'a>(
    declared: &'a [Shape],
    provided: &[(&str, &'a [f32])],
) -> Result<Vec<TensorIn<'a>>, TtsError> {
    if provided.len() != declared.len() {
        return Err(invalid(format!("expected {} inputs, got {}", declared.len(), provided.len())));
    }
    let mut matched = vec![false; declared.len()];
    let mut out = Vec::with_capacity(declared.len());
    for &(name, data) in provided {
        let idx = declared.iter().position(|s| s.name.to_str().ok() == Some(name))
            .ok_or_else(|| invalid(format!("unexpected input tensor: {name:?}")))?;
        if matched[idx] {
            return Err(invalid(format!("duplicate input tensor: {name:?}")));
        }
        let s = &declared[idx];
        if data.len() != s.len {
            return Err(invalid(format!("input {name:?} length {} != expected {}", data.len(), s.len)));
        }
        matched[idx] = true;
        out.push(TensorIn::new(&s.name, data, s.rank, s.dims));
    }
    Ok(out)
}

/// Return the effective prefill chunk aligned with the QNN plugin's `.pf16.ctx.onnx` auto-loader.
///
/// Only enables 16-row chunked prefill when `<id>.pf16.ctx.onnx` is non-empty on disk,
/// `config_prefill == 16`, and `audit.json`'s `pf_inputs` reports `seq_len == 16`.
/// Otherwise safely falls back to 1-row prefill (the plugin never loads `.pf8.ctx.onnx`).
pub fn resolve_prefill_chunk(
    has_pf16_ctx: bool,
    pf_inputs_seq_len: Option<usize>,
    config_prefill: usize,
) -> usize {
    if has_pf16_ctx && config_prefill == 16 && pf_inputs_seq_len == Some(config_prefill) {
        config_prefill
    } else {
        1
    }
}

fn file_nonempty(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn pf_seq_len(pf_inputs: Option<&BTreeMap<String, Vec<u32>>>, key: Option<&str>) -> Option<usize> {
    let m = pf_inputs?;
    let dims = match key {
        Some(k) => m.get(k)?,
        None if m.len() == 1 => m.values().next()?,
        None => return None,
    };
    dims.first().copied().map(|v| v as usize)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecurrentSpec { hidden_dim: usize, ctrl_dim: usize, capacity: usize, valid_ns: Vec<usize> }

#[derive(Debug, Clone, Copy)]
pub(crate) struct ExpectedRecurrent { pub(crate) capacity: usize, pub(crate) hidden: usize, pub(crate) ctrl_w: usize, pub(crate) prefill: usize }

fn parse_recurrent_dims(
    inputs: &BTreeMap<String, Vec<u32>>,
) -> Result<(usize, usize, usize, usize, usize, usize), TtsError> {
    let get = |k: &str| inputs.get(k).ok_or_else(|| invalid(format!("missing {k}")));
    let (h, c, k, v) = (get("hidden_in")?, get("ctrl_in")?, get("k_in")?, get("v_in")?);
    if h.len() != 2 || c.len() != 2 || k.len() != 3 || v != k || h[0] == 0 || h[0] != c[0] {
        return Err(invalid("invalid recurrent input tensor shape"));
    }
    if h[1] == 0 || c[1] == 0 || k[0] == 0 || k[1] == 0 || k[2] == 0 {
        return Err(invalid("zero dimension in recurrent input tensor"));
    }
    Ok((h[0] as usize, h[1] as usize, c[1] as usize, k[0] as usize, k[1] as usize, k[2] as usize))
}

fn validate_recurrent_spec(
    s: &Spec,
    expected_cap: usize,
    expected_hidden: usize,
    expected_ctrl_w: usize,
    expected_pf_chunk: usize,
) -> Result<RecurrentSpec, TtsError> {
    let (n, h, cw, kv_h, cap, hd) = parse_recurrent_dims(&s.inputs)?;
    if n != 1 || cap != expected_cap || h != expected_hidden || cw != expected_ctrl_w {
        return Err(invalid(format!(
            "recurrent spec mismatch: got n={n} cap={cap} h={h} cw={cw}, expected n=1 cap={expected_cap} h={expected_hidden} cw={expected_ctrl_w}"
        )));
    }
    let mut valid_ns = vec![1];
    match (&s.pf_inputs, &s.pf_outputs) {
        (Some(pi), Some(_)) if expected_pf_chunk > 1 => {
            let (pn, ph, pcw, pkv_h, pcap, phd) = parse_recurrent_dims(pi)?;
            if pn != expected_pf_chunk || pcap != expected_cap || ph != expected_hidden || pcw != expected_ctrl_w || pkv_h != kv_h || phd != hd {
                return Err(invalid(format!(
                    "recurrent pf spec mismatch: got n={pn} cap={pcap} h={ph} cw={pcw}, expected n={expected_pf_chunk} cap={expected_cap} h={expected_hidden} cw={expected_ctrl_w}"
                )));
            }
            valid_ns.push(pn);
        }
        (Some(_), Some(_)) => {}
        (None, None) if expected_pf_chunk == 1 => {}
        (None, None) => return Err(invalid("missing pf_inputs/pf_outputs for chunked prefill")),
        _ => return Err(invalid("incomplete pf sibling spec")),
    }
    if s.pf8_inputs.is_some() != s.pf8_outputs.is_some() {
        return Err(invalid("incomplete pf8 sibling spec"));
    }
    Ok(RecurrentSpec { hidden_dim: h, ctrl_dim: cw, capacity: cap, valid_ns })
}

fn check_recurrent_match(spec: &RecurrentSpec, capacity: usize, hidden: usize, ctrl_w: usize) -> Result<(), TtsError> {
    if spec.capacity != capacity || spec.hidden_dim != hidden || spec.ctrl_dim != ctrl_w {
        return Err(invalid(format!("recurrent shard mismatch: got ({},{},{}), expected ({capacity},{hidden},{ctrl_w})", spec.capacity, spec.hidden_dim, spec.ctrl_dim)));
    }
    Ok(())
}

fn validate_recurrent_call(spec: &RecurrentSpec, h_in: usize, c_in: usize, h_out: usize, n: usize, pos: usize) -> Result<(u32, u32, u32), TtsError> {
    let end = pos.checked_add(n).ok_or_else(|| invalid("recurrent position overflow"))?;
    if n == 0 || !spec.valid_ns.contains(&n) || end > spec.capacity {
        return Err(invalid(format!("invalid recurrent span pos={pos}, n={n}, cap={}", spec.capacity)));
    }
    let exp_h = n.checked_mul(spec.hidden_dim).ok_or_else(|| invalid("hidden size overflow"))?;
    let exp_c = n.checked_mul(spec.ctrl_dim).ok_or_else(|| invalid("ctrl size overflow"))?;
    if h_in != exp_h || h_out != exp_h || c_in != exp_c {
        return Err(invalid("recurrent tensor length mismatch"));
    }
    Ok((n as u32, spec.hidden_dim as u32, spec.ctrl_dim as u32))
}

fn parse_stateless_pfs(s: &Spec) -> Result<Vec<(Shape, Shape)>, TtsError> {
    let mut pairs = Vec::new();
    for (label, pi, po) in [("pf", &s.pf_inputs, &s.pf_outputs), ("pf8", &s.pf8_inputs, &s.pf8_outputs)] {
        match (pi, po) {
            (Some(i), Some(o)) => pairs.push((Shape::parse(i)?, Shape::parse(o)?)),
            (None, None) => {}
            _ => return Err(invalid(format!("incomplete {label} sibling spec"))),
        }
    }
    Ok(pairs)
}

struct Graph {
    inputs: Vec<Shape>, output: Option<Shape>, pfs: Vec<(Shape, Shape)>,
    recurrent: Option<RecurrentSpec>, effective_prefill: usize, handle: Arc<dyn CompiledSubgraph>,
}

/// Resolve default `PerfHint` from `ACE_PERF_HINT` (default `Burst`).
pub fn perf_hint_from_env() -> PerfHint {
    parse_perf_hint(std::env::var("ACE_PERF_HINT").ok().as_deref())
}

fn parse_perf_hint(raw: Option<&str>) -> PerfHint {
    match raw {
        Some("sustained") => PerfHint::Sustained,
        Some("balanced") => PerfHint::Balanced,
        Some("burst") | None => PerfHint::Burst,
        Some(_) => PerfHint::Burst,
    }
}

type AssetBinding = ([u8; 16], (usize, usize, usize, usize, usize));

/// Model-owned handle wrapping a group of compiled ACE subgraphs on an ABI v3 plugin.
pub struct Flash {
    backend: Arc<dyn AccelBackend>,
    bundle_dir: PathBuf,
    flat_layout: bool,
    cfg_model_fp: Option<[u8; 16]>,
    bound_fp: Option<[u8; 16]>, bound_dims: Option<(usize, usize, usize, usize, usize)>,
    catalog: BTreeMap<String, Spec>,
    expected_recurrent: Option<ExpectedRecurrent>,
    perf: PerfHint,
    graphs: Mutex<Option<BTreeMap<String, Graph>>>,
}

impl Flash {
    pub fn open(root: &Path, ids: &[&str], arch: u16) -> Result<Self, TtsError> {
        let flat = ids.first().is_some_and(|id| root.join(format!("{id}.audit.json")).is_file());
        Self::open_inner(root, root, ids, arch, perf_hint_from_env(), None, flat, None, None)
    }
    pub fn open_with_config(root: &Path, ids: &[&str], cfg: &AceConfig) -> Result<Self, TtsError> {
        cfg.validate()?;
        if cfg.flat_layout { return Err(invalid("flat bundles require Flash::open_with_dirs with bound AceAssets")); }
        let exp = ExpectedRecurrent { capacity: cfg.capacity, hidden: config::LM_WIDTH, ctrl_w: cfg.ctrl_width()?, prefill: cfg.prefill };
        Self::open_inner(root, root, ids, cfg.target_arch()?, perf_hint_from_env(), Some(exp), false, cfg.model_fp, None)
    }
    /// Open using separate plugin (`runtime_dir`) and graph bundle (`bundle_dir`) dirs bound to `assets`.
    pub fn open_with_dirs(runtime_dir: &Path, bundle_dir: &Path, ids: &[&str], cfg: &AceConfig, assets: &assets::AceAssets) -> Result<Self, TtsError> {
        cfg.verify_against_assets(assets)?;
        let exp = ExpectedRecurrent { capacity: cfg.capacity, hidden: config::LM_WIDTH, ctrl_w: cfg.ctrl_width()?, prefill: cfg.prefill };
        Self::open_inner(runtime_dir, bundle_dir, ids, cfg.target_arch()?, perf_hint_from_env(), Some(exp), cfg.flat_layout, cfg.model_fp, Some((assets.model_fp(), assets.dims_tuple())))
    }
    pub fn is_flat_layout(&self) -> bool { self.flat_layout || self.bound_fp.is_some() }
    /// Verify `assets` and `cfg` match the exact `.qtts` fingerprint and dims bound to this handle.
    pub fn verify_bound_assets(&self, cfg: &AceConfig, assets: &assets::AceAssets) -> Result<(), TtsError> {
        cfg.verify_against_assets(assets)?;
        if self.bound_fp != Some(assets.model_fp()) || self.bound_dims != Some(assets.dims_tuple()) {
            return Err(invalid("Flash handle is not bound to the supplied .qtts assets"));
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn open_inner(runtime_dir: &Path, bundle_dir: &Path, ids: &[&str], arch: u16, perf: PerfHint, expected_recurrent: Option<ExpectedRecurrent>, flat_layout: bool, cfg_model_fp: Option<[u8; 16]>, bound: Option<AssetBinding>) -> Result<Self, TtsError> {
        let library = AccelPluginLibrary::load_qnn_for_arch(runtime_dir, arch).map_err(TtsError::Internal)?;
        let target = AccelTarget::from_tag(&format!("qnn:v{arch}")).ok_or_else(|| invalid(format!("invalid target arch v{arch}")))?;
        let backend = PluginAccelBackend::new(Arc::new(library), runtime_dir.to_owned(), target, Arc::new(AccelBackendHealth::new()));
        Self::from_backend(Arc::new(backend), bundle_dir, ids, perf, expected_recurrent, flat_layout, cfg_model_fp, bound)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_backend(backend: Arc<dyn AccelBackend>, bundle_dir: &Path, ids: &[&str], perf: PerfHint, expected_recurrent: Option<ExpectedRecurrent>, flat_layout: bool, cfg_model_fp: Option<[u8; 16]>, bound: Option<AssetBinding>) -> Result<Self, TtsError> {
        let mut catalog = BTreeMap::new();
        for &id in ids {
            validate_subgraph_id(id)?;
            let audit_path = if flat_layout { bundle_dir.join(format!("{id}.audit.json")) } else { bundle_dir.join(id).join("audit.json") };
            let bytes = std::fs::read(&audit_path).map_err(|e| invalid(format!("read {}: {e}", audit_path.display())))?;
            catalog.insert(id.to_string(), serde_json::from_slice(&bytes).map_err(|e| invalid(format!("parse {}: {e}", audit_path.display())))?);
        }
        Ok(Self { backend, bundle_dir: bundle_dir.to_owned(), flat_layout, cfg_model_fp, bound_fp: bound.map(|b| b.0), bound_dims: bound.map(|b| b.1), catalog, expected_recurrent, perf, graphs: Mutex::new(None) })
    }

    /// Verify that an active recurrent shard matches the caller's `(capacity, hidden, ctrl_w)`.
    pub fn verify_recurrent_shard(&self, id: &str, capacity: usize, hidden: usize, ctrl_w: usize) -> Result<(), TtsError> {
        let guard = self.graphs.lock().map_err(|_| invalid("lock poisoned"))?;
        let spec = guard.as_ref().and_then(|m| m.get(id)).and_then(|g| g.recurrent.as_ref())
            .ok_or_else(|| invalid(format!("recurrent graph not active: {id}")))?;
        check_recurrent_match(spec, capacity, hidden, ctrl_w)
    }

    /// Effective prefill chunk size (`16` or `1`) actually backed by a `.pf16.ctx.onnx` sibling.
    pub fn effective_prefill_chunk(&self, id: &str) -> Result<usize, TtsError> {
        let guard = self.graphs.lock().map_err(|_| invalid("lock poisoned"))?;
        guard.as_ref().and_then(|m| m.get(id)).map(|g| g.effective_prefill)
            .ok_or_else(|| invalid(format!("graph not active: {id}")))
    }

    pub fn run(&self, id: &str, x: &[f32], cancel: &CancelToken) -> Result<Vec<f32>, TtsError> {
        let mut output = Vec::new();
        self.run_into(id, x, &mut output, 0, cancel)?;
        Ok(output)
    }

    pub fn run_into(&self, id: &str, x: &[f32], y: &mut Vec<f32>, offset: usize, cancel: &CancelToken) -> Result<(), TtsError> {
        let guard = self.graphs.lock().map_err(|_| invalid("lock poisoned"))?;
        let g = guard.as_ref().and_then(|m| m.get(id)).ok_or_else(|| invalid("graph not active"))?;
        if g.inputs.len() != 1 {
            return Err(invalid(if g.inputs.is_empty() { "graph requires run_recurrent_slot" } else { "graph requires run_multi" }));
        }
        let (gi, go) = (&g.inputs[0], g.output.as_ref().ok_or_else(|| invalid("missing output shape"))?);
        let (i, o) = if x.len() == gi.len {
            (gi, go)
        } else {
            g.pfs.iter().find(|(pi, _)| x.len() == pi.len).map(|(pi, po)| (pi, po))
                .ok_or_else(|| invalid("input length mismatch"))?
        };
        if offset > y.len() { return Err(invalid("bad output offset")); }
        y.resize(o.len.checked_add(offset).ok_or_else(|| invalid("output size overflow"))?, 0.0);
        g.handle.run_guarded(
            id, &[TensorIn::new(&i.name, x, i.rank, i.dims)],
            &mut [TensorOut::new(&o.name, &mut y[offset..], o.rank, o.dims)],
            &AccelRunParams::new(1, self.perf.to_abi()), cancel,
        )
    }

    /// Execute a multi-input stateless graph (e.g. masked varlen `dit0/1/2` and `tail`).
    pub fn run_multi(&self, id: &str, inputs: &[(&str, &[f32])], cancel: &CancelToken) -> Result<Vec<f32>, TtsError> {
        let guard = self.graphs.lock().map_err(|_| invalid("lock poisoned"))?;
        let g = guard.as_ref().and_then(|m| m.get(id)).ok_or_else(|| invalid("graph not active"))?;
        if g.recurrent.is_some() {
            return Err(invalid("recurrent graph requires run_recurrent_slot"));
        }
        let go = g.output.as_ref().ok_or_else(|| invalid("missing output shape"))?;
        let ins = build_multi_tensor_ins(&g.inputs, inputs)?;
        let mut out = vec![0.0f32; go.len];
        g.handle.run_guarded(
            id, &ins, &mut [TensorOut::new(&go.name, &mut out, go.rank, go.dims)],
            &AccelRunParams::new(1, self.perf.to_abi()), cancel,
        )?;
        Ok(out)
    }

    /// Execute a `RecurrentStateful` shard on an explicit logical `slot` and sequence `pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_recurrent_slot(
        &self, id: &str, hidden_in: &[f32], ctrl_in: &[f32], n: usize,
        slot: u8, pos: usize, hidden_out: &mut [f32], cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let guard = self.graphs.lock().map_err(|_| invalid("lock poisoned"))?;
        let g = guard.as_ref().and_then(|m| m.get(id)).ok_or_else(|| invalid("graph not active"))?;
        let spec = g.recurrent.as_ref().ok_or_else(|| invalid("graph is not recurrent stateful"))?;
        let (n_u, h_u, c_u) = validate_recurrent_call(spec, hidden_in.len(), ctrl_in.len(), hidden_out.len(), n, pos)?;
        let mut params = AccelRunParams::new(1, self.perf.to_abi());
        params.seq_pos = config::pack_recurrent_seq_pos(slot, pos)?;
        g.handle.run_guarded(
            id,
            &[TensorIn::new(c"hidden_in", hidden_in, 2, [n_u, h_u, 0, 0]), TensorIn::new(c"ctrl_in", ctrl_in, 2, [n_u, c_u, 0, 0])],
            &mut [TensorOut::new(c"hidden_out", hidden_out, 2, [n_u, h_u, 0, 0])],
            &params, cancel,
        )
    }
}

fn parse_digest(hex: &str) -> Result<[u8; 16], TtsError> {
    if hex.len() != 64 || !hex.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(invalid("invalid source_sha256 digest"));
    }
    let mut fp = [0u8; 16];
    for (i, v) in fp.iter_mut().enumerate() {
        *v = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).map_err(|_| invalid("invalid digest byte"))?;
    }
    Ok(fp)
}

impl LoadedModel for Flash {
    fn model_id(&self) -> &str { "ace-flash" }
    fn arch(&self) -> &str { "ace_music" }
    fn npu_policy(&self) -> NpuPolicy { NpuPolicy::ExclusiveNpu }
    fn residency(&self) -> ResidencyState {
        if self.graphs.lock().is_ok_and(|m| m.is_some()) { ResidencyState::Active } else { ResidencyState::Parked }
    }
    fn memory_footprint(&self) -> MemoryFootprint { MemoryFootprint::default() }
    fn park_npu(&self) -> Result<(), TtsError> {
        self.graphs.lock().map_err(|_| invalid("lock poisoned"))?.take();
        Ok(())
    }
    fn activate_npu(&self) -> Result<(), TtsError> {
        let mut guard = self.graphs.lock().map_err(|_| invalid("lock poisoned"))?;
        if guard.is_some() { return Ok(()); }
        let mut graphs = BTreeMap::new();
        for (name, s) in &self.catalog {
            let fp = if self.flat_layout {
                self.cfg_model_fp.ok_or_else(|| invalid("flat bundle requires bound model_fp"))?
            } else {
                match self.cfg_model_fp {
                    Some(fp) => fp,
                    None => parse_digest(&s.source_sha256)?,
                }
            };
            let dir = if self.flat_layout { self.bundle_dir.clone() } else { self.bundle_dir.join(name) };
            let has_pf16 = file_nonempty(&dir.join(format!("{name}.pf16.ctx.onnx")));
            let cfg_pf = self.expected_recurrent.map_or(1, |e| e.prefill);
            let is_rec = ["gdn_in", "k_in", "v_in"].iter().all(|k| s.inputs.contains_key(*k));
            let (inputs, output, pfs, recurrent, effective_prefill) = if is_rec {
                let eff_pf = resolve_prefill_chunk(has_pf16, pf_seq_len(s.pf_inputs.as_ref(), Some("hidden_in")), cfg_pf);
                let exp = self.expected_recurrent.ok_or_else(|| invalid("recurrent graph requires AceConfig"))?;
                (Vec::new(), None, Vec::new(), Some(validate_recurrent_spec(s, exp.capacity, exp.hidden, exp.ctrl_w, eff_pf)?), eff_pf)
            } else {
                let eff_pf = resolve_prefill_chunk(has_pf16, pf_seq_len(s.pf_inputs.as_ref(), None), cfg_pf);
                let parsed_in = Shape::parse_all(&s.inputs)?;
                let parsed_out = Shape::parse(&s.outputs)?;
                let pfs = if parsed_in.len() == 1 { parse_stateless_pfs(s)? } else { Vec::new() };
                (parsed_in, Some(parsed_out), pfs, None, eff_pf)
            };
            let handle = self.backend.open_subgraph(name, &dir, fp, self.perf)?;
            graphs.insert(name.clone(), Graph { inputs, output, pfs, recurrent, effective_prefill, handle });
        }
        *guard = Some(graphs);
        Ok(())
    }
    fn is_healthy(&self) -> bool { !self.backend.health().is_poisoned() }
    fn as_any(&self) -> &dyn Any { self }
    fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> { self }
}

#[cfg(test)]
pub(crate) struct TempTestDir(pub PathBuf);

#[cfg(test)]
impl TempTestDir {
    pub(crate) fn new(tag: &str) -> Self {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("voice_ace_test_{tag}_{}_{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

#[cfg(test)]
impl Drop for TempTestDir {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZERO_SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";

    #[test]
    fn flat_bundle_uses_bundle_dir_and_requires_bound_model_fp() {
        struct CaptureSg { h: Arc<AccelBackendHealth>, info: voice_hal::plugin_abi::AccelInfo }
        impl CompiledSubgraph for CaptureSg {
            fn subgraph_id(&self) -> &str { "cap" }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
            fn run_raw(&self, _: &[TensorIn<'_>], _: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> { Ok(()) }
        }
        struct CaptureBackend { health: Arc<AccelBackendHealth>, seen: Mutex<Vec<(PathBuf, [u8; 16])>> }
        impl AccelBackend for CaptureBackend {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, _: &str, graph_dir: &Path, fp: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                self.seen.lock().unwrap().push((graph_dir.to_owned(), fp));
                let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(CaptureSg { h: self.health.clone(), info }))
            }
        }
        let runtime_tmp = TempTestDir::new("rt");
        let bundle_tmp = TempTestDir::new("bundle");
        let audit = format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,4]}},"outputs":{{"y":[1,4]}}}}"#);
        std::fs::write(bundle_tmp.0.join("front.audit.json"), &audit).unwrap();

        let no_fp = Arc::new(CaptureBackend { health: Arc::new(AccelBackendHealth::new()), seen: Mutex::new(Vec::new()) });
        let f_no_fp = Flash::from_backend(no_fp, &bundle_tmp.0, &["front"], PerfHint::Sustained, None, true, None, None).unwrap();
        assert!(f_no_fp.activate_npu().is_err());

        let be = Arc::new(CaptureBackend { health: Arc::new(AccelBackendHealth::new()), seen: Mutex::new(Vec::new()) });
        let assets = assets::tests::open_synth_assets(&bundle_tmp.0.join("m.qtts"), 8, 4, 16, 16, 24, [0x7E; 16]);
        let other = assets::tests::open_synth_assets(&bundle_tmp.0.join("b.qtts"), 8, 4, 16, 16, 24, [0x5A; 16]);
        let f_ok = Flash::from_backend(be.clone(), &bundle_tmp.0, &["front"], PerfHint::Sustained, None, true, Some([0x7E; 16]), Some((assets.model_fp(), assets.dims_tuple()))).unwrap();
        f_ok.activate_npu().unwrap();
        assert_eq!(*be.seen.lock().unwrap(), vec![(bundle_tmp.0.clone(), [0x7E; 16])]);

        let cfg = AceConfig {
            target: "v79".into(), capacity: 8, frames: 4, prefill: 8, prompt_len: 16, lyrics_len: 16,
            dit_seq: 30, include_decoder: false, loop_depth: 2, dit_steps: 15, dit_cache: 0, tokens: 4,
            varlen: true, prompt_max: 16, lyrics_max: 16, text_budget: 24, dit_masked: true, front_split: true,
            flat_layout: true, model_fp: Some([0x7E; 16]),
        };
        assert!(f_ok.verify_bound_assets(&cfg, &assets).is_ok() && f_ok.verify_bound_assets(&cfg, &other).is_err() && f_no_fp.verify_bound_assets(&cfg, &assets).is_err());
        assert!(Flash::open_with_config(&bundle_tmp.0, &["front"], &cfg).is_err());
        let nested_cfg = AceConfig { flat_layout: false, ..cfg.clone() };
        let req = music::LmRequest { cfg: &nested_cfg, data_dir: &bundle_tmp.0.join("missing"), out_dir: &bundle_tmp.0, seed: 1, replay_ids: None, sample_params: music::SampleParams::default() };
        assert!(music::generate_stateful(&f_ok, &req, &CancelToken::new()).unwrap_err().to_string().contains("flat/bound"));
        assert!(Flash::open_with_dirs(&runtime_tmp.0, &bundle_tmp.0, &["front"], &cfg, &assets).is_err());
    }

    #[test]
    fn shape_parse_rejects_malformed_and_overflow() {
        for d in [vec![], vec![0], vec![1; 5], vec![u32::MAX; 4], vec![5000, 5000]] {
            assert!(Shape::parse(&BTreeMap::from([("x".into(), d)])).is_err());
        }
        assert!(Shape::parse(&BTreeMap::new()).is_err());
        let two = BTreeMap::from([("a".into(), vec![1]), ("b".into(), vec![1])]);
        assert!(Shape::parse(&two).is_err());
        let ok = Shape::parse(&BTreeMap::from([("spectrum".into(), vec![2, 2, 512, 2048])])).unwrap();
        assert_eq!((ok.len, ok.rank), (4_194_304, 4));
    }

    #[test]
    fn validate_subgraph_id_rejects_traversal() {
        for bad in ["", "..", "a..b", "a/b", "../x", "a\\b", "a b", "a-b"] {
            assert!(validate_subgraph_id(bad).is_err(), "{bad:?}");
        }
        for ok in ["music0", "dit2", "ace.decoder", "head_raw", "lyrics0"] {
            assert!(validate_subgraph_id(ok).is_ok(), "{ok:?}");
        }
    }

    #[test]
    fn resolve_prefill_chunk_matches_plugin_pf16_contract() {
        assert_eq!(resolve_prefill_chunk(true, Some(16), 16), 16);
        assert_eq!(resolve_prefill_chunk(false, Some(16), 16), 1);
        assert_eq!(resolve_prefill_chunk(true, Some(8), 8), 1);
        assert_eq!(resolve_prefill_chunk(true, Some(8), 16), 1);
        assert_eq!(resolve_prefill_chunk(true, None, 16), 1);
    }

    #[test]
    fn recurrent_and_stateless_pf8_validation() {
        let rec_pf16: Spec = serde_json::from_str(&format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,2048],"ctrl_in":[1,512],"gdn_in":[6576,128],"k_in":[4,328,128],"v_in":[4,328,128]}},"outputs":{{"hidden_out":[1,2048]}},"pf_inputs":{{"hidden_in":[16,2048],"ctrl_in":[16,512],"gdn_in":[6576,128],"k_in":[4,328,128],"v_in":[4,328,128]}},"pf_outputs":{{"hidden_out":[16,2048]}}}}"#
        )).unwrap();
        let rec = validate_recurrent_spec(&rec_pf16, 328, 2048, 512, 16).unwrap();
        assert_eq!(rec.valid_ns, vec![1, 16]);
        assert_eq!(validate_recurrent_call(&rec, 16 * 2048, 16 * 512, 16 * 2048, 16, 312).unwrap(), (16, 2048, 512));
        assert!(validate_recurrent_call(&rec, 16 * 2048, 16 * 512, 16 * 2048, 16, 313).is_err());
        assert!(validate_recurrent_call(&rec, 8 * 2048, 8 * 512, 8 * 2048, 8, 0).is_err());
        assert!(validate_recurrent_call(&rec, 2047, 512, 2048, 1, 0).is_err());

        // Regression: manifest cap=328 vs graph k_in cap=344 share ctrl_width=512 and must fail fast.
        let cap_mismatch: Spec = serde_json::from_str(&format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,2048],"ctrl_in":[1,512],"gdn_in":[6576,128],"k_in":[4,344,128],"v_in":[4,344,128]}},"outputs":{{"hidden_out":[1,2048]}}}}"#
        )).unwrap();
        assert!(validate_recurrent_spec(&cap_mismatch, 328, 2048, 512, 1).is_err());
        assert!(validate_recurrent_spec(&rec_pf16, 328, 2048, 640, 1).is_err());
        assert!(validate_recurrent_spec(&rec_pf16, 328, 1024, 512, 1).is_err());
        assert!(validate_recurrent_spec(&cap_mismatch, 344, 2048, 512, 16).is_err());
        assert!(check_recurrent_match(&rec, 328, 2048, 512).is_ok());
        assert!(check_recurrent_match(&rec, 344, 2048, 512).is_err() && check_recurrent_match(&rec, 328, 1024, 512).is_err() && check_recurrent_match(&rec, 328, 2048, 640).is_err());

        let pf8: Spec = serde_json::from_str(&format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,2048]}},"outputs":{{"y":[1,2048]}},"pf8_inputs":{{"x":[8,2048]}},"pf8_outputs":{{"y":[8,2048]}}}}"#
        )).unwrap();
        assert_eq!(parse_stateless_pfs(&pf8).unwrap()[0].0.len, 8 * 2048);

        let half: Spec = serde_json::from_str(&format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,2048]}},"outputs":{{"y":[1,2048]}},"pf_inputs":{{"x":[16,2048]}}}}"#
        )).unwrap();
        assert!(parse_stateless_pfs(&half).is_err());

        // Multi-input stateless matching (order-independent, rejects missing/extra/dup/bad len).
        let multi = BTreeMap::from([("x".into(), vec![4, 2]), ("valid_mask".into(), vec![4, 1])]);
        let shapes = Shape::parse_all(&multi).unwrap();
        let (x, m) = (vec![0.0f32; 8], vec![1.0f32; 4]);
        assert!(build_multi_tensor_ins(&shapes, &[("valid_mask", &m), ("x", &x)]).is_ok());
        assert!(build_multi_tensor_ins(&shapes, &[("x", &x)]).is_err());
        assert!(build_multi_tensor_ins(&shapes, &[("x", &x), ("x", &x)]).is_err());
        assert!(build_multi_tensor_ins(&shapes, &[("x", &x), ("other", &m)]).is_err());
        assert!(build_multi_tensor_ins(&shapes, &[("x", &x[..7]), ("valid_mask", &m)]).is_err());
    }

    #[test]
    fn parse_perf_hint_defaults_to_burst_and_honors_overrides() {
        assert_eq!(parse_perf_hint(None), PerfHint::Burst);
        assert_eq!(parse_perf_hint(Some("burst")), PerfHint::Burst);
        assert_eq!(parse_perf_hint(Some("balanced")), PerfHint::Balanced);
        assert_eq!(parse_perf_hint(Some("sustained")), PerfHint::Sustained);
        assert_eq!(parse_perf_hint(Some("unknown")), PerfHint::Burst);
        assert_eq!(parse_perf_hint(Some("")), PerfHint::Burst);
        if std::env::var_os("ACE_PERF_HINT").is_none() {
            assert_eq!(perf_hint_from_env(), PerfHint::Burst);
        }
    }
}
