//! ABI v3 subgraph runner (`Flash`), bundle validation, and ACE Flash config/assets.

pub mod assets;
pub mod config;
pub use config::{AceConfig, RenderProfile, RenderProfiles};

use std::{any::Any, collections::BTreeMap, ffi::CString, path::{Path, PathBuf}, sync::{atomic::{AtomicU8, Ordering}, Arc, Mutex}, time::{SystemTime, UNIX_EPOCH}};

use voice_contract::{CancelToken, ThermalLevel, TtsError};
use voice_hal::plugin_abi::{AccelPluginLibrary, AccelRunParams, TensorIn, TensorOut};
use voice_runtime::{AccelBackend, AccelBackendHealth, AccelTarget, CompiledSubgraph, LoadedModel, MemoryFootprint, NpuPolicy, PerfHint, PluginAccelBackend, ResidencyState};

use config::MAX_TENSOR_LEN;
use crate::dspark;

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

#[derive(Debug, Clone, serde::Deserialize)]
pub(crate) struct Spec {
    source_sha256: String,
    inputs: BTreeMap<String, Vec<u32>>,
    outputs: BTreeMap<String, Vec<u32>>,
    #[serde(default)] pf_inputs: Option<BTreeMap<String, Vec<u32>>>,
    #[serde(default)] pf_outputs: Option<BTreeMap<String, Vec<u32>>>,
    #[serde(default)] pf8_inputs: Option<BTreeMap<String, Vec<u32>>>,
    #[serde(default)] pf8_outputs: Option<BTreeMap<String, Vec<u32>>>,
    #[serde(default)] v8_inputs: Option<BTreeMap<String, Vec<u32>>>,
    #[serde(default)] v8_outputs: Option<BTreeMap<String, Vec<u32>>>,
    #[serde(default)] append_inputs: Option<BTreeMap<String, Vec<u32>>>,
    #[serde(default)] append_outputs: Option<BTreeMap<String, Vec<u32>>>,
}

/// Build authoritative subgraph I/O `Spec`s for `dec_pre`, `dec_front`, and `dec_tail`
/// directly from a validated [`config::NpuDecoderMeta`].
pub(crate) fn npu_decoder_fallback_specs(meta: &config::NpuDecoderMeta) -> Result<BTreeMap<String, Spec>, TtsError> {
    let to_u32 = |dims: &[usize]| -> Result<Vec<u32>, TtsError> {
        dims.iter()
            .map(|&d| u32::try_from(d).map_err(|_| invalid("npu_decoder dim exceeds u32")))
            .collect()
    };
    let make_spec = |inputs: BTreeMap<String, Vec<u32>>, outputs: BTreeMap<String, Vec<u32>>| Spec {
        source_sha256: String::new(),
        inputs,
        outputs,
        pf_inputs: None,
        pf_outputs: None,
        pf8_inputs: None,
        pf8_outputs: None,
        v8_inputs: None,
        v8_outputs: None,
        append_inputs: None,
        append_outputs: None,
    };
    let mut map = BTreeMap::new();
    map.insert(
        meta.pre.subgraph.clone(),
        make_spec(
            BTreeMap::from([(meta.pre.input.clone(), to_u32(&meta.pre.input_shape)?)]),
            BTreeMap::from([(meta.pre.output.clone(), to_u32(&meta.pre.output_shape)?)]),
        ),
    );
    map.insert(
        meta.front.subgraph.clone(),
        make_spec(
            BTreeMap::from([(meta.front.input.clone(), to_u32(&meta.front.input_shape)?)]),
            BTreeMap::from([(meta.front.output.clone(), to_u32(&meta.front.output_shape)?)]),
        ),
    );
    let b4_c = meta.front.output_shape[1];
    let mut tail_ins = BTreeMap::new();
    for s in &meta.tail.strips {
        tail_ins.insert(s.input.clone(), to_u32(&[1, b4_c, meta.tail.stft_frames, s.b4_hi - s.b4_lo])?);
    }
    map.insert(
        meta.tail.subgraph.clone(),
        make_spec(
            tail_ins,
            BTreeMap::from([(meta.tail.output.clone(), to_u32(&meta.tail.output_shape)?)]),
        ),
    );
    Ok(map)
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

/// Optional extra tensors for `Flash::run_recurrent_slot_ext` (`.v8` verify & rollback).
#[derive(Default)]
pub struct RecurrentExtArgs<'a> {
    pub gdn_override: Option<&'a [f32]>,
    pub tap_out: Option<&'a mut [f32]>,
    pub gdn_trace_out: Option<&'a mut [f32]>,
    pub gdn_out: Option<&'a mut [f32]>,
}

/// Reflected verify-sibling metadata exposed by an active `RecurrentStateful` shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentVerifyInfo {
    pub verify_n: usize,
    pub gdn_shape: (usize, usize),
    pub tap_cols: Option<usize>,
    pub trace_shape: Option<(usize, usize)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecurrentSpec {
    hidden_dim: usize,
    ctrl_dim: usize,
    capacity: usize,
    gdn_shape: (usize, usize),
    valid_ns: Vec<usize>,
    verify_n: Option<usize>,
    verify_tap_cols: Option<usize>,
    verify_trace_shape: Option<(usize, usize)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct KvPairAppendSpec { seq_len: usize, taps_dim: usize, head_dim: usize }

#[derive(Debug, Clone, PartialEq, Eq)]
struct KvPairSpec {
    seq_len: usize,
    hidden_dim: usize,
    ctrl_dim: usize,
    max_seq: usize,
    head_dim: usize,
    append: Option<KvPairAppendSpec>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ExpectedRecurrent { pub(crate) capacity: usize, pub(crate) hidden: usize, pub(crate) ctrl_w: usize, pub(crate) prefill: usize }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedRecurrentDims { n: usize, h: usize, cw: usize, kv_h: usize, cap: usize, hd: usize, gdn: (usize, usize) }

fn parse_recurrent_dims(inputs: &BTreeMap<String, Vec<u32>>) -> Result<ParsedRecurrentDims, TtsError> {
    let get = |k: &str| inputs.get(k).ok_or_else(|| invalid(format!("missing {k}")));
    let (h, c, g, k, v) = (get("hidden_in")?, get("ctrl_in")?, get("gdn_in")?, get("k_in")?, get("v_in")?);
    if h.len() != 2 || c.len() != 2 || g.len() != 2 || k.len() != 3 || v != k || h[0] == 0 || h[0] != c[0] {
        return Err(invalid("invalid recurrent input tensor shape"));
    }
    if h[1] == 0 || c[1] == 0 || g[0] == 0 || g[1] == 0 || k[0] == 0 || k[1] == 0 || k[2] == 0 {
        return Err(invalid("zero dimension in recurrent input tensor"));
    }
    Ok(ParsedRecurrentDims { n: h[0] as usize, h: h[1] as usize, cw: c[1] as usize, kv_h: k[0] as usize, cap: k[1] as usize, hd: k[2] as usize, gdn: (g[0] as usize, g[1] as usize) })
}

fn validate_recurrent_spec(
    s: &Spec,
    expected_cap: usize,
    expected_hidden: usize,
    expected_ctrl_w: usize,
    expected_pf_chunk: usize,
    has_v8_ctx: bool,
) -> Result<RecurrentSpec, TtsError> {
    let base = parse_recurrent_dims(&s.inputs)?;
    let (n, h, cw, kv_h, cap, hd, gdn_shape) = (base.n, base.h, base.cw, base.kv_h, base.cap, base.hd, base.gdn);
    if n != 1 || cap != expected_cap || h != expected_hidden || cw != expected_ctrl_w {
        return Err(invalid(format!(
            "recurrent spec mismatch: got n={n} cap={cap} h={h} cw={cw}, expected n=1 cap={expected_cap} h={expected_hidden} cw={expected_ctrl_w}"
        )));
    }
    let mut valid_ns = vec![1];
    match (&s.pf_inputs, &s.pf_outputs) {
        (Some(pi), Some(_)) if expected_pf_chunk > 1 => {
            let pf = parse_recurrent_dims(pi)?;
            if pf.n != expected_pf_chunk || pf.cap != expected_cap || pf.h != expected_hidden || pf.cw != expected_ctrl_w || pf.kv_h != kv_h || pf.hd != hd || pf.gdn != gdn_shape {
                return Err(invalid(format!(
                    "recurrent pf spec mismatch: got n={} cap={} h={} cw={}, expected n={expected_pf_chunk} cap={expected_cap} h={expected_hidden} cw={expected_ctrl_w}",
                    pf.n, pf.cap, pf.h, pf.cw
                )));
            }
            valid_ns.push(pf.n);
        }
        (Some(_), Some(_)) => {}
        (None, None) if expected_pf_chunk == 1 => {}
        (None, None) => return Err(invalid("missing pf_inputs/pf_outputs for chunked prefill")),
        _ => return Err(invalid("incomplete pf sibling spec")),
    }
    if s.pf8_inputs.is_some() != s.pf8_outputs.is_some() || s.v8_inputs.is_some() != s.v8_outputs.is_some() {
        return Err(invalid("incomplete pf8/v8 sibling spec"));
    }
    let (mut verify_n, mut verify_tap_cols, mut verify_trace_shape) = (None, None, None);
    if has_v8_ctx {
        if let (Some(vi), Some(vo)) = (&s.v8_inputs, &s.v8_outputs) {
            let vf = parse_recurrent_dims(vi)?;
            if vf.n <= 1 || vf.n > cap || vf.n == expected_pf_chunk || vf.cap != expected_cap || vf.h != expected_hidden || vf.cw != expected_ctrl_w || vf.kv_h != kv_h || vf.hd != hd || vf.gdn != gdn_shape {
                return Err(invalid(format!("recurrent v8 spec mismatch: n={} cap={} h={} cw={}", vf.n, vf.cap, vf.h, vf.cw)));
            }
            let req = |k: &str, exp: &[u32]| {
                if vo.get(k).map(Vec::as_slice) != Some(exp) { Err(invalid(format!("invalid recurrent v8 output {k}"))) } else { Ok(()) }
            };
            req("hidden_out", &[vf.n as u32, vf.h as u32])?;
            req("gdn_out", &[vf.gdn.0 as u32, vf.gdn.1 as u32])?;
            req("k_new", &[vf.kv_h as u32, vf.n as u32, vf.hd as u32])?;
            req("v_new", &[vf.kv_h as u32, vf.n as u32, vf.hd as u32])?;
            if let Some(tap) = vo.get("tap_out") {
                if tap.len() != 2 || tap[0] as usize != vf.n || tap[1] == 0 { return Err(invalid("invalid recurrent v8 tap_out shape")); }
                verify_tap_cols = Some(tap[1] as usize);
            }
            if let Some(tr) = vo.get("gdn_trace") {
                if tr.len() != 2 || tr[0] == 0 || tr[1] == 0 { return Err(invalid("invalid recurrent v8 gdn_trace shape")); }
                verify_trace_shape = Some((tr[0] as usize, tr[1] as usize));
            }
            if !valid_ns.contains(&vf.n) { valid_ns.push(vf.n); }
            verify_n = Some(vf.n);
        }
    }
    Ok(RecurrentSpec { hidden_dim: h, ctrl_dim: cw, capacity: cap, gdn_shape, valid_ns, verify_n, verify_tap_cols, verify_trace_shape })
}

fn parse_kv_pair_spec(s: &Spec, expected_cap: Option<usize>, has_append_ctx: bool) -> Result<KvPairSpec, TtsError> {
    let get_in = |k: &str| s.inputs.get(k).ok_or_else(|| invalid(format!("kv_pair missing input {k}")));
    let (h, c, k, v) = (get_in("hidden_in")?, get_in("ctrl_in")?, get_in("k_in")?, get_in("v_in")?);
    let h_out = s.outputs.get("hidden_out").ok_or_else(|| invalid("kv_pair missing hidden_out"))?;
    if s.inputs.len() != 4 || s.outputs.len() != 1 || h.len() != 2 || c.len() != 2 || k.len() != 4 || v != k || h_out != h || h[0] != c[0] {
        return Err(invalid("invalid kv_pair tensor rank/shape"));
    }
    if h[0] == 0 || h[1] == 0 || c[1] == 0 || k[0] != 5 || k[1] != 2 || k[2] == 0 || k[3] as usize != dspark::DSPARK_HEAD_DIM {
        return Err(invalid("kv_pair must match supported DSpark shape [layers=5, kv_heads=2, cap, head_dim=256]"));
    }
    if let Some(cap) = expected_cap {
        if k[2] as usize != cap {
            return Err(invalid(format!("kv_pair capacity {} != expected {cap}", k[2])));
        }
    }
    if s.append_inputs.is_some() != s.append_outputs.is_some() {
        return Err(invalid("incomplete kv_pair append sibling spec"));
    }
    let append = if has_append_ctx {
        match (&s.append_inputs, &s.append_outputs) {
            (Some(ai), Some(ao)) => {
                if ai.len() != 2 || ao.len() != 2 {
                    return Err(invalid("kv_pair append must have exactly 2 inputs and 2 outputs"));
                }
                let (t, r) = (ai.get("taps_in").ok_or_else(|| invalid("missing taps_in"))?, ai.get("rope_in").ok_or_else(|| invalid("missing rope_in"))?);
                let (kn, vn) = (ao.get("k_new").ok_or_else(|| invalid("missing k_new"))?, ao.get("v_new").ok_or_else(|| invalid("missing v_new"))?);
                if t.len() != 2 || r.len() != 2 || kn.len() != 4 || vn != kn || t[0] != 1 || r[0] != 1 || t[1] == 0 || r[1] != k[3] || kn[0] != k[0] || kn[1] != k[1] || kn[2] != 1 || kn[3] != k[3] || t[0] > k[2] {
                    return Err(invalid("invalid kv_pair append tensor shape (requires seq_len=1, head_dim=256)"));
                }
                Some(KvPairAppendSpec { seq_len: 1, taps_dim: t[1] as usize, head_dim: r[1] as usize })
            }
            _ => None,
        }
    } else {
        None
    };
    Ok(KvPairSpec { seq_len: h[0] as usize, hidden_dim: h[1] as usize, ctrl_dim: c[1] as usize, max_seq: k[2] as usize, head_dim: k[3] as usize, append })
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

fn parse_stateless_pfs(s: &Spec, has_pf16: bool, has_v8: bool) -> Result<Vec<(Shape, Shape)>, TtsError> {
    let mut pairs = Vec::new();
    for (label, enabled, pi, po) in [
        ("pf", has_pf16, &s.pf_inputs, &s.pf_outputs),
        ("v8", has_v8, &s.v8_inputs, &s.v8_outputs),
    ] {
        if pi.is_some() != po.is_some() { return Err(invalid(format!("incomplete {label} sibling spec"))); }
        if enabled {
            if let (Some(i), Some(o)) = (pi, po) { pairs.push((Shape::parse(i)?, Shape::parse(o)?)); }
        }
    }
    Ok(pairs)
}

struct Graph {
    inputs: Vec<Shape>, output: Option<Shape>, pfs: Vec<(Shape, Shape)>,
    recurrent: Option<RecurrentSpec>, kv_pair: Option<KvPairSpec>, effective_prefill: usize, handle: Arc<dyn CompiledSubgraph>,
}

/// Resolve default `PerfHint` from `ACE_PERF_HINT` (default `Burst`).
pub fn perf_hint_from_env() -> PerfHint {
    parse_perf_hint(std::env::var("ACE_PERF_HINT").ok().as_deref())
}

fn parse_perf_hint_strict(raw: &str) -> Option<PerfHint> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "burst" => Some(PerfHint::Burst),
        "sustained" => Some(PerfHint::Sustained),
        "balanced" => Some(PerfHint::Balanced),
        "eco" | "low_balanced" => Some(PerfHint::Eco),
        _ => None,
    }
}

fn parse_perf_hint(raw: Option<&str>) -> PerfHint {
    raw.and_then(parse_perf_hint_strict).unwrap_or(PerfHint::Burst)
}

/// Pure env-parameterized stage `PerfHint` policy returning `(lm_perf, flow_perf)`.
///
/// Honors explicit `env_global` (`ACE_PERF_HINT`) across both stages and optional
/// `env_flow` (`ACE_FLOW_PERF_HINT`) overriding `flow_perf`. Otherwise adapts to
/// background prebuffering and live `ThermalLevel`:
/// - `thermal >= Moderate` -> `(Balanced, Eco)`
/// - `is_background || thermal == Light` -> `(Sustained, Eco)`
/// - foreground cold (`!is_background && thermal == None`) -> `(Burst, Balanced)`
pub fn select_stage_perf_hints_with_env(
    is_background: bool,
    thermal: ThermalLevel,
    env_global: Option<&str>,
    env_flow: Option<&str>,
) -> (PerfHint, PerfHint) {
    let (base_lm, base_flow) = match env_global.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let global = parse_perf_hint_strict(raw).unwrap_or(PerfHint::Burst);
            (global, global)
        }
        None => {
            if thermal >= ThermalLevel::Moderate {
                (PerfHint::Balanced, PerfHint::Eco)
            } else if is_background || thermal == ThermalLevel::Light {
                (PerfHint::Sustained, PerfHint::Eco)
            } else {
                (PerfHint::Burst, PerfHint::Balanced)
            }
        }
    };
    let flow = env_flow
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(parse_perf_hint_strict)
        .unwrap_or(base_flow);
    (base_lm, flow)
}

/// Resolve `(lm_perf, flow_perf)` using live `ACE_PERF_HINT` / `ACE_FLOW_PERF_HINT` env vars.
pub fn select_stage_perf_hints(is_background: bool, thermal: ThermalLevel) -> (PerfHint, PerfHint) {
    let env_global = std::env::var("ACE_PERF_HINT").ok();
    let env_flow = std::env::var("ACE_FLOW_PERF_HINT").ok();
    select_stage_perf_hints_with_env(
        is_background,
        thermal,
        env_global.as_deref(),
        env_flow.as_deref(),
    )
}

/// Resolve `PerfHint` for Stage 1 text encoding (`lyrics0..1`, `prompt0..1`).
/// Honors explicit `env_global` (`ACE_PERF_HINT`), otherwise uses `Sustained`.
pub fn select_text_perf_hint_with_env(env_global: Option<&str>) -> PerfHint {
    match env_global.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => parse_perf_hint_strict(raw).unwrap_or(PerfHint::Burst),
        None => PerfHint::Sustained,
    }
}

/// Resolve Stage 1 text encoder `PerfHint` from `ACE_PERF_HINT` (default `Sustained`).
pub fn select_text_perf_hint() -> PerfHint {
    let env_global = std::env::var("ACE_PERF_HINT").ok();
    select_text_perf_hint_with_env(env_global.as_deref())
}

/// Pure env-parameterized `PerfHint` policy for the NPU FP16 vocoder (`dec_pre`/`dec_front`/`dec_tail`).
///
/// Honors explicit `env_dec` (`ACE_DEC_PERF_HINT`) first, then `env_global` (`ACE_PERF_HINT`).
/// Otherwise uses:
/// - foreground cold (`!is_background && thermal == None`) -> `PerfHint::Burst`
/// - background prebuffer or warm (`is_background || thermal >= Light`) -> `PerfHint::Balanced`
pub fn select_decoder_perf_hint_with_env(
    is_background: bool,
    thermal: ThermalLevel,
    env_global: Option<&str>,
    env_dec: Option<&str>,
) -> PerfHint {
    if let Some(raw) = env_dec.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(p) = parse_perf_hint_strict(raw) {
            return p;
        }
    }
    if let Some(raw) = env_global.map(str::trim).filter(|s| !s.is_empty()) {
        return parse_perf_hint_strict(raw).unwrap_or(PerfHint::Burst);
    }
    if !is_background && thermal == ThermalLevel::None {
        PerfHint::Burst
    } else {
        PerfHint::Balanced
    }
}

/// Resolve NPU decoder `PerfHint` using live `ACE_PERF_HINT` / `ACE_DEC_PERF_HINT` env vars.
pub fn select_decoder_perf_hint(is_background: bool, thermal: ThermalLevel) -> PerfHint {
    let env_global = std::env::var("ACE_PERF_HINT").ok();
    let env_dec = std::env::var("ACE_DEC_PERF_HINT").ok();
    select_decoder_perf_hint_with_env(
        is_background,
        thermal,
        env_global.as_deref(),
        env_dec.as_deref(),
    )
}

const fn perf_to_u8(perf: PerfHint) -> u8 {
    match perf {
        PerfHint::Burst => 0,
        PerfHint::Sustained => 1,
        PerfHint::Balanced => 2,
        PerfHint::Eco => 3,
    }
}

const fn perf_from_u8(raw: u8) -> PerfHint {
    match raw {
        0 => PerfHint::Burst,
        1 => PerfHint::Sustained,
        2 => PerfHint::Balanced,
        3 => PerfHint::Eco,
        _ => PerfHint::Sustained,
    }
}

type AssetBinding = ([u8; 16], (usize, usize, usize, usize, usize));

struct GraphsState {
    active: Option<Arc<BTreeMap<String, Graph>>>,
    epoch: u64,
}

static NEXT_FLASH_INSTANCE_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

fn alloc_flash_instance_id() -> u64 {
    NEXT_FLASH_INSTANCE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Model-owned handle wrapping a group of compiled ACE subgraphs on an ABI v3 plugin.
pub struct Flash {
    instance_id: u64,
    backend: Arc<dyn AccelBackend>,
    bundle_dir: PathBuf,
    flat_layout: bool,
    cfg_model_fp: Option<[u8; 16]>,
    bound_fp: Option<[u8; 16]>, bound_dims: Option<(usize, usize, usize, usize, usize)>,
    catalog: BTreeMap<String, Spec>,
    expected_recurrent: Option<ExpectedRecurrent>,
    perf: AtomicU8,
    graphs: Mutex<GraphsState>,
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
        Self::open_with_dirs_perf(runtime_dir, bundle_dir, ids, cfg, assets, perf_hint_from_env())
    }
    /// Open using separate plugin and bundle dirs with an explicit initial `PerfHint`.
    pub fn open_with_dirs_perf(runtime_dir: &Path, bundle_dir: &Path, ids: &[&str], cfg: &AceConfig, assets: &assets::AceAssets, perf: PerfHint) -> Result<Self, TtsError> {
        cfg.verify_against_assets(assets)?;
        let exp = ExpectedRecurrent { capacity: cfg.capacity, hidden: config::LM_WIDTH, ctrl_w: cfg.ctrl_width()?, prefill: cfg.prefill };
        let fallback = cfg.npu_decoder.as_ref().map(npu_decoder_fallback_specs).transpose()?;
        Self::open_inner_with_specs(runtime_dir, bundle_dir, ids, cfg.target_arch()?, perf, Some(exp), cfg.flat_layout, cfg.model_fp, Some((assets.model_fp(), assets.dims_tuple())), fallback.as_ref())
    }
    pub fn instance_id(&self) -> u64 { self.instance_id }
    pub fn perf_hint(&self) -> PerfHint { perf_from_u8(self.perf.load(Ordering::Acquire)) }
    pub fn set_perf_hint(&self, perf: PerfHint) { self.perf.store(perf_to_u8(perf), Ordering::Release); }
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
        Self::open_inner_with_specs(runtime_dir, bundle_dir, ids, arch, perf, expected_recurrent, flat_layout, cfg_model_fp, bound, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn open_inner_with_specs(runtime_dir: &Path, bundle_dir: &Path, ids: &[&str], arch: u16, perf: PerfHint, expected_recurrent: Option<ExpectedRecurrent>, flat_layout: bool, cfg_model_fp: Option<[u8; 16]>, bound: Option<AssetBinding>, fallback_specs: Option<&BTreeMap<String, Spec>>) -> Result<Self, TtsError> {
        let library = AccelPluginLibrary::load_qnn_for_arch(runtime_dir, arch).map_err(TtsError::Internal)?;
        let target = AccelTarget::from_tag(&format!("qnn:v{arch}")).ok_or_else(|| invalid(format!("invalid target arch v{arch}")))?;
        let backend = PluginAccelBackend::new(Arc::new(library), runtime_dir.to_owned(), target, Arc::new(AccelBackendHealth::new()));
        Self::from_backend_with_specs(Arc::new(backend), bundle_dir, ids, perf, expected_recurrent, flat_layout, cfg_model_fp, bound, fallback_specs)
    }
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_backend(backend: Arc<dyn AccelBackend>, bundle_dir: &Path, ids: &[&str], perf: PerfHint, expected_recurrent: Option<ExpectedRecurrent>, flat_layout: bool, cfg_model_fp: Option<[u8; 16]>, bound: Option<AssetBinding>) -> Result<Self, TtsError> {
        Self::from_backend_with_specs(backend, bundle_dir, ids, perf, expected_recurrent, flat_layout, cfg_model_fp, bound, None)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_backend_with_specs(backend: Arc<dyn AccelBackend>, bundle_dir: &Path, ids: &[&str], perf: PerfHint, expected_recurrent: Option<ExpectedRecurrent>, flat_layout: bool, cfg_model_fp: Option<[u8; 16]>, bound: Option<AssetBinding>, fallback_specs: Option<&BTreeMap<String, Spec>>) -> Result<Self, TtsError> {
        let mut catalog = BTreeMap::new();
        for &id in ids {
            validate_subgraph_id(id)?;
            let audit_path = if flat_layout { bundle_dir.join(format!("{id}.audit.json")) } else { bundle_dir.join(id).join("audit.json") };
            let bytes = std::fs::read(&audit_path).map_err(|e| invalid(format!("read audit for subgraph {id}: {e}")))?;
            let spec = if let Some(fb) = fallback_specs.and_then(|m| m.get(id)) {
                let val: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| invalid(format!("parse audit for subgraph {id}: {e}")))?;
                if !val.is_object() {
                    return Err(invalid(format!("audit for subgraph {id} must be a JSON object")));
                }
                if let Some(raw_in) = val.get("inputs") {
                    let parsed: BTreeMap<String, Vec<u32>> = serde_json::from_value(raw_in.clone())
                        .map_err(|e| invalid(format!("parse field inputs for subgraph {id}: {e}")))?;
                    if parsed != fb.inputs {
                        return Err(invalid(format!("field inputs mismatch for subgraph {id} vs manifest npu_decoder")));
                    }
                }
                if let Some(raw_out) = val.get("outputs") {
                    let parsed: BTreeMap<String, Vec<u32>> = serde_json::from_value(raw_out.clone())
                        .map_err(|e| invalid(format!("parse field outputs for subgraph {id}: {e}")))?;
                    if parsed != fb.outputs {
                        return Err(invalid(format!("field outputs mismatch for subgraph {id} vs manifest npu_decoder")));
                    }
                }
                let mut resolved = fb.clone();
                if let Some(sha) = val.get("source_sha256").and_then(serde_json::Value::as_str) {
                    resolved.source_sha256 = sha.to_string();
                }
                resolved
            } else {
                serde_json::from_slice(&bytes).map_err(|e| invalid(format!("parse audit for subgraph {id}: {e}")))?
            };
            catalog.insert(id.to_string(), spec);
        }
        Ok(Self { instance_id: alloc_flash_instance_id(), backend, bundle_dir: bundle_dir.to_owned(), flat_layout, cfg_model_fp, bound_fp: bound.map(|b| b.0), bound_dims: bound.map(|b| b.1), catalog, expected_recurrent, perf: AtomicU8::new(perf_to_u8(perf)), graphs: Mutex::new(GraphsState { active: None, epoch: 0 }) })
    }

    fn active_graphs(&self) -> Result<Option<Arc<BTreeMap<String, Graph>>>, TtsError> {
        let guard = self.graphs.lock().map_err(|_| invalid("lock poisoned"))?;
        Ok(guard.active.clone())
    }

    /// Verify that an active recurrent shard matches the caller's `(capacity, hidden, ctrl_w)`.
    pub fn verify_recurrent_shard(&self, id: &str, capacity: usize, hidden: usize, ctrl_w: usize) -> Result<(), TtsError> {
        let graphs = self.active_graphs()?;
        let spec = graphs.as_ref().and_then(|m| m.get(id)).and_then(|g| g.recurrent.as_ref())
            .ok_or_else(|| invalid(format!("recurrent graph not active: {id}")))?;
        check_recurrent_match(spec, capacity, hidden, ctrl_w)
    }

    /// Effective prefill chunk size (`16` or `1`) actually backed by a `.pf16.ctx.onnx` sibling.
    pub fn effective_prefill_chunk(&self, id: &str) -> Result<usize, TtsError> {
        let graphs = self.active_graphs()?;
        graphs.as_ref().and_then(|m| m.get(id)).map(|g| g.effective_prefill)
            .ok_or_else(|| invalid(format!("graph not active: {id}")))
    }

    /// Whether an active stateless graph accepts an input of `elems` floats (primary or sibling).
    pub fn supports_input_len(&self, id: &str, elems: usize) -> bool {
        self.active_graphs().ok().flatten().and_then(|g| {
            let gr = g.get(id)?;
            let gi = gr.inputs.first()?;
            Some(gr.inputs.len() == 1 && (gi.len == elems || gr.pfs.iter().any(|(pi, _)| pi.len == elems)))
        }).unwrap_or(false)
    }

    /// Return reflected `.v8` verify-sibling metadata for an active recurrent shard, if loaded.
    pub fn recurrent_verify_info(&self, id: &str) -> Result<Option<RecurrentVerifyInfo>, TtsError> {
        let graphs = self.active_graphs()?;
        let spec = graphs.as_ref().and_then(|m| m.get(id)).and_then(|g| g.recurrent.as_ref())
            .ok_or_else(|| invalid(format!("recurrent graph not active: {id}")))?;
        Ok(spec.verify_n.map(|verify_n| RecurrentVerifyInfo {
            verify_n,
            gdn_shape: spec.gdn_shape,
            tap_cols: spec.verify_tap_cols,
            trace_shape: spec.verify_trace_shape,
        }))
    }

    pub fn run(&self, id: &str, x: &[f32], cancel: &CancelToken) -> Result<Vec<f32>, TtsError> {
        let mut output = Vec::new();
        self.run_into(id, x, &mut output, 0, cancel)?;
        Ok(output)
    }

    pub fn run_into(&self, id: &str, x: &[f32], y: &mut Vec<f32>, offset: usize, cancel: &CancelToken) -> Result<(), TtsError> {
        let graphs = self.active_graphs()?.ok_or_else(|| invalid("graph not active"))?;
        let g = graphs.get(id).ok_or_else(|| invalid("graph not active"))?;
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
            &AccelRunParams::new(1, self.perf_hint().to_abi()), cancel,
        )
    }

    /// Execute a multi-input stateless graph (e.g. masked varlen `dit0/1/2` and `tail`).
    pub fn run_multi(&self, id: &str, inputs: &[(&str, &[f32])], cancel: &CancelToken) -> Result<Vec<f32>, TtsError> {
        let graphs = self.active_graphs()?.ok_or_else(|| invalid("graph not active"))?;
        let g = graphs.get(id).ok_or_else(|| invalid("graph not active"))?;
        if g.recurrent.is_some() {
            return Err(invalid("recurrent graph requires run_recurrent_slot"));
        }
        let go = g.output.as_ref().ok_or_else(|| invalid("missing output shape"))?;
        let ins = build_multi_tensor_ins(&g.inputs, inputs)?;
        let mut out = vec![0.0f32; go.len];
        g.handle.run_guarded(
            id, &ins, &mut [TensorOut::new(&go.name, &mut out, go.rank, go.dims)],
            &AccelRunParams::new(1, self.perf_hint().to_abi()), cancel,
        )?;
        Ok(out)
    }

    /// Execute a `RecurrentStateful` shard on an explicit logical `slot` and sequence `pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_recurrent_slot(
        &self, id: &str, hidden_in: &[f32], ctrl_in: &[f32], n: usize,
        slot: u8, pos: usize, hidden_out: &mut [f32], cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        self.run_recurrent_slot_ext(id, hidden_in, ctrl_in, n, slot, pos, hidden_out, RecurrentExtArgs::default(), cancel)
    }

    /// Execute a `RecurrentStateful` shard with optional `.v8` `gdn_in` override and
    /// optional `tap_out` / `gdn_trace` / `gdn_out` outputs matching PR #162 plugin contract.
    #[allow(clippy::too_many_arguments)]
    pub fn run_recurrent_slot_ext(
        &self, id: &str, hidden_in: &[f32], ctrl_in: &[f32], n: usize,
        slot: u8, pos: usize, hidden_out: &mut [f32], ext: RecurrentExtArgs<'_>, cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let graphs = self.active_graphs()?.ok_or_else(|| invalid("graph not active"))?;
        let g = graphs.get(id).ok_or_else(|| invalid("graph not active"))?;
        let spec = g.recurrent.as_ref().ok_or_else(|| invalid("graph is not recurrent stateful"))?;
        let (n_u, h_u, c_u) = validate_recurrent_call(spec, hidden_in.len(), ctrl_in.len(), hidden_out.len(), n, pos)?;
        let (gr, gc) = spec.gdn_shape;
        let gdn_len = gr.checked_mul(gc).ok_or_else(|| invalid("gdn size overflow"))?;
        let mut ins = Vec::with_capacity(3);
        ins.push(TensorIn::new(c"hidden_in", hidden_in, 2, [n_u, h_u, 0, 0]));
        ins.push(TensorIn::new(c"ctrl_in", ctrl_in, 2, [n_u, c_u, 0, 0]));
        if let Some(g_in) = ext.gdn_override {
            if g_in.len() != gdn_len {
                return Err(invalid(format!("gdn_in length {} != expected {gdn_len}", g_in.len())));
            }
            ins.push(TensorIn::new(c"gdn_in", g_in, 2, [gr as u32, gc as u32, 0, 0]));
        }
        let mut outs = Vec::with_capacity(4);
        outs.push(TensorOut::new(c"hidden_out", hidden_out, 2, [n_u, h_u, 0, 0]));
        if let Some(tap) = ext.tap_out {
            let tc = spec.verify_tap_cols.ok_or_else(|| invalid(format!("{id}: tap_out unavailable")))?;
            if spec.verify_n != Some(n) || tap.len() != n.checked_mul(tc).ok_or_else(|| invalid("tap_out overflow"))? {
                return Err(invalid(format!("{id}: tap_out shape mismatch for n={n}")));
            }
            outs.push(TensorOut::new(c"tap_out", tap, 2, [n_u, tc as u32, 0, 0]));
        }
        if let Some(trace) = ext.gdn_trace_out {
            let (tr_r, tr_c) = spec.verify_trace_shape.ok_or_else(|| invalid(format!("{id}: gdn_trace unavailable")))?;
            if spec.verify_n != Some(n) || trace.len() != tr_r.checked_mul(tr_c).ok_or_else(|| invalid("gdn_trace overflow"))? {
                return Err(invalid(format!("{id}: gdn_trace shape mismatch for n={n}")));
            }
            outs.push(TensorOut::new(c"gdn_trace", trace, 2, [tr_r as u32, tr_c as u32, 0, 0]));
        }
        if let Some(g_out) = ext.gdn_out {
            if g_out.len() != gdn_len {
                return Err(invalid(format!("gdn_out length {} != expected {gdn_len}", g_out.len())));
            }
            outs.push(TensorOut::new(c"gdn_out", g_out, 2, [gr as u32, gc as u32, 0, 0]));
        }
        let mut params = AccelRunParams::new(1, self.perf_hint().to_abi());
        params.seq_pos = config::pack_recurrent_seq_pos(slot, pos)?;
        g.handle.run_guarded(id, &ins, &mut outs, &params, cancel)
    }

    /// Execute the primary draft pass of a `KvPairStateful` subgraph (e.g. `dspark_draft`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_kv_pair_draft(
        &self, id: &str, hidden_in: &[f32], ctrl_in: &[f32],
        slot: u8, pos: usize, hidden_out: &mut [f32], cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let graphs = self.active_graphs()?.ok_or_else(|| invalid("graph not active"))?;
        let g = graphs.get(id).ok_or_else(|| invalid("graph not active"))?;
        let spec = g.kv_pair.as_ref().ok_or_else(|| invalid("graph is not kv_pair stateful"))?;
        if pos > spec.max_seq {
            return Err(invalid(format!("kv_pair draft pos={pos} > max_seq={}", spec.max_seq)));
        }
        let exp_h = spec.seq_len.checked_mul(spec.hidden_dim).ok_or_else(|| invalid("kv_pair hidden overflow"))?;
        let exp_c = spec.seq_len.checked_mul(spec.ctrl_dim).ok_or_else(|| invalid("kv_pair ctrl overflow"))?;
        if hidden_in.len() != exp_h || hidden_out.len() != exp_h || ctrl_in.len() != exp_c {
            return Err(invalid("kv_pair draft tensor length mismatch"));
        }
        let mut params = AccelRunParams::new(1, self.perf_hint().to_abi());
        params.seq_pos = config::pack_recurrent_seq_pos(slot, pos)?;
        let (n_u, h_u, c_u) = (spec.seq_len as u32, spec.hidden_dim as u32, spec.ctrl_dim as u32);
        g.handle.run_guarded(
            id,
            &[TensorIn::new(c"hidden_in", hidden_in, 2, [n_u, h_u, 0, 0]), TensorIn::new(c"ctrl_in", ctrl_in, 2, [n_u, c_u, 0, 0])],
            &mut [TensorOut::new(c"hidden_out", hidden_out, 2, [n_u, h_u, 0, 0])],
            &params, cancel,
        )
    }

    /// Execute the append sibling of a `KvPairStateful` subgraph (sends empty output slice `&mut []`).
    /// Fails fast before calling FFI when `.append.ctx.onnx` is missing, shadowed by `.v8`, or shape-mismatched.
    #[allow(clippy::too_many_arguments)]
    pub fn run_kv_pair_append(
        &self, id: &str, taps_in: &[f32], rope_in: &[f32], n: usize,
        slot: u8, pos: usize, cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let graphs = self.active_graphs()?.ok_or_else(|| invalid("graph not active"))?;
        let g = graphs.get(id).ok_or_else(|| invalid("graph not active"))?;
        let spec = g.kv_pair.as_ref().ok_or_else(|| invalid("graph is not kv_pair stateful"))?;
        let a = spec.append.as_ref().ok_or_else(|| invalid(format!("{id}: append sibling unavailable or shadowed")))?;
        if n == 0 || n != a.seq_len || pos.checked_add(n).is_none_or(|e| e > spec.max_seq)
            || taps_in.len() != n.checked_mul(a.taps_dim).ok_or_else(|| invalid("taps overflow"))?
            || rope_in.len() != n.checked_mul(a.head_dim).ok_or_else(|| invalid("rope overflow"))?
        {
            return Err(invalid(format!("{id}: kv_pair append mismatch (n={n}, exp={}, pos={pos})", a.seq_len)));
        }
        let mut params = AccelRunParams::new(1, self.perf_hint().to_abi());
        params.seq_pos = config::pack_recurrent_seq_pos(slot, pos)?;
        g.handle.run_guarded(
            id,
            &[TensorIn::new(c"taps_in", taps_in, 2, [n as u32, a.taps_dim as u32, 0, 0]), TensorIn::new(c"rope_in", rope_in, 2, [n as u32, a.head_dim as u32, 0, 0])],
            &mut [], &params, cancel,
        )
    }

    /// Commit `m` tap rows (`m % append_seq == 0`) to a `KvPairStateful` slot using `dspark_append_rope`.
    /// Validates `m`, divisibility, capacity, and append sibling availability before issuing any FFI call.
    pub fn append_kv_pair_rows(
        &self, id: &str, slot: u8, pos: usize, taps: &[f32], m: usize, cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let graphs = self.active_graphs()?.ok_or_else(|| invalid("graph not active"))?;
        let g = graphs.get(id).ok_or_else(|| invalid("graph not active"))?;
        let spec = g.kv_pair.as_ref().ok_or_else(|| invalid("graph is not kv_pair stateful"))?;
        let a = spec.append.as_ref().ok_or_else(|| invalid(format!("{id}: append sibling unavailable or shadowed")))?;
        if m == 0 || !m.is_multiple_of(a.seq_len) || pos.checked_add(m).is_none_or(|e| e > spec.max_seq)
            || taps.len() != m.checked_mul(a.taps_dim).ok_or_else(|| invalid("taps overflow"))?
        {
            return Err(invalid(format!("{id}: invalid append_kv_pair_rows m={m} append_seq={} pos={pos}", a.seq_len)));
        }
        let step = a.seq_len;
        let mut params = AccelRunParams::new(1, self.perf_hint().to_abi());
        for off in (0..m).step_by(step) {
            if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
            let rope = dspark::dspark_append_rope(pos + off, step)?;
            let row = &taps[off * a.taps_dim..(off + step) * a.taps_dim];
            params.seq_pos = config::pack_recurrent_seq_pos(slot, pos + off)?;
            g.handle.run_guarded(
                id,
                &[TensorIn::new(c"taps_in", row, 2, [step as u32, a.taps_dim as u32, 0, 0]), TensorIn::new(c"rope_in", &rope, 2, [step as u32, a.head_dim as u32, 0, 0])],
                &mut [], &params, cancel,
            )?;
        }
        Ok(())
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
        if self.graphs.lock().is_ok_and(|g| g.active.is_some()) { ResidencyState::Active } else { ResidencyState::Parked }
    }
    fn memory_footprint(&self) -> MemoryFootprint { MemoryFootprint::default() }
    fn park_npu(&self) -> Result<(), TtsError> {
        let old = {
            let mut guard = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
            guard.epoch = guard.epoch.wrapping_add(1);
            guard.active.take()
        };
        drop(old);
        Ok(())
    }
    fn activate_npu(&self) -> Result<(), TtsError> {
        let start_epoch = {
            let guard = self.graphs.lock().map_err(|_| invalid("lock poisoned"))?;
            if guard.active.is_some() { return Ok(()); }
            guard.epoch
        };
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
            let has_v8 = file_nonempty(&dir.join(format!("{name}.v8.ctx.onnx")));
            // Mirrors plugin sibling precedence: `.v8.ctx.onnx` shadows `.append.ctx.onnx`.
            let has_append = !has_v8 && file_nonempty(&dir.join(format!("{name}.append.ctx.onnx")));
            let cfg_pf = self.expected_recurrent.map_or(1, |e| e.prefill);
            let is_rec = ["gdn_in", "k_in", "v_in"].iter().all(|k| s.inputs.contains_key(*k));
            let is_kv_pair = !is_rec && s.inputs.contains_key("k_in") && s.inputs.contains_key("v_in");
            let (inputs, output, pfs, recurrent, kv_pair, effective_prefill) = if is_rec {
                let eff_pf = resolve_prefill_chunk(has_pf16, pf_seq_len(s.pf_inputs.as_ref(), Some("hidden_in")), cfg_pf);
                let exp = self.expected_recurrent.ok_or_else(|| invalid("recurrent graph requires AceConfig"))?;
                (Vec::new(), None, Vec::new(), Some(validate_recurrent_spec(s, exp.capacity, exp.hidden, exp.ctrl_w, eff_pf, has_v8)?), None, eff_pf)
            } else if is_kv_pair {
                let exp_cap = self.expected_recurrent.map(|e| e.capacity);
                (Vec::new(), None, Vec::new(), None, Some(parse_kv_pair_spec(s, exp_cap, has_append)?), 1)
            } else {
                let eff_pf = resolve_prefill_chunk(has_pf16, pf_seq_len(s.pf_inputs.as_ref(), None), cfg_pf);
                let parsed_in = Shape::parse_all(&s.inputs)?;
                let parsed_out = Shape::parse(&s.outputs)?;
                let pfs = if parsed_in.len() == 1 { parse_stateless_pfs(s, has_pf16, has_v8)? } else { Vec::new() };
                (parsed_in, Some(parsed_out), pfs, None, None, eff_pf)
            };
            let handle = self.backend.open_subgraph(name, &dir, fp, self.perf_hint())?;
            graphs.insert(name.clone(), Graph { inputs, output, pfs, recurrent, kv_pair, effective_prefill, handle });
        }
        let built = Arc::new(graphs);
        let (discarded, superseded) = {
            let mut guard = self.graphs.lock().map_err(|_| invalid("lock poisoned"))?;
            if guard.epoch != start_epoch {
                (Some(built), true)
            } else if guard.active.is_some() {
                (Some(built), false)
            } else {
                guard.active = Some(built);
                (None, false)
            }
        };
        drop(discarded);
        if superseded {
            return Err(TtsError::Cancelled);
        }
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
    use crate::music;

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
            flat_layout: true, model_fp: Some([0x7E; 16]), dspark: None, short_dit: None, npu_decoder: None,
            render_profiles: RenderProfiles::default(), solver_override: None,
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
        let rec = validate_recurrent_spec(&rec_pf16, 328, 2048, 512, 16, false).unwrap();
        assert_eq!(rec.valid_ns, vec![1, 16]);
        assert_eq!(validate_recurrent_call(&rec, 16 * 2048, 16 * 512, 16 * 2048, 16, 312).unwrap(), (16, 2048, 512));
        assert!(validate_recurrent_call(&rec, 16 * 2048, 16 * 512, 16 * 2048, 16, 313).is_err());
        assert!(validate_recurrent_call(&rec, 8 * 2048, 8 * 512, 8 * 2048, 8, 0).is_err());
        assert!(validate_recurrent_call(&rec, 2047, 512, 2048, 1, 0).is_err());

        // Regression: manifest cap=328 vs graph k_in cap=344 share ctrl_width=512 and must fail fast.
        let cap_mismatch: Spec = serde_json::from_str(&format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,2048],"ctrl_in":[1,512],"gdn_in":[6576,128],"k_in":[4,344,128],"v_in":[4,344,128]}},"outputs":{{"hidden_out":[1,2048]}}}}"#
        )).unwrap();
        assert!(validate_recurrent_spec(&cap_mismatch, 328, 2048, 512, 1, false).is_err());
        assert!(validate_recurrent_spec(&rec_pf16, 328, 2048, 640, 1, false).is_err());
        assert!(validate_recurrent_spec(&rec_pf16, 328, 1024, 512, 1, false).is_err());
        assert!(validate_recurrent_spec(&cap_mismatch, 344, 2048, 512, 16, false).is_err());
        assert!(check_recurrent_match(&rec, 328, 2048, 512).is_ok());
        assert!(check_recurrent_match(&rec, 344, 2048, 512).is_err() && check_recurrent_match(&rec, 328, 1024, 512).is_err() && check_recurrent_match(&rec, 328, 2048, 640).is_err());

        let pf8: Spec = serde_json::from_str(&format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,2048]}},"outputs":{{"y":[1,2048]}},"pf_inputs":{{"x":[16,2048]}},"pf_outputs":{{"y":[16,2048]}},"v8_inputs":{{"x":[8,2048]}},"v8_outputs":{{"y":[8,2048]}}}}"#
        )).unwrap();
        assert_eq!(parse_stateless_pfs(&pf8, false, false).unwrap().len(), 0);
        assert_eq!(parse_stateless_pfs(&pf8, false, true).unwrap()[0].0.len, 8 * 2048);
        assert_eq!(parse_stateless_pfs(&pf8, true, true).unwrap().len(), 2);
        let half: Spec = serde_json::from_str(&format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,2048]}},"outputs":{{"y":[1,2048]}},"pf_inputs":{{"x":[16,2048]}}}}"#
        )).unwrap();
        assert!(parse_stateless_pfs(&half, false, false).is_err());

        // Recurrent .v8 verify + optional tap_out / gdn_trace + KvPairStateful wrapper tests.
        type TensorLog = Arc<Mutex<Vec<(String, Vec<u32>, usize)>>>;
        struct SpySg { h: Arc<AccelBackendHealth>, info: voice_hal::plugin_abi::AccelInfo, li: TensorLog, lo: TensorLog, sp: Arc<Mutex<u32>>, calls: Arc<Mutex<usize>> }
        impl CompiledSubgraph for SpySg {
            fn subgraph_id(&self) -> &str { "spy" }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
            fn run_raw(&self, ins: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], p: &AccelRunParams) -> Result<(), String> {
                *self.calls.lock().unwrap() += 1;
                *self.li.lock().unwrap() = ins.iter().map(|t| (t.name.to_string_lossy().into(), t.dims[..t.rank as usize].to_vec(), t.data.len())).collect();
                *self.lo.lock().unwrap() = outs.iter().map(|t| (t.name.to_string_lossy().into(), t.dims[..t.rank as usize].to_vec(), t.data.len())).collect();
                *self.sp.lock().unwrap() = p.seq_pos;
                for o in outs.iter_mut() { o.data.fill(1.0); }
                Ok(())
            }
        }
        struct SpyBe { h: Arc<AccelBackendHealth>, li: TensorLog, lo: TensorLog, sp: Arc<Mutex<u32>>, calls: Arc<Mutex<usize>> }
        impl AccelBackend for SpyBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
            fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(SpySg { h: self.h.clone(), info, li: self.li.clone(), lo: self.lo.clone(), sp: self.sp.clone(), calls: self.calls.clone() }))
            }
        }
        let tmp = TempTestDir::new("ext_wrappers");
        let (rec_dir, kp_dir) = (tmp.0.join("music0"), tmp.0.join("dspark_draft"));
        std::fs::create_dir_all(&rec_dir).unwrap();
        std::fs::create_dir_all(&kp_dir).unwrap();
        std::fs::write(rec_dir.join("music0.v8.ctx.onnx"), b"stub").unwrap();
        std::fs::write(rec_dir.join("audit.json"), format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,4],"ctrl_in":[1,128],"gdn_in":[2,4],"k_in":[2,16,4],"v_in":[2,16,4]}},"outputs":{{"hidden_out":[1,4],"gdn_out":[2,4],"k_new":[2,1,4],"v_new":[2,1,4]}},"v8_inputs":{{"hidden_in":[8,4],"ctrl_in":[8,128],"gdn_in":[2,4],"k_in":[2,16,4],"v_in":[2,16,4]}},"v8_outputs":{{"hidden_out":[8,4],"gdn_out":[2,4],"k_new":[2,8,4],"v_new":[2,8,4],"tap_out":[8,4],"gdn_trace":[3,4]}}}}"#
        )).unwrap();
        let kp_audit = format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,4],"ctrl_in":[8,384],"k_in":[5,2,16,256],"v_in":[5,2,16,256]}},"outputs":{{"hidden_out":[8,4]}},"append_inputs":{{"taps_in":[1,8],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#
        );
        std::fs::write(kp_dir.join("audit.json"), &kp_audit).unwrap();
        std::fs::write(kp_dir.join("dspark_draft.append.ctx.onnx"), b"stub").unwrap();
        let (li, lo, sp, calls) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(0)), Arc::new(Mutex::new(0)));
        let mk = |c: &Arc<Mutex<usize>>| Arc::new(SpyBe { h: Arc::new(AccelBackendHealth::new()), li: li.clone(), lo: lo.clone(), sp: sp.clone(), calls: c.clone() });
        let exp = ExpectedRecurrent { capacity: 16, hidden: 4, ctrl_w: 128, prefill: 1 };
        let flash = Flash::from_backend(mk(&calls), &tmp.0, &["music0", "dspark_draft"], PerfHint::Burst, Some(exp), false, None, None).unwrap();
        flash.activate_npu().unwrap();
        assert_eq!(flash.recurrent_verify_info("music0").unwrap().unwrap(), RecurrentVerifyInfo { verify_n: 8, gdn_shape: (2, 4), tap_cols: Some(4), trace_shape: Some((3, 4)) });
        let (mut ho, mut tap, mut tr, mut go) = (vec![0.0; 32], vec![0.0; 32], vec![0.0; 12], vec![0.0; 8]);
        flash.run_recurrent_slot_ext("music0", &[0.0; 32], &[0.0; 8 * 128], 8, 1, 4, &mut ho, RecurrentExtArgs { gdn_override: Some(&[0.5; 8]), tap_out: Some(&mut tap), gdn_trace_out: Some(&mut tr), gdn_out: Some(&mut go) }, &CancelToken::new()).unwrap();
        assert_eq!(*sp.lock().unwrap(), config::pack_recurrent_seq_pos(1, 4).unwrap());
        assert_eq!(li.lock().unwrap().iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), vec!["hidden_in", "ctrl_in", "gdn_in"]);
        assert_eq!(lo.lock().unwrap().iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), vec!["hidden_out", "tap_out", "gdn_trace", "gdn_out"]);

        let mut dho = vec![0.0; 32];
        flash.run_kv_pair_draft("dspark_draft", &[0.0; 32], &[0.0; 8 * 384], 0, 5, &mut dho, &CancelToken::new()).unwrap();
        assert_eq!(lo.lock().unwrap().len(), 1);
        for m in 1..=8 {
            let c0 = *calls.lock().unwrap();
            let taps = vec![0.0f32; m * 8];
            flash.append_kv_pair_rows("dspark_draft", 0, 0, &taps, m, &CancelToken::new()).unwrap();
            assert!(lo.lock().unwrap().is_empty());
            assert_eq!((*calls.lock().unwrap() - c0, *sp.lock().unwrap()), (m, config::pack_recurrent_seq_pos(0, m - 1).unwrap()));
        }
        // Negative: bad append_seq/head_dim/extra I/O, missing/shadowed append, and capacity mismatch fail before FFI.
        let calls_before = *calls.lock().unwrap();
        assert!(flash.run_kv_pair_append("dspark_draft", &[0.0; 16], &[0.0; 512], 2, 0, 5, &CancelToken::new()).is_err());
        assert_eq!(*calls.lock().unwrap(), calls_before);
        for bad_kp in [
            kp_audit.replace(",256]", ",128]"),
            kp_audit.replace("[1,8]", "[8,8]").replace("[1,256]", "[8,256]").replace("[5,2,1,256]", "[5,2,8,256]"),
            kp_audit.replace(r#""rope_in":[1,256]"#, r#""rope_in":[1,256],"extra":[1,1]"#),
            kp_audit.replace(r#""v_new":[5,2,1,256]"#, r#""v_new":[5,2,1,256],"extra":[1,1]"#),
        ] {
            std::fs::write(kp_dir.join("audit.json"), &bad_kp).unwrap();
            let fb = Flash::from_backend(mk(&calls), &tmp.0, &["dspark_draft"], PerfHint::Burst, Some(exp), false, None, None).unwrap();
            assert!(fb.activate_npu().is_err(), "expected reject: {bad_kp}");
        }
        assert_eq!(*calls.lock().unwrap(), calls_before);
        std::fs::write(kp_dir.join("audit.json"), &kp_audit).unwrap();
        std::fs::write(kp_dir.join("dspark_draft.v8.ctx.onnx"), b"shadow").unwrap();
        let f_sh = Flash::from_backend(mk(&calls), &tmp.0, &["dspark_draft"], PerfHint::Burst, Some(exp), false, None, None).unwrap();
        f_sh.activate_npu().unwrap();
        assert!(f_sh.append_kv_pair_rows("dspark_draft", 0, 0, &[0.0; 8], 1, &CancelToken::new()).is_err());
        assert_eq!(*calls.lock().unwrap(), calls_before);
        let _ = std::fs::remove_file(kp_dir.join("dspark_draft.v8.ctx.onnx"));
        let _ = std::fs::remove_file(kp_dir.join("dspark_draft.append.ctx.onnx"));
        let f_no = Flash::from_backend(mk(&calls), &tmp.0, &["dspark_draft"], PerfHint::Burst, Some(exp), false, None, None).unwrap();
        f_no.activate_npu().unwrap();
        assert!(f_no.run_kv_pair_append("dspark_draft", &[0.0; 8], &[0.0; 256], 1, 0, 0, &CancelToken::new()).is_err());
        assert_eq!(*calls.lock().unwrap(), calls_before);
        let f_cap = Flash::from_backend(mk(&calls), &tmp.0, &["dspark_draft"], PerfHint::Burst, Some(ExpectedRecurrent { capacity: 32, ..exp }), false, None, None).unwrap();
        assert!(f_cap.activate_npu().is_err());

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
        assert_eq!(parse_perf_hint(Some("eco")), PerfHint::Eco);
        assert_eq!(parse_perf_hint(Some("low_balanced")), PerfHint::Eco);
        assert_eq!(parse_perf_hint(Some("  LOW_BALANCED ")), PerfHint::Eco);
        assert_eq!(parse_perf_hint(Some("unknown")), PerfHint::Burst);
        assert_eq!(parse_perf_hint(Some("")), PerfHint::Burst);
        if std::env::var_os("ACE_PERF_HINT").is_none() {
            assert_eq!(perf_hint_from_env(), PerfHint::Burst);
        }
    }

    #[test]
    fn select_stage_perf_hints_policy_and_env_overrides() {
        // Default policy matrix (no env overrides).
        assert_eq!(
            select_stage_perf_hints_with_env(false, ThermalLevel::None, None, None),
            (PerfHint::Burst, PerfHint::Balanced)
        );
        assert_eq!(
            select_stage_perf_hints_with_env(true, ThermalLevel::None, None, None),
            (PerfHint::Sustained, PerfHint::Eco)
        );
        assert_eq!(
            select_stage_perf_hints_with_env(false, ThermalLevel::Light, None, None),
            (PerfHint::Sustained, PerfHint::Eco)
        );
        assert_eq!(
            select_stage_perf_hints_with_env(true, ThermalLevel::Light, None, None),
            (PerfHint::Sustained, PerfHint::Eco)
        );
        for level in [ThermalLevel::Moderate, ThermalLevel::Severe, ThermalLevel::Critical] {
            assert_eq!(
                select_stage_perf_hints_with_env(false, level, None, None),
                (PerfHint::Balanced, PerfHint::Eco)
            );
            assert_eq!(
                select_stage_perf_hints_with_env(true, level, None, None),
                (PerfHint::Balanced, PerfHint::Eco)
            );
        }

        // Global ACE_PERF_HINT override applies to both stages; ACE_FLOW_PERF_HINT overrides flow.
        assert_eq!(
            select_stage_perf_hints_with_env(false, ThermalLevel::Critical, Some("burst"), None),
            (PerfHint::Burst, PerfHint::Burst)
        );
        assert_eq!(
            select_stage_perf_hints_with_env(false, ThermalLevel::None, Some("sustained"), Some("low_balanced")),
            (PerfHint::Sustained, PerfHint::Eco)
        );
        assert_eq!(
            select_stage_perf_hints_with_env(false, ThermalLevel::None, None, Some("eco")),
            (PerfHint::Burst, PerfHint::Eco)
        );
        assert_eq!(
            select_stage_perf_hints_with_env(false, ThermalLevel::None, None, Some("bogus")),
            (PerfHint::Burst, PerfHint::Balanced)
        );

        // Text encoder defaults to Sustained and honors ACE_PERF_HINT.
        assert_eq!(select_text_perf_hint_with_env(None), PerfHint::Sustained);
        assert_eq!(select_text_perf_hint_with_env(Some("low_balanced")), PerfHint::Eco);
        assert_eq!(select_text_perf_hint_with_env(Some("burst")), PerfHint::Burst);
    }

    #[test]
    fn flash_dynamic_perf_hint_updates_run_params_without_reopen() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct PerfSpySg {
            h: Arc<AccelBackendHealth>,
            info: voice_hal::plugin_abi::AccelInfo,
            seen_perfs: Arc<Mutex<Vec<u32>>>,
        }
        impl CompiledSubgraph for PerfSpySg {
            fn subgraph_id(&self) -> &str { "front" }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
                self.seen_perfs.lock().unwrap().push(params.perf_hint);
                outs[0].data.fill(0.0);
                Ok(())
            }
        }
        struct PerfSpyBe {
            h: Arc<AccelBackendHealth>,
            opens: Arc<AtomicUsize>,
            seen_perfs: Arc<Mutex<Vec<u32>>>,
        }
        impl AccelBackend for PerfSpyBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
            fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                self.opens.fetch_add(1, Ordering::SeqCst);
                let info = voice_hal::plugin_abi::AccelInfo {
                    abi_version: 3, max_batch: 1, flags: 0,
                    backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into(),
                };
                Ok(Arc::new(PerfSpySg { h: self.h.clone(), info, seen_perfs: self.seen_perfs.clone() }))
            }
        }

        let tmp = TempTestDir::new("dyn_perf");
        std::fs::write(
            tmp.0.join("front.audit.json"),
            format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,4]}},"outputs":{{"y":[1,4]}}}}"#),
        ).unwrap();
        let opens = Arc::new(AtomicUsize::new(0));
        let seen_perfs = Arc::new(Mutex::new(Vec::new()));
        let be = Arc::new(PerfSpyBe { h: Arc::new(AccelBackendHealth::new()), opens: opens.clone(), seen_perfs: seen_perfs.clone() });
        let flash = Flash::from_backend(be, &tmp.0, &["front"], PerfHint::Burst, None, true, Some([0x33; 16]), None).unwrap();
        flash.activate_npu().unwrap();

        let x = [0.0f32; 4];
        let cancel = CancelToken::new();
        flash.run("front", &x, &cancel).unwrap();
        flash.set_perf_hint(PerfHint::Sustained);
        flash.run("front", &x, &cancel).unwrap();
        flash.set_perf_hint(PerfHint::Eco);
        flash.run("front", &x, &cancel).unwrap();
        flash.set_perf_hint(PerfHint::Balanced);
        flash.run("front", &x, &cancel).unwrap();

        assert_eq!(opens.load(Ordering::SeqCst), 1);
        assert_eq!(
            *seen_perfs.lock().unwrap(),
            vec![
                voice_hal::plugin_abi::AccelPerfHint::Burst as u32,
                voice_hal::plugin_abi::AccelPerfHint::Sustained as u32,
                voice_hal::plugin_abi::AccelPerfHint::Eco as u32,
                voice_hal::plugin_abi::AccelPerfHint::Balanced as u32,
            ]
        );
    }

    #[test]
    fn flash_short_locks_allow_park_during_run_and_activate() {
        use std::sync::{atomic::{AtomicBool, Ordering}, Condvar};

        struct BlockingSg {
            h: Arc<AccelBackendHealth>,
            info: voice_hal::plugin_abi::AccelInfo,
            entered: Arc<(Mutex<bool>, Condvar)>,
            release: Arc<(Mutex<bool>, Condvar)>,
            dropped: Arc<AtomicBool>,
        }
        impl Drop for BlockingSg {
            fn drop(&mut self) { self.dropped.store(true, Ordering::SeqCst); }
        }
        impl CompiledSubgraph for BlockingSg {
            fn subgraph_id(&self) -> &str { "blk" }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
                {
                    let (mu, cv) = &*self.entered;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
                let (mu, cv) = &*self.release;
                let mut g = mu.lock().unwrap();
                while !*g { g = cv.wait(g).unwrap(); }
                for o in outs { o.data.fill(1.0); }
                Ok(())
            }
        }
        struct BlockingBe {
            h: Arc<AccelBackendHealth>,
            open_entered: Arc<(Mutex<bool>, Condvar)>,
            open_release: Arc<(Mutex<bool>, Condvar)>,
            run_entered: Arc<(Mutex<bool>, Condvar)>,
            run_release: Arc<(Mutex<bool>, Condvar)>,
            sg_dropped: Arc<AtomicBool>,
            block_open: AtomicBool,
        }
        impl AccelBackend for BlockingBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
            fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                if self.block_open.load(Ordering::SeqCst) {
                    {
                        let (mu, cv) = &*self.open_entered;
                        *mu.lock().unwrap() = true;
                        cv.notify_all();
                    }
                    let (mu, cv) = &*self.open_release;
                    let mut g = mu.lock().unwrap();
                    while !*g { g = cv.wait(g).unwrap(); }
                }
                let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(BlockingSg { h: self.h.clone(), info, entered: self.run_entered.clone(), release: self.run_release.clone(), dropped: self.sg_dropped.clone() }))
            }
        }

        let tmp = TempTestDir::new("flash_short_lock");
        std::fs::write(tmp.0.join("front.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,4]}},"outputs":{{"y":[1,4]}}}}"#)).unwrap();
        let open_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let open_release = Arc::new((Mutex::new(false), Condvar::new()));
        let run_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let run_release = Arc::new((Mutex::new(false), Condvar::new()));
        let sg_dropped = Arc::new(AtomicBool::new(false));
        let be = Arc::new(BlockingBe {
            h: Arc::new(AccelBackendHealth::new()),
            open_entered: open_entered.clone(), open_release: open_release.clone(),
            run_entered: run_entered.clone(), run_release: run_release.clone(),
            sg_dropped: sg_dropped.clone(), block_open: AtomicBool::new(true),
        });
        let flash = Arc::new(Flash::from_backend(be.clone(), &tmp.0, &["front"], PerfHint::Burst, None, true, Some([0x11; 16]), None).unwrap());

        // 1. park_npu completes immediately while activate_npu is blocked in open_subgraph;
        //    the superseded activation returns Err(Cancelled) and drops the built subgraph.
        let f_act = flash.clone();
        let act_th = std::thread::spawn(move || f_act.activate_npu());
        {
            let (mu, cv) = &*open_entered;
            let mut g = mu.lock().unwrap();
            while !*g { g = cv.wait(g).unwrap(); }
        }
        flash.park_npu().unwrap();
        {
            let (mu, cv) = &*open_release;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        assert!(matches!(act_th.join().unwrap(), Err(TtsError::Cancelled)));
        assert_eq!(flash.residency(), ResidencyState::Parked);
        assert!(sg_dropped.load(Ordering::SeqCst));

        // 2. park_npu completes immediately while run_into is blocked inside run_guarded;
        //    run_into still finishes cleanly via its cloned Arc, then drops the subgraph.
        sg_dropped.store(false, Ordering::SeqCst);
        be.block_open.store(false, Ordering::SeqCst);
        flash.activate_npu().unwrap();
        let f_run = flash.clone();
        let run_th = std::thread::spawn(move || f_run.run("front", &[0.0; 4], &CancelToken::new()));
        {
            let (mu, cv) = &*run_entered;
            let mut g = mu.lock().unwrap();
            while !*g { g = cv.wait(g).unwrap(); }
        }
        flash.park_npu().unwrap();
        assert_eq!(flash.residency(), ResidencyState::Parked);
        assert!(!sg_dropped.load(Ordering::SeqCst), "in-flight run holds Arc until completion");
        {
            let (mu, cv) = &*run_release;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        assert_eq!(run_th.join().unwrap().unwrap(), vec![1.0; 4]);
        assert!(sg_dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn flash_concurrent_activate_no_lock_and_partial_failure_drops_outside_lock() {
        use std::sync::{atomic::{AtomicUsize, Ordering}, Condvar};

        struct CountSg { id: String, h: Arc<AccelBackendHealth>, info: voice_hal::plugin_abi::AccelInfo, drops: Arc<AtomicUsize> }
        impl Drop for CountSg { fn drop(&mut self) { self.drops.fetch_add(1, Ordering::SeqCst); } }
        impl CompiledSubgraph for CountSg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
                for o in outs { o.data.fill(1.0); }
                Ok(())
            }
        }
        struct RaceBe {
            h: Arc<AccelBackendHealth>,
            calls: AtomicUsize,
            drops: Arc<AtomicUsize>,
            first_entered: Arc<(Mutex<bool>, Condvar)>,
            first_release: Arc<(Mutex<bool>, Condvar)>,
            fail_second: std::sync::atomic::AtomicBool,
        }
        impl AccelBackend for RaceBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if self.fail_second.load(Ordering::SeqCst) {
                    if id == "b" {
                        return Err(TtsError::Internal("partial open failure".into()));
                    }
                } else if n == 0 {
                    {
                        let (mu, cv) = &*self.first_entered;
                        *mu.lock().unwrap() = true;
                        cv.notify_all();
                    }
                    let (mu, cv) = &*self.first_release;
                    let mut g = mu.lock().unwrap();
                    while !*g { g = cv.wait(g).unwrap(); }
                }
                let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(CountSg { id: id.to_string(), h: self.h.clone(), info, drops: self.drops.clone() }))
            }
        }

        let tmp = TempTestDir::new("flash_concurrent_act");
        let audit = format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,4]}},"outputs":{{"y":[1,4]}}}}"#);
        std::fs::write(tmp.0.join("a.audit.json"), &audit).unwrap();
        std::fs::write(tmp.0.join("b.audit.json"), &audit).unwrap();

        let first_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let first_release = Arc::new((Mutex::new(false), Condvar::new()));
        let drops = Arc::new(AtomicUsize::new(0));
        let be = Arc::new(RaceBe {
            h: Arc::new(AccelBackendHealth::new()),
            calls: AtomicUsize::new(0),
            drops: drops.clone(),
            first_entered: first_entered.clone(),
            first_release: first_release.clone(),
            fail_second: std::sync::atomic::AtomicBool::new(true),
        });
        let flash = Arc::new(Flash::from_backend(be.clone(), &tmp.0, &["a", "b"], PerfHint::Burst, None, true, Some([0x22; 16]), None).unwrap());

        // 1. Failed partial activation drops partial subgraph outside lock and stays Parked.
        assert!(flash.activate_npu().is_err());
        assert_eq!(flash.residency(), ResidencyState::Parked);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        // 2. Concurrent activate_npu calls do not block each other; winner stays Active,
        //    duplicate build is discarded outside the lock.
        be.fail_second.store(false, Ordering::SeqCst);
        be.calls.store(0, Ordering::SeqCst);
        drops.store(0, Ordering::SeqCst);
        let f1 = flash.clone();
        let t1 = std::thread::spawn(move || f1.activate_npu());
        {
            let (mu, cv) = &*first_entered;
            let mut g = mu.lock().unwrap();
            while !*g { g = cv.wait(g).unwrap(); }
        }
        // Second caller must finish immediately without waiting on t1.
        flash.activate_npu().unwrap();
        assert_eq!(flash.residency(), ResidencyState::Active);
        {
            let (mu, cv) = &*first_release;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        t1.join().unwrap().unwrap();
        assert_eq!(flash.residency(), ResidencyState::Active);
        assert_eq!(drops.load(Ordering::SeqCst), 2, "duplicate activation's 2 subgraphs must be dropped");
    }

    #[test]
    fn select_decoder_perf_hint_and_fallback_specs_contract() {
        assert_eq!(select_decoder_perf_hint_with_env(false, ThermalLevel::None, None, None), PerfHint::Burst);
        assert_eq!(select_decoder_perf_hint_with_env(true, ThermalLevel::None, None, None), PerfHint::Balanced);
        assert_eq!(select_decoder_perf_hint_with_env(false, ThermalLevel::Light, None, None), PerfHint::Balanced);
        assert_eq!(select_decoder_perf_hint_with_env(true, ThermalLevel::Critical, None, None), PerfHint::Balanced);
        assert_eq!(select_decoder_perf_hint_with_env(false, ThermalLevel::None, Some("eco"), None), PerfHint::Eco);
        assert_eq!(select_decoder_perf_hint_with_env(true, ThermalLevel::Critical, Some("eco"), Some("burst")), PerfHint::Burst);
        assert_eq!(select_decoder_perf_hint_with_env(false, ThermalLevel::None, Some("sustained"), Some("bogus")), PerfHint::Sustained);

        // Verify Flash accepts real ace-v5 metrics-only dec_*.audit.json via fallback_specs
        // and rejects mismatched inputs/outputs if present.
        struct NoopSg { h: Arc<AccelBackendHealth>, info: voice_hal::plugin_abi::AccelInfo }
        impl CompiledSubgraph for NoopSg {
            fn subgraph_id(&self) -> &str { "dec_pre" }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
                for o in outs { o.data.fill(0.0); }
                Ok(())
            }
        }
        struct NoopBe(Arc<AccelBackendHealth>);
        impl AccelBackend for NoopBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.0 }
            fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(NoopSg { h: self.0.clone(), info }))
            }
        }
        let meta = config::NpuDecoderMeta {
            schema_version: 1, sample_rate: 48_000, stft_scale: 4, freq_bins: 2048,
            pre: config::NpuDecoderPreMeta {
                subgraph: "dec_pre".into(), input: "latent".into(), output: "pre_out".into(),
                input_shape: [16, config::LATENT_DIM], output_shape: [2, 2, 16, 4],
                frames: 16, halo_frames: 2, stride_frames: 12,
            },
            front: config::NpuDecoderFrontMeta {
                subgraph: "dec_front".into(), input: "side_in".into(), output: "b4_out".into(),
                input_shape: [1, 2, 8, 4], output_shape: [1, 2, 32, 8],
                frames: 8, halo_frames: 1, stride_frames: 6,
            },
            tail: config::NpuDecoderTailMeta {
                subgraph: "dec_tail".into(), output: "spectrum".into(), output_shape: [1, 2, 16, 2048],
                stft_frames: 16, halo_stft: 2, stride_stft: 12, num_strips: 1, b4_freq_bins: 8,
                strips: vec![config::NpuDecoderStripMeta { input: "x_0".into(), b4_lo: 0, b4_hi: 8, out_lo: 0, out_hi: 2048 }],
            },
        };
        let fb = npu_decoder_fallback_specs(&meta).unwrap();
        let tmp = TempTestDir::new("npu_audit_fb");
        // Metrics-only audit.json (exact ace-v5 format, no inputs/outputs/source_sha256).
        std::fs::write(tmp.0.join("dec_pre.audit.json"), r#"{"subgraph":"dec_pre","vtcm_mb":8,"opt_mode":"3"}"#).unwrap();
        let be = Arc::new(NoopBe(Arc::new(AccelBackendHealth::new())));
        let flash = Flash::from_backend_with_specs(be.clone(), &tmp.0, &["dec_pre"], PerfHint::Balanced, None, true, Some([0x11; 16]), None, Some(&fb)).unwrap();
        flash.activate_npu().unwrap();
        let out = flash.run_multi("dec_pre", &[("latent", &vec![0.0; 16 * config::LATENT_DIM])], &CancelToken::new()).unwrap();
        assert_eq!(out.len(), 2 * 2 * 16 * 4);

        // Mismatched inputs in audit.json must fail closed.
        std::fs::write(tmp.0.join("dec_pre.audit.json"), r#"{"inputs":{"latent":[8,128]}}"#).unwrap();
        assert!(Flash::from_backend_with_specs(be, &tmp.0, &["dec_pre"], PerfHint::Balanced, None, true, Some([0x11; 16]), None, Some(&fb)).is_err());
    }
}
