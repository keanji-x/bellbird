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
    #[serde(default)] append_seqs: Option<Vec<usize>>,
    #[serde(default)] max_append_seq: Option<usize>,
}

impl Spec {
    /// Resolve the declaratively configured maximum batch append sequence length from
    /// audit/catalog metadata without sniffing backend filenames on disk.
    fn declared_max_append_seq(&self) -> usize {
        if let Some(m) = self.max_append_seq {
            return m;
        }
        if let Some(ref seqs) = self.append_seqs {
            return seqs.iter().copied().max().unwrap_or(0);
        }
        1
    }
}

#[derive(Debug, Clone)]
pub(crate) enum FallbackSpec {
    Strict(Spec),
    MetadataOnly(Spec),
}

const IO_SPEC_KEYS: &[&str] = &[
    "inputs",
    "outputs",
    "pf_inputs",
    "pf_outputs",
    "pf8_inputs",
    "pf8_outputs",
    "v8_inputs",
    "v8_outputs",
    "append_inputs",
    "append_outputs",
];

/// Build fallback subgraph I/O specs for bundle subgraphs whose `audit.json` may omit I/O fields.
pub(crate) fn bundle_fallback_specs(cfg: &AceConfig) -> Result<BTreeMap<String, FallbackSpec>, TtsError> {
    let mut map = BTreeMap::new();
    if let Some(ref meta) = cfg.npu_decoder {
        for (id, spec) in npu_decoder_fallback_specs(meta)? {
            map.insert(id, FallbackSpec::Strict(spec));
        }
    }
    if let Some(ref dspark) = cfg.dspark {
        if map.contains_key("head_raw") {
            return Err(invalid("duplicate fallback spec for subgraph head_raw"));
        }
        let width = u32::try_from(dspark.width).map_err(|_| invalid("dspark width exceeds u32"))?;
        let verify_n = u32::try_from(dspark.verify_n).map_err(|_| invalid("dspark verify_n exceeds u32"))?;
        let vocab = u32::try_from(config::LM_VOCAB).map_err(|_| invalid("LM_VOCAB exceeds u32"))?;
        map.insert(
            "head_raw".to_string(),
            FallbackSpec::MetadataOnly(Spec {
                source_sha256: String::new(),
                inputs: BTreeMap::from([("x".to_string(), vec![1, width])]),
                outputs: BTreeMap::from([("y".to_string(), vec![1, vocab])]),
                pf_inputs: None,
                pf_outputs: None,
                pf8_inputs: None,
                pf8_outputs: None,
                v8_inputs: Some(BTreeMap::from([("x".to_string(), vec![verify_n, width])])),
                v8_outputs: Some(BTreeMap::from([("y".to_string(), vec![verify_n, vocab])])),
                append_inputs: None,
                append_outputs: None,
                append_seqs: None,
                max_append_seq: None,
            }),
        );
    }
    Ok(map)
}

/// Build per-subgraph initial `PerfHint` overrides derived from `cfg` and live env vars.
pub(crate) fn bundle_init_perf_overrides(cfg: &AceConfig) -> BTreeMap<String, PerfHint> {
    let env_global = std::env::var("ACE_PERF_HINT").ok();
    let env_dec = std::env::var("ACE_DEC_PERF_HINT").ok();
    bundle_init_perf_overrides_with_env(cfg, env_global.as_deref(), env_dec.as_deref())
}

/// Pure env-parameterized per-subgraph initial `PerfHint` overrides.
///
/// When `cfg.npu_decoder` configures an `ace-v6` micro-kernel tail (`tail.micro_kernel = Some(mk)`),
/// maps `lo_subgraph`, `mid_subgraph`, and `hi_subgraph` to
/// `select_decoder_tail_perf_hint_with_env(true, 0, env_global, env_dec)` (defaults to
/// `PerfHint::Burst`, honoring `ACE_DEC_PERF_HINT` / `ACE_PERF_HINT`) so steady-state tail calls
/// avoid per-call `RunOptions` overrides while `dec_pre` / `dec_front` stay at `PerfHint::Balanced`.
/// Returns an empty map for `ace-v5` (no `micro_kernel`) and non-NPU-decoder configs.
pub(crate) fn bundle_init_perf_overrides_with_env(
    cfg: &AceConfig,
    env_global: Option<&str>,
    env_dec: Option<&str>,
) -> BTreeMap<String, PerfHint> {
    let mut map = BTreeMap::new();
    if let Some(mk) = cfg.npu_decoder.as_ref().and_then(|d| d.tail.micro_kernel.as_ref()) {
        let tail_init = select_decoder_tail_perf_hint_with_env(true, 0, env_global, env_dec);
        map.insert(mk.lo_subgraph.clone(), tail_init);
        map.insert(mk.mid_subgraph.clone(), tail_init);
        map.insert(mk.hi_subgraph.clone(), tail_init);
    }
    map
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
        append_seqs: None,
        max_append_seq: None,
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
    let tail_out = BTreeMap::from([(meta.tail.output.clone(), to_u32(&meta.tail.output_shape)?)]);
    let mk = meta.tail.micro_kernel.as_ref().ok_or_else(|| {
        invalid("legacy ace-v5 monolithic dec_tail is retired; micro_kernel is required")
    })?;
    let lo_w = meta.tail.strips[0].b4_hi - meta.tail.strips[0].b4_lo;
    let mid_w = meta.tail.strips[1].b4_hi - meta.tail.strips[1].b4_lo;
    let hi_last = meta.tail.strips.last().ok_or_else(|| invalid("empty tail strips"))?;
    let hi_w = hi_last.b4_hi - hi_last.b4_lo;
    map.insert(
        mk.lo_subgraph.clone(),
        make_spec(
            BTreeMap::from([(mk.x_input.clone(), to_u32(&[1, b4_c, meta.tail.stft_frames, lo_w])?)]),
            tail_out.clone(),
        ),
    );
    let mut mid_ins = BTreeMap::from([(
        mk.x_input.clone(),
        to_u32(&[1, b4_c, meta.tail.stft_frames, mid_w])?,
    )]);
    for si in &mk.snake_inputs {
        mid_ins.insert(si.name.clone(), to_u32(&[1, 1, 1, si.len])?);
    }
    map.insert(mk.mid_subgraph.clone(), make_spec(mid_ins, tail_out.clone()));
    map.insert(
        mk.hi_subgraph.clone(),
        make_spec(
            BTreeMap::from([(mk.x_input.clone(), to_u32(&[1, b4_c, meta.tail.stft_frames, hi_w])?)]),
            tail_out,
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

fn resolve_declarative_subgraph_variants(
    name: &str,
    s: &Spec,
) -> Result<(bool, bool, bool, usize), TtsError> {
    let pf = s.pf_inputs.is_some() && s.pf_outputs.is_some();
    let v8 = s.v8_inputs.is_some() && s.v8_outputs.is_some();
    let has_append_decl = s.append_inputs.is_some() || s.append_outputs.is_some();
    let has_append_meta = s.append_seqs.is_some() || s.max_append_seq.is_some();
    if s.append_inputs.is_some() != s.append_outputs.is_some() {
        return Err(invalid(format!("{name}: incomplete append sibling spec")));
    }
    if has_append_meta && !has_append_decl {
        return Err(invalid(format!(
            "{name}: append_seqs/max_append_seq declared without append_inputs/append_outputs"
        )));
    }
    if v8 && (has_append_decl || has_append_meta) {
        return Err(invalid(format!(
            "{name}: conflicting v8 and append sibling declarations"
        )));
    }
    if let (Some(max_seq), Some(seqs)) = (s.max_append_seq, s.append_seqs.as_deref()) {
        if seqs.is_empty()
            || seqs.contains(&0)
            || seqs.iter().copied().max() != Some(max_seq)
        {
            return Err(invalid(format!(
                "{name}: max_append_seq={max_seq} conflicts with append_seqs={seqs:?}"
            )));
        }
    } else if let Some(seqs) = s.append_seqs.as_deref() {
        if seqs.is_empty() || seqs.contains(&0) {
            return Err(invalid(format!("{name}: invalid append_seqs={seqs:?}")));
        }
    }
    let max_seq = if has_append_decl {
        s.declared_max_append_seq()
    } else {
        1
    };
    Ok((pf, v8, has_append_decl, max_seq))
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

/// Optional extra tensors for `Flash::run_recurrent_slot_ext` (`.v8` verify, rollback & align).
#[derive(Default)]
pub struct RecurrentExtArgs<'a> {
    pub gdn_override: Option<&'a [f32]>,
    pub tap_out: Option<&'a mut [f32]>,
    pub gdn_trace_out: Option<&'a mut [f32]>,
    pub gdn_out: Option<&'a mut [f32]>,
    pub align_attn_out: Option<&'a mut [f32]>,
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
    align_attn_cap: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct KvPairAppendSpec { seq_len: usize, max_seq_len: usize, taps_dim: usize, head_dim: usize }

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

fn parse_align_attn_cap(
    outputs: &BTreeMap<String, Vec<u32>>,
    expected_n: usize,
    expected_cap: usize,
    label: &str,
) -> Result<Option<usize>, TtsError> {
    let Some(dims) = outputs.get("align_attn") else {
        return Ok(None);
    };
    if dims.len() != 2 || dims[0] as usize != expected_n || dims[1] == 0 || dims[1] as usize > expected_cap {
        return Err(invalid(format!(
            "invalid recurrent {label} align_attn shape {dims:?} (expected [{expected_n}, 1..={expected_cap}])"
        )));
    }
    Ok(Some(dims[1] as usize))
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
    let align_attn_cap = parse_align_attn_cap(&s.outputs, 1, expected_cap, "base")?;
    let mut valid_ns = vec![1];
    match (&s.pf_inputs, &s.pf_outputs) {
        (Some(pi), Some(po)) if expected_pf_chunk > 1 => {
            let pf = parse_recurrent_dims(pi)?;
            if pf.n != expected_pf_chunk || pf.cap != expected_cap || pf.h != expected_hidden || pf.cw != expected_ctrl_w || pf.kv_h != kv_h || pf.hd != hd || pf.gdn != gdn_shape {
                return Err(invalid(format!(
                    "recurrent pf spec mismatch: got n={} cap={} h={} cw={}, expected n={expected_pf_chunk} cap={expected_cap} h={expected_hidden} cw={expected_ctrl_w}",
                    pf.n, pf.cap, pf.h, pf.cw
                )));
            }
            let pf_align = parse_align_attn_cap(po, pf.n, expected_cap, "pf")?;
            if pf_align != align_attn_cap {
                return Err(invalid(format!(
                    "recurrent pf align_attn mismatch: base={align_attn_cap:?} pf={pf_align:?}"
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
            let v8_align = parse_align_attn_cap(vo, vf.n, expected_cap, "v8")?;
            if v8_align != align_attn_cap {
                return Err(invalid(format!(
                    "recurrent v8 align_attn mismatch: base={align_attn_cap:?} v8={v8_align:?}"
                )));
            }
            if !valid_ns.contains(&vf.n) { valid_ns.push(vf.n); }
            verify_n = Some(vf.n);
        }
    }
    Ok(RecurrentSpec { hidden_dim: h, ctrl_dim: cw, capacity: cap, gdn_shape, valid_ns, verify_n, verify_tap_cols, verify_trace_shape, align_attn_cap })
}

fn parse_kv_pair_spec(s: &Spec, expected_cap: Option<usize>, has_append_ctx: bool, max_append_seq: usize) -> Result<KvPairSpec, TtsError> {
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
                if max_append_seq == 0 || max_append_seq > k[2] as usize {
                    return Err(invalid(format!("invalid kv_pair max_append_seq={max_append_seq} for capacity={}", k[2])));
                }
                Some(KvPairAppendSpec { seq_len: 1, max_seq_len: max_append_seq, taps_dim: t[1] as usize, head_dim: r[1] as usize })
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

fn parse_perf_hint(raw: Option<&str>) -> PerfHint {
    raw.and_then(PerfHint::from_str_name).unwrap_or(PerfHint::Burst)
}

/// Pure env-parameterized stage `PerfHint` policy returning `(lm_perf, flow_perf)`.
///
/// Honors explicit `env_global` (`ACE_PERF_HINT`) across both stages and optional
/// `env_flow` (`ACE_FLOW_PERF_HINT`) overriding `flow_perf`. Otherwise adapts to
/// background prebuffering and live `ThermalLevel` (backed by real-device Joules data:
/// LM `Burst` matches `Sustained` net energy while avoiding CPU big-core slowdown, and
/// DiT `Eco` cuts ~31-46% energy for <0.5 s latency):
/// - `thermal >= Severe` -> `(Balanced, Eco)`
/// - `thermal == Moderate` -> `(Sustained, Eco)`
/// - otherwise (`None` / `Light`, foreground or background) -> `(Burst, Eco)` (aligned with
///   resident `warmup` `init_perf = Eco`; real-device `v6-prof-run-1` showed `DiT Eco` matches or
///   beats `Balanced` latency while saving ~31% energy and eliminating foreground `RunOptions` overrides)
pub fn select_stage_perf_hints_with_env(
    _is_background: bool,
    thermal: ThermalLevel,
    env_global: Option<&str>,
    env_flow: Option<&str>,
) -> (PerfHint, PerfHint) {
    let (base_lm, base_flow) = match env_global.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let global = PerfHint::from_str_name(raw).unwrap_or(PerfHint::Burst);
            (global, global)
        }
        None => {
            if thermal >= ThermalLevel::Severe {
                (PerfHint::Balanced, PerfHint::Eco)
            } else if thermal == ThermalLevel::Moderate {
                (PerfHint::Sustained, PerfHint::Eco)
            } else {
                (PerfHint::Burst, PerfHint::Eco)
            }
        }
    };
    let flow = env_flow
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(PerfHint::from_str_name)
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
        Some(raw) => PerfHint::from_str_name(raw).unwrap_or(PerfHint::Burst),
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
/// Otherwise returns `PerfHint::Balanced` for all states (measured <0.15 s slower than `Burst`
/// while cutting 17-38 J/song).
pub fn select_decoder_perf_hint_with_env(
    _is_background: bool,
    _thermal: ThermalLevel,
    env_global: Option<&str>,
    env_dec: Option<&str>,
) -> PerfHint {
    if let Some(raw) = env_dec.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(p) = PerfHint::from_str_name(raw) {
            return p;
        }
    }
    if let Some(raw) = env_global.map(str::trim).filter(|s| !s.is_empty()) {
        return PerfHint::from_str_name(raw).unwrap_or(PerfHint::Burst);
    }
    PerfHint::Balanced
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

/// Pure env-parameterized `PerfHint` policy for the NPU vocoder tail stage.
///
/// For `ace-v6` micro-kernels (`is_micro_kernel == true`), returns `PerfHint::Burst` on
/// `thermal_level <= 1` (`None`/`Light`) to avoid HTP DVFS jitter on ~4.5 ms kernels, stepping
/// down to `PerfHint::Balanced` on `thermal_level >= 2` (`Moderate`/`Severe`/`Critical`).
/// For `ace-v5` monolithic `dec_tail`, delegates to [`select_decoder_perf_hint_with_env`].
pub fn select_decoder_tail_perf_hint_with_env(
    is_micro_kernel: bool,
    thermal_level: u8,
    env_global: Option<&str>,
    env_dec: Option<&str>,
) -> PerfHint {
    if !is_micro_kernel {
        return select_decoder_perf_hint_with_env(
            false,
            ThermalLevel::from(thermal_level),
            env_global,
            env_dec,
        );
    }
    if let Some(raw) = env_dec.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(p) = PerfHint::from_str_name(raw) {
            return p;
        }
    }
    if let Some(raw) = env_global.map(str::trim).filter(|s| !s.is_empty()) {
        return PerfHint::from_str_name(raw).unwrap_or(PerfHint::Burst);
    }
    if thermal_level <= 1 {
        PerfHint::Burst
    } else {
        PerfHint::Balanced
    }
}

/// Resolve NPU vocoder tail `PerfHint` using live `ACE_PERF_HINT` / `ACE_DEC_PERF_HINT` env vars.
pub fn select_decoder_tail_perf_hint(is_micro_kernel: bool, thermal_level: u8) -> PerfHint {
    let env_global = std::env::var("ACE_PERF_HINT").ok();
    let env_dec = std::env::var("ACE_DEC_PERF_HINT").ok();
    select_decoder_tail_perf_hint_with_env(
        is_micro_kernel,
        thermal_level,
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
    npu: Option<voice_hal::NpuCapability>,
    subgraph_init_perf: BTreeMap<String, PerfHint>,
    graphs: Mutex<GraphsState>,
}

pub(crate) fn check_bundle_manifest_requirements(
    bundle_dir: &Path,
    npu: &voice_hal::NpuCapability,
) -> Result<(), TtsError> {
    match voice_runtime::accel::read_bundle_manifest_catalog(
        bundle_dir,
        &mut voice_runtime::observation::Catalog::default(),
        &[],
    ) {
        voice_runtime::accel::BundleManifestStatus::Absent => Ok(()),
        voice_runtime::accel::BundleManifestStatus::Invalid => Err(invalid(format!(
            "invalid accel_bundle_manifest.json in {}",
            bundle_dir.display()
        ))),
        voice_runtime::accel::BundleManifestStatus::Valid(meta) => meta
            .requirements
            .check_device(npu)
            .map_err(|reason| invalid(format!("device capability mismatch: {reason}"))),
    }
}

impl Flash {
    pub fn open(root: &Path, ids: &[&str], arch: u16) -> Result<Self, TtsError> {
        let flat = ids.first().is_some_and(|id| root.join(format!("{id}.audit.json")).is_file());
        Self::open_inner_with_specs(root, root, ids, arch, perf_hint_from_env(), None, flat, None, None, None)
    }
    /// Open using separate plugin (`runtime_dir`) and graph bundle (`bundle_dir`) dirs bound to `assets`.
    pub fn open_with_dirs(runtime_dir: &Path, bundle_dir: &Path, ids: &[&str], cfg: &AceConfig, assets: &assets::AceAssets) -> Result<Self, TtsError> {
        Self::open_with_dirs_perf(runtime_dir, bundle_dir, ids, cfg, assets, perf_hint_from_env())
    }
    /// Open using separate plugin and bundle dirs with an explicit initial `PerfHint`.
    pub fn open_with_dirs_perf(runtime_dir: &Path, bundle_dir: &Path, ids: &[&str], cfg: &AceConfig, assets: &assets::AceAssets, perf: PerfHint) -> Result<Self, TtsError> {
        cfg.verify_against_assets(assets)?;
        if cfg.backend_id != "qnn" {
            return Err(invalid(format!(
                "Flash::open_with_dirs_perf only supports backend_id=\"qnn\", got {:?}",
                cfg.backend_id
            )));
        }
        let exp = ExpectedRecurrent { capacity: cfg.capacity, hidden: config::LM_WIDTH, ctrl_w: cfg.ctrl_width()?, prefill: cfg.prefill };
        let fallback = bundle_fallback_specs(cfg)?;
        let init_perf = bundle_init_perf_overrides(cfg);
        Ok(Self::open_inner_with_specs(runtime_dir, bundle_dir, ids, cfg.target_arch()?, perf, Some(exp), cfg.flat_layout, cfg.model_fp, Some((assets.model_fp(), assets.dims_tuple())), Some(&fallback))?
            .with_subgraph_init_perf(init_perf))
    }
    /// Attach per-subgraph initial `PerfHint` overrides consumed during `activate_npu()`.
    pub(crate) fn with_subgraph_init_perf(mut self, overrides: BTreeMap<String, PerfHint>) -> Self {
        self.subgraph_init_perf = overrides;
        self
    }
    pub(crate) fn with_npu(mut self, npu: Option<voice_hal::NpuCapability>) -> Self {
        self.npu = npu;
        self
    }
    pub fn instance_id(&self) -> u64 { self.instance_id }
    pub fn has_subgraph(&self, id: &str) -> bool { self.catalog.contains_key(id) }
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
    fn open_inner_with_specs(runtime_dir: &Path, bundle_dir: &Path, ids: &[&str], arch: u16, perf: PerfHint, expected_recurrent: Option<ExpectedRecurrent>, flat_layout: bool, cfg_model_fp: Option<[u8; 16]>, bound: Option<AssetBinding>, fallback_specs: Option<&BTreeMap<String, FallbackSpec>>) -> Result<Self, TtsError> {
        let npu = voice_hal::DeviceProfile::probe().npu;
        check_bundle_manifest_requirements(bundle_dir, &npu)?;
        let expected_tag = format!("qnn:v{arch}");
        npu.auth_policy
            .authorize_backend("qnn", npu.fast_rpc_accessible, Some(&expected_tag))
            .map_err(|reason| invalid(format!("backend \"qnn\" denied by HAL policy: {reason}")))?;
        let library = AccelPluginLibrary::load_qnn_for_arch(runtime_dir, arch).map_err(TtsError::Internal)?;
        let target = AccelTarget::from_tag(&expected_tag).ok_or_else(|| invalid(format!("invalid target arch v{arch}")))?;
        let backend = PluginAccelBackend::new(Arc::new(library), runtime_dir.to_owned(), target, Arc::new(AccelBackendHealth::new()));
        Ok(Self::from_backend_with_specs(Arc::new(backend), bundle_dir, ids, perf, expected_recurrent, flat_layout, cfg_model_fp, bound, fallback_specs)?.with_npu(Some(npu)))
    }
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_backend(backend: Arc<dyn AccelBackend>, bundle_dir: &Path, ids: &[&str], perf: PerfHint, expected_recurrent: Option<ExpectedRecurrent>, flat_layout: bool, cfg_model_fp: Option<[u8; 16]>, bound: Option<AssetBinding>) -> Result<Self, TtsError> {
        Self::from_backend_with_specs(backend, bundle_dir, ids, perf, expected_recurrent, flat_layout, cfg_model_fp, bound, None)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_backend_with_specs(backend: Arc<dyn AccelBackend>, bundle_dir: &Path, ids: &[&str], perf: PerfHint, expected_recurrent: Option<ExpectedRecurrent>, flat_layout: bool, cfg_model_fp: Option<[u8; 16]>, bound: Option<AssetBinding>, fallback_specs: Option<&BTreeMap<String, FallbackSpec>>) -> Result<Self, TtsError> {
        let mut catalog = BTreeMap::new();
        for &id in ids {
            validate_subgraph_id(id)?;
            let audit_path = if flat_layout { bundle_dir.join(format!("{id}.audit.json")) } else { bundle_dir.join(id).join("audit.json") };
            let bytes = std::fs::read(&audit_path).map_err(|e| invalid(format!("read audit for subgraph {id}: {e}")))?;
            let spec = match fallback_specs.and_then(|m| m.get(id)) {
                Some(FallbackSpec::Strict(fb)) => {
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
                }
                Some(FallbackSpec::MetadataOnly(fb)) => {
                    let val: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| invalid(format!("parse audit for subgraph {id}: {e}")))?;
                    if !val.is_object() {
                        return Err(invalid(format!("audit for subgraph {id} must be a JSON object")));
                    }
                    if IO_SPEC_KEYS.iter().any(|k| val.get(*k).is_some()) {
                        serde_json::from_slice(&bytes).map_err(|e| invalid(format!("parse audit for subgraph {id}: {e}")))?
                    } else {
                        if !(flat_layout || cfg_model_fp.is_some()) {
                            return Err(invalid(format!("metadata-only audit for subgraph {id} requires flat_layout or bound model_fp")));
                        }
                        if let Some(raw_sub) = val.get("subgraph") {
                            if raw_sub.as_str() != Some(id) {
                                return Err(invalid(format!("audit subgraph mismatch for {id}: {raw_sub}")));
                            }
                        }
                        let mut resolved = fb.clone();
                        if let Some(raw_sha) = val.get("source_sha256") {
                            resolved.source_sha256 = raw_sha
                                .as_str()
                                .ok_or_else(|| invalid(format!("invalid source_sha256 for subgraph {id}")))?
                                .to_string();
                        }
                        resolved
                    }
                }
                None => {
                    serde_json::from_slice(&bytes).map_err(|e| invalid(format!("parse audit for subgraph {id}: {e}")))?
                }
            };
            catalog.insert(id.to_string(), spec);
        }
        Ok(Self { instance_id: alloc_flash_instance_id(), backend, bundle_dir: bundle_dir.to_owned(), flat_layout, cfg_model_fp, bound_fp: bound.map(|b| b.0), bound_dims: bound.map(|b| b.1), catalog, expected_recurrent, perf: AtomicU8::new(perf_to_u8(perf)), npu: None, subgraph_init_perf: BTreeMap::new(), graphs: Mutex::new(GraphsState { active: None, epoch: 0 }) })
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

    /// Return the optional `align_attn` prefix capacity declared by an active recurrent shard.
    pub fn recurrent_align_attn_cap(&self, id: &str) -> Result<Option<usize>, TtsError> {
        let graphs = self.active_graphs()?;
        let spec = graphs.as_ref().and_then(|m| m.get(id)).and_then(|g| g.recurrent.as_ref())
            .ok_or_else(|| invalid(format!("recurrent graph not active: {id}")))?;
        Ok(spec.align_attn_cap)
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

    /// Execute a multi-input stateless graph into a caller-owned pre-sized output slice.
    /// Returns the number of floats written (`go.len`).
    pub fn run_multi_into(
        &self,
        id: &str,
        inputs: &[(&str, &[f32])],
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<usize, TtsError> {
        let graphs = self.active_graphs()?.ok_or_else(|| invalid("graph not active"))?;
        let g = graphs.get(id).ok_or_else(|| invalid("graph not active"))?;
        if g.recurrent.is_some() {
            return Err(invalid("recurrent graph requires run_recurrent_slot"));
        }
        let go = g.output.as_ref().ok_or_else(|| invalid("missing output shape"))?;
        if out.len() < go.len {
            return Err(invalid(format!(
                "{id} output buffer len {} < expected {}",
                out.len(),
                go.len
            )));
        }
        let ins = build_multi_tensor_ins(&g.inputs, inputs)?;
        g.handle.run_guarded(
            id,
            &ins,
            &mut [TensorOut::new(&go.name, &mut out[..go.len], go.rank, go.dims)],
            &AccelRunParams::new(1, self.perf_hint().to_abi()),
            cancel,
        )?;
        Ok(go.len)
    }

    /// Execute a multi-input stateless graph (e.g. masked varlen `dit0/1/2` and `tail`).
    pub fn run_multi(&self, id: &str, inputs: &[(&str, &[f32])], cancel: &CancelToken) -> Result<Vec<f32>, TtsError> {
        let graphs = self.active_graphs()?.ok_or_else(|| invalid("graph not active"))?;
        let g = graphs.get(id).ok_or_else(|| invalid("graph not active"))?;
        let go = g.output.as_ref().ok_or_else(|| invalid("missing output shape"))?;
        let mut out = vec![0.0f32; go.len];
        self.run_multi_into(id, inputs, &mut out, cancel)?;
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
        let mut outs = Vec::with_capacity(5);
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
        if let Some(align) = ext.align_attn_out {
            let cap = spec.align_attn_cap.ok_or_else(|| invalid(format!("{id}: align_attn unavailable")))?;
            if align.len() != n.checked_mul(cap).ok_or_else(|| invalid("align_attn overflow"))? {
                return Err(invalid(format!("{id}: align_attn shape mismatch for n={n}, cap={cap}")));
            }
            outs.push(TensorOut::new(c"align_attn", align, 2, [n_u, cap as u32, 0, 0]));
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

    /// Return the maximum batch append sequence length supported by an active `KvPairStateful`
    /// subgraph (`Some(1)` for `ace-v5`, `Some(16)` for `ace-v6`, `None` if append unavailable).
    pub fn kv_pair_max_append_seq(&self, id: &str) -> Result<Option<usize>, TtsError> {
        let graphs = self.active_graphs()?.ok_or_else(|| invalid("graph not active"))?;
        let g = graphs.get(id).ok_or_else(|| invalid("graph not active"))?;
        let spec = g.kv_pair.as_ref().ok_or_else(|| invalid("graph is not kv_pair stateful"))?;
        Ok(spec.append.as_ref().map(|a| a.max_seq_len))
    }

    /// Execute the append sibling of a `KvPairStateful` subgraph (sends empty output slice `&mut []`).
    /// Fails fast before calling FFI when append siblings are missing, shadowed by `.v8`, or shape-mismatched.
    #[allow(clippy::too_many_arguments)]
    pub fn run_kv_pair_append(
        &self, id: &str, taps_in: &[f32], rope_in: &[f32], n: usize,
        slot: u8, pos: usize, cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let graphs = self.active_graphs()?.ok_or_else(|| invalid("graph not active"))?;
        let g = graphs.get(id).ok_or_else(|| invalid("graph not active"))?;
        let spec = g.kv_pair.as_ref().ok_or_else(|| invalid("graph is not kv_pair stateful"))?;
        let a = spec.append.as_ref().ok_or_else(|| invalid(format!("{id}: append sibling unavailable or shadowed")))?;
        if n == 0 || n > a.max_seq_len || pos.checked_add(n).is_none_or(|e| e > spec.max_seq)
            || taps_in.len() != n.checked_mul(a.taps_dim).ok_or_else(|| invalid("taps overflow"))?
            || rope_in.len() != n.checked_mul(a.head_dim).ok_or_else(|| invalid("rope overflow"))?
        {
            return Err(invalid(format!("{id}: kv_pair append mismatch (n={n}, max={}, pos={pos})", a.max_seq_len)));
        }
        let mut params = AccelRunParams::new(1, self.perf_hint().to_abi());
        params.seq_pos = config::pack_recurrent_seq_pos(slot, pos)?;
        g.handle.run_guarded(
            id,
            &[TensorIn::new(c"taps_in", taps_in, 2, [n as u32, a.taps_dim as u32, 0, 0]), TensorIn::new(c"rope_in", rope_in, 2, [n as u32, a.head_dim as u32, 0, 0])],
            &mut [], &params, cancel,
        )
    }

    /// Commit `m` tap rows to a `KvPairStateful` slot using `dspark_append_rope`.
    /// When batch append siblings are loaded (`max_seq_len > 1`), chunks `m` by `max_seq_len`;
    /// otherwise preserves exact `step = append_seq` divisibility (`ace-v5`).
    pub fn append_kv_pair_rows(
        &self, id: &str, slot: u8, pos: usize, taps: &[f32], m: usize, cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let graphs = self.active_graphs()?.ok_or_else(|| invalid("graph not active"))?;
        let g = graphs.get(id).ok_or_else(|| invalid("graph not active"))?;
        let spec = g.kv_pair.as_ref().ok_or_else(|| invalid("graph is not kv_pair stateful"))?;
        let a = spec.append.as_ref().ok_or_else(|| invalid(format!("{id}: append sibling unavailable or shadowed")))?;
        let max_step = a.max_seq_len;
        if m == 0
            || (max_step == 1 && !m.is_multiple_of(a.seq_len))
            || pos.checked_add(m).is_none_or(|e| e > spec.max_seq)
            || taps.len() != m.checked_mul(a.taps_dim).ok_or_else(|| invalid("taps overflow"))?
        {
            return Err(invalid(format!(
                "{id}: invalid append_kv_pair_rows m={m} append_seq={} max_seq_len={max_step} pos={pos}",
                a.seq_len
            )));
        }
        let mut params = AccelRunParams::new(1, self.perf_hint().to_abi());
        let mut off = 0usize;
        while off < m {
            if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
            let chunk = if max_step > 1 {
                (m - off).min(max_step)
            } else {
                a.seq_len
            };
            let rope = dspark::dspark_append_rope(pos + off, chunk)?;
            let row = &taps[off * a.taps_dim..(off + chunk) * a.taps_dim];
            params.seq_pos = config::pack_recurrent_seq_pos(slot, pos + off)?;
            g.handle.run_guarded(
                id,
                &[TensorIn::new(c"taps_in", row, 2, [chunk as u32, a.taps_dim as u32, 0, 0]), TensorIn::new(c"rope_in", &rope, 2, [chunk as u32, a.head_dim as u32, 0, 0])],
                &mut [], &params, cancel,
            )?;
            off += chunk;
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
        let backend_id = self.backend.backend_id();
        let actual_target = self.backend.target();
        let npu = self.npu.unwrap_or_else(|| voice_hal::DeviceProfile::probe().npu);
        check_bundle_manifest_requirements(&self.bundle_dir, &npu)?;
        npu.auth_policy
            .authorize_backend(backend_id, npu.fast_rpc_accessible, Some(actual_target.as_str()))
            .map_err(|reason| {
                invalid(format!("backend {backend_id:?} denied by HAL policy: {reason}"))
            })?;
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
            if !self.flat_layout {
                check_bundle_manifest_requirements(&dir, &npu)?;
            }
            let (has_pf16, has_v8, has_append, max_append_seq) =
                match self.backend.probe_subgraph_variants(name, &dir) {
                    Some(v) => (v.has_prefill, v.has_verify8, v.has_append, v.max_append_seq.max(1)),
                    None => resolve_declarative_subgraph_variants(name, s)?,
                };
            let cfg_pf = self.expected_recurrent.map_or(1, |e| e.prefill);
            let is_rec = ["gdn_in", "k_in", "v_in"].iter().all(|k| s.inputs.contains_key(*k));
            let is_kv_pair = !is_rec && s.inputs.contains_key("k_in") && s.inputs.contains_key("v_in");
            let (inputs, output, pfs, recurrent, kv_pair, effective_prefill) = if is_rec {
                let eff_pf = resolve_prefill_chunk(has_pf16, pf_seq_len(s.pf_inputs.as_ref(), Some("hidden_in")), cfg_pf);
                let exp = self.expected_recurrent.ok_or_else(|| invalid("recurrent graph requires AceConfig"))?;
                (Vec::new(), None, Vec::new(), Some(validate_recurrent_spec(s, exp.capacity, exp.hidden, exp.ctrl_w, eff_pf, has_v8)?), None, eff_pf)
            } else if is_kv_pair {
                let exp_cap = self.expected_recurrent.map(|e| e.capacity);
                (Vec::new(), None, Vec::new(), None, Some(parse_kv_pair_spec(s, exp_cap, has_append, max_append_seq)?), 1)
            } else {
                let eff_pf = resolve_prefill_chunk(has_pf16, pf_seq_len(s.pf_inputs.as_ref(), None), cfg_pf);
                let parsed_in = Shape::parse_all(&s.inputs)?;
                let parsed_out = Shape::parse(&s.outputs)?;
                let pfs = if parsed_in.len() == 1 { parse_stateless_pfs(s, has_pf16, has_v8)? } else { Vec::new() };
                (parsed_in, Some(parsed_out), pfs, None, None, eff_pf)
            };
            let init_perf = self.subgraph_init_perf.get(name).copied().unwrap_or_else(|| self.perf_hint());
            let handle = self.backend.open_subgraph(name, &dir, fp, init_perf)?;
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
#[path = "tests.rs"]
mod tests;
