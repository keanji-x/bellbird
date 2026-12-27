//! Zero-copy `cpu_stages.qtts` container wrapper, fail-fast schema validator, and multi-dtype
//! `CpuLinear` dispatch (`F32`, `F16`, `Q8_0G32`, `Q4_0G32`).
//!
//! Safety & memory guarantees:
//! - 100% safe Rust: aligned `F32`/`F16` weights are borrowed zero-copy via
//!   `voice_nn::tensor::bytes_as_slice`; quantized `Q8_0G32` views borrow directly from `mmap`.
//! - **Schema-driven Q4 repacking**: never scans arbitrary undeclared container tensors for Q4
//!   repack; enforces `K <= MAX_Q4_K` and strict total packed-byte budgets BEFORE allocating
//!   any `RepackedQ4Matrix` or `StaticArena`.
//! - **Zero resident text-tower heap**: `CpuStagesStore` retains repacked Q4 caches ONLY for
//!   the 4 small helper graphs (`write`, `front_cond`, `front_step`, `tail`). Text tower shards
//!   repack their own Q4 tensors ephemerally on open and free all heap on `Drop` alongside
//!   `advise_dontneed_tensor`.
//! - **Pre-HAL activation guard**: validates every LHS row before calling `matmul_q4_g32`
//!   so NaN/Inf, extreme ranges (`abs > MAX_SAFE_ACT_ABS`), and subnormal ranges that overflow
//!   `1.0 / scale` return explicit `Err(...)` instead of panicking inside `voice-hal`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use voice_ace::config::{DIT_HIDDEN_DIM, LATENT_DIM, LM_WIDTH, MUSIC_EMB_DIM};
use voice_contract::{ModelSource, TtsError};
use voice_hal::arena::StaticArena;
use voice_hal::kleidiai::{query_q4_layout, KleidiCpuBackend, RepackedQ4Matrix};
use voice_hal::ops::{matmul_q8_g32_view, sgemm_nt_f32_f16, sgemm_nt_f32_f32};
use voice_hal::quant::{bf16_to_f32, f16_to_f32, CanonicalQ4G32, QuantDType};
use voice_hal::thread_pool::{ClusterRole, ClusterThreadPool};
use voice_hal::topology::{DeviceProfile, IsaTier};
use voice_nn::tensor::bytes_as_slice;
use voice_runtime::package::QttsContainer;
use voice_runtime::{AccelBackendHealth, CompiledSubgraph};

use crate::cpu_stages::helpers::{FrontCondSubgraph, FrontStepSubgraph, TailSubgraph, WriteSubgraph};
use crate::cpu_stages::text_tower::{TextTowerDims, TextTowerSubgraph};

/// Optional sidecar filename inside a CoreML ACE bundle directory enabling the 16-slot layout.
pub const CPU_STAGES_FILENAME: &str = "cpu_stages.qtts";

/// Exact list of logical ACE subgraphs served by pure Rust CPU when `cpu_stages.qtts` is present.
pub const CPU_HOSTED_SUBGRAPHS: &[&str] = &[
    "write",
    "front_cond",
    "front_step",
    "tail",
    "prompt0",
    "prompt1",
    "lyrics0",
    "lyrics1",
];

pub const FRONT_AUDIO_IN_DIM: usize = DIT_HIDDEN_DIM * 4; // 8192
pub const FRONT_TIME_DIM: usize = LATENT_DIM * 2; // 256

/// Maximum permitted input dimension `K` for any `Q4_0G32` tensor in `cpu_stages.qtts`.
pub const MAX_Q4_K: usize = 8192;

/// Total repacked Q4 byte cap for the 4 resident small helper graphs.
pub const MAX_RESIDENT_Q4_REPACK_BYTES: usize = 64 * 1024 * 1024;

/// Total repacked Q4 byte cap for one ephemeral 12-layer text tower shard.
pub const MAX_EPHEMERAL_Q4_REPACK_BYTES: usize = 512 * 1024 * 1024;

/// Safe activation magnitude ceiling checked before entering `voice-hal` Q4 LHS packing.
pub const MAX_SAFE_ACT_ABS: f32 = 1e18;

/// Minimum strictly positive row range keeping `scale = range / 255.0` normal and `1.0 / scale` finite.
pub const MIN_SAFE_ACT_RANGE: f32 = f32::MIN_POSITIVE * 255.0 * 16.0;

const Q4_ROW_CHUNK: usize = 64;

/// Declarative linear tensor contract `(prefix, out_dim, in_dim, allow_bias)`.
#[derive(Debug, Clone)]
pub(crate) struct LinearSpec {
    pub prefix: String,
    pub out_dim: usize,
    pub in_dim: usize,
    pub allow_bias: bool,
}

impl LinearSpec {
    fn new(prefix: impl Into<String>, out_dim: usize, in_dim: usize, allow_bias: bool) -> Self {
        Self {
            prefix: prefix.into(),
            out_dim,
            in_dim,
            allow_bias,
        }
    }
}

/// Owned repacked `Q4_0G32` matrices plus their bounded row-chunked scratch arena.
pub(crate) struct Q4Cache {
    repacked: HashMap<String, RepackedQ4Matrix>,
    arena: Option<Mutex<StaticArena>>,
    packed_bytes: usize,
}

impl Q4Cache {
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn tensor_count(&self) -> usize {
        self.repacked.len()
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn packed_bytes(&self) -> usize {
        self.packed_bytes
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn contains(&self, weight_name: &str) -> bool {
        self.repacked.contains_key(weight_name)
    }
}

#[inline]
pub fn is_cpu_hosted_subgraph(subgraph_id: &str) -> bool {
    CPU_HOSTED_SUBGRAPHS.contains(&subgraph_id)
}

/// Check whether `path` exists as a regular, non-empty, non-symlink file.
///
/// Returns `Ok(false)` only on `ErrorKind::NotFound`. Symlinks, directories, special files,
/// and zero-byte files fail closed with `Err(TtsError::InvalidModel(_))`.
pub fn is_regular_cpu_stages_file(path: &Path) -> Result<bool, TtsError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(invalid(format!(
                    "{CPU_STAGES_FILENAME} must be a regular non-symlink file: {}",
                    path.display()
                )));
            }
            if meta.len() == 0 {
                return Err(invalid(format!(
                    "{CPU_STAGES_FILENAME} must be non-empty: {}",
                    path.display()
                )));
            }
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(invalid(format!("stat {}: {e}", path.display()))),
    }
}

pub(crate) fn invalid(msg: impl Into<String>) -> TtsError {
    TtsError::InvalidModel(msg.into())
}

pub(crate) fn check_all_finite(label: &str, data: &[f32]) -> Result<(), String> {
    if !voice_hal::all_f32_finite(data) {
        return Err(format!("{label}: non-finite input value detected"));
    }
    Ok(())
}

/// Strictly validate every row of `lhs [m, k]` before entering `voice-hal` Q4 dynamic packing
/// so extreme, non-finite, or subnormal ranges return `Err(...)` instead of panicking in C/Rust.
pub(crate) fn validate_q4_lhs_rows(
    label: &str,
    m: usize,
    k: usize,
    lhs: &[f32],
) -> Result<(), String> {
    for r in 0..m {
        let row = &lhs[r * k..(r + 1) * k];
        let mut min_v = 0.0f32;
        let mut max_v = 0.0f32;
        for &v in row {
            if !v.is_finite() {
                return Err(format!("{label}: row {r} contains non-finite activation"));
            }
            if v.abs() > MAX_SAFE_ACT_ABS {
                return Err(format!(
                    "{label}: row {r} activation magnitude {} exceeds safe bound {MAX_SAFE_ACT_ABS:e}",
                    v.abs()
                ));
            }
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let range = max_v - min_v;
        if !range.is_finite() {
            return Err(format!("{label}: row {r} range overflow"));
        }
        if range > 0.0 {
            if range < MIN_SAFE_ACT_RANGE {
                return Err(format!(
                    "{label}: row {r} subnormal/underflow range {range:e} < {MIN_SAFE_ACT_RANGE:e}"
                ));
            }
            let scale = range / 255.0;
            let inv_scale = 1.0 / scale;
            if scale == 0.0 || !scale.is_finite() || !inv_scale.is_finite() {
                return Err(format!("{label}: row {r} invalid Q4 pack scale"));
            }
        }
    }
    Ok(())
}

/// Borrow an aligned `F32` tensor zero-copy or decode bytes safely if unaligned.
pub(crate) fn load_f32_cow<'a>(
    container: &'a QttsContainer,
    name: &str,
    expected_elems: usize,
) -> Result<Cow<'a, [f32]>, TtsError> {
    let (entry, bytes) = container
        .tensor_bytes(name)
        .ok_or_else(|| invalid(format!("missing tensor `{name}` in {CPU_STAGES_FILENAME}")))?;
    match entry.dtype {
        QuantDType::F32 => {
            let expected_bytes = expected_elems
                .checked_mul(4)
                .ok_or_else(|| invalid(format!("tensor `{name}` byte length overflow")))?;
            if bytes.len() != expected_bytes {
                return Err(invalid(format!(
                    "tensor `{name}` len mismatch: got {} bytes, expected {expected_bytes}",
                    bytes.len()
                )));
            }
            if let Some(slice) = bytes_as_slice::<f32>(bytes) {
                Ok(Cow::Borrowed(slice))
            } else {
                let mut out = Vec::with_capacity(expected_elems);
                for &chunk in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
                Ok(Cow::Owned(out))
            }
        }
        QuantDType::F16 | QuantDType::Bf16 => Ok(Cow::Owned(
            container.tensor_f32_vec_checked(name, expected_elems)?,
        )),
        other => Err(invalid(format!(
            "tensor `{name}` expected float dtype (F32/F16/BF16), got {other:?}"
        ))),
    }
}

/// Borrow an aligned `F16` tensor zero-copy or decode little-endian `u16` safely if unaligned.
pub(crate) fn load_f16_cow<'a>(
    container: &'a QttsContainer,
    name: &str,
    expected_elems: usize,
) -> Result<Cow<'a, [u16]>, TtsError> {
    let (entry, bytes) = container
        .tensor_bytes(name)
        .ok_or_else(|| invalid(format!("missing tensor `{name}` in {CPU_STAGES_FILENAME}")))?;
    if entry.dtype != QuantDType::F16 {
        return Err(invalid(format!(
            "tensor `{name}` expected F16, got {:?}",
            entry.dtype
        )));
    }
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| invalid(format!("tensor `{name}` byte length overflow")))?;
    if bytes.len() != expected_bytes {
        return Err(invalid(format!(
            "tensor `{name}` len mismatch: got {} bytes, expected {expected_bytes}",
            bytes.len()
        )));
    }
    if let Some(slice) = bytes_as_slice::<u16>(bytes) {
        Ok(Cow::Borrowed(slice))
    } else {
        let mut out = Vec::with_capacity(expected_elems);
        for &chunk in bytes.as_chunks::<2>().0 {
            out.push(u16::from_le_bytes(chunk));
        }
        Ok(Cow::Owned(out))
    }
}

/// Advise the kernel to reclaim clean file-backed `mmap` pages for all tensors matching `prefix`.
pub fn advise_dontneed_prefix(container: &QttsContainer, prefix: &str) -> usize {
    let mut total = 0usize;
    for entry in container.tensors() {
        if entry.name.starts_with(prefix) {
            total = total.saturating_add(container.advise_dontneed_tensor(&entry.name));
        }
    }
    total
}

fn parse_hex_fp16(hex: &str) -> Option<[u8; 16]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for i in 0..16 {
        let hi = (bytes[i * 2] as char).to_digit(16)? as u8;
        let lo = (bytes[i * 2 + 1] as char).to_digit(16)? as u8;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

/// Verify that `cpu_stages.qtts` matches the parent bundle manifest's `model_fp` (fail-closed).
///
/// Checks both the container header `model_fingerprint` and, if present,
/// `metadata.model_config["model_fp"]`.
pub fn validate_cpu_stages_fingerprint(
    container: &QttsContainer,
    expected_fp: Option<[u8; 16]>,
) -> Result<(), TtsError> {
    let Some(expected) = expected_fp else {
        return Ok(());
    };
    if container.model_fingerprint != expected {
        return Err(invalid(format!(
            "{CPU_STAGES_FILENAME} header model_fingerprint mismatch against bundle manifest"
        )));
    }
    if let Some(meta_fp_val) = container.metadata.model_config.get("model_fp") {
        let meta_hex = meta_fp_val.as_str().ok_or_else(|| {
            invalid(format!(
                "{CPU_STAGES_FILENAME} metadata.model_config.model_fp must be a 32-char hex string"
            ))
        })?;
        let parsed = parse_hex_fp16(meta_hex).ok_or_else(|| {
            invalid(format!(
                "{CPU_STAGES_FILENAME} metadata.model_config.model_fp is malformed"
            ))
        })?;
        if parsed != expected {
            return Err(invalid(format!(
                "{CPU_STAGES_FILENAME} metadata model_fp mismatch against bundle manifest"
            )));
        }
    }
    Ok(())
}

fn float_elem_bytes(dtype: QuantDType) -> Option<usize> {
    match dtype {
        QuantDType::F32 => Some(4),
        QuantDType::F16 | QuantDType::Bf16 => Some(2),
        _ => None,
    }
}

fn validate_float_tensor_1d(
    container: &QttsContainer,
    name: &str,
    expected_len: usize,
) -> Result<(), TtsError> {
    let (entry, bytes) = container
        .tensor_bytes(name)
        .ok_or_else(|| invalid(format!("missing tensor `{name}` in {CPU_STAGES_FILENAME}")))?;
    let elem_bytes = float_elem_bytes(entry.dtype).ok_or_else(|| {
        invalid(format!(
            "tensor `{name}` expected F32/F16/BF16, got {:?}",
            entry.dtype
        ))
    })?;
    if entry.ndim != 1 || entry.shape[0] != expected_len as u64 {
        return Err(invalid(format!(
            "tensor `{name}` expected 1D [{expected_len}], got ndim={} shape={:?}",
            entry.ndim,
            &entry.shape[..usize::from(entry.ndim).min(4)]
        )));
    }
    let expected_bytes = expected_len
        .checked_mul(elem_bytes)
        .ok_or_else(|| invalid("tensor byte overflow"))?;
    if bytes.len() != expected_bytes {
        return Err(invalid(format!("tensor `{name}` byte length mismatch")));
    }
    Ok(())
}

fn validate_float_tensor_2d(
    container: &QttsContainer,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<(), TtsError> {
    let (entry, bytes) = container
        .tensor_bytes(name)
        .ok_or_else(|| invalid(format!("missing tensor `{name}` in {CPU_STAGES_FILENAME}")))?;
    let elem_bytes = float_elem_bytes(entry.dtype).ok_or_else(|| {
        invalid(format!(
            "tensor `{name}` expected F32/F16/BF16, got {:?}",
            entry.dtype
        ))
    })?;
    if entry.ndim != 2 || entry.shape[0] != rows as u64 || entry.shape[1] != cols as u64 {
        return Err(invalid(format!(
            "tensor `{name}` expected 2D [{rows}, {cols}], got ndim={} shape={:?}",
            entry.ndim,
            &entry.shape[..usize::from(entry.ndim).min(4)]
        )));
    }
    let expected_bytes = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(elem_bytes))
        .ok_or_else(|| invalid("tensor byte overflow"))?;
    if bytes.len() != expected_bytes {
        return Err(invalid(format!("tensor `{name}` byte length mismatch")));
    }
    Ok(())
}

fn validate_optional_bias(
    container: &QttsContainer,
    prefix: &str,
    out_dim: usize,
) -> Result<(), TtsError> {
    let name = format!("{prefix}.bias");
    if container.tensor_bytes(&name).is_some() {
        validate_float_tensor_1d(container, &name, out_dim)?;
    }
    Ok(())
}

fn validate_linear_spec(container: &QttsContainer, spec: &LinearSpec) -> Result<(), TtsError> {
    let w_name = format!("{}.weight", spec.prefix);
    let (entry, bytes) = container
        .tensor_bytes(&w_name)
        .ok_or_else(|| invalid(format!("missing linear weight `{w_name}` in {CPU_STAGES_FILENAME}")))?;
    if entry.ndim != 2
        || entry.shape[0] != spec.out_dim as u64
        || entry.shape[1] != spec.in_dim as u64
    {
        return Err(invalid(format!(
            "linear weight `{w_name}` expected [{}, {}], got ndim={} shape={:?}",
            spec.out_dim,
            spec.in_dim,
            entry.ndim,
            &entry.shape[..usize::from(entry.ndim).min(4)]
        )));
    }
    match entry.dtype {
        QuantDType::F32 | QuantDType::F16 => {}
        QuantDType::Q8_0G32 => {
            let _ = container.tensor_q8_view(&w_name)?;
        }
        QuantDType::Q4_0G32 => {
            let gs = usize::from(entry.group_size);
            if spec.in_dim > MAX_Q4_K {
                return Err(invalid(format!(
                    "Q4_0G32 weight `{w_name}` exceeds MAX_Q4_K={MAX_Q4_K} (got k={})",
                    spec.in_dim
                )));
            }
            if gs != 32 || !spec.in_dim.is_multiple_of(gs) {
                return Err(invalid(format!(
                    "Q4_0G32 weight `{w_name}` requires group_size=32 dividing k={}, got gs={gs}",
                    spec.in_dim
                )));
            }
            if CanonicalQ4G32::split_payload(bytes, spec.out_dim, spec.in_dim, gs).is_none() {
                return Err(invalid(format!("invalid Q4_0G32 payload for `{w_name}`")));
            }
        }
        other => {
            return Err(invalid(format!(
                "unsupported linear weight dtype {other:?} for `{w_name}`"
            )));
        }
    }
    let bias_name = format!("{}.bias", spec.prefix);
    if spec.allow_bias {
        validate_optional_bias(container, &spec.prefix, spec.out_dim)?;
    } else if container.tensor_bytes(&bias_name).is_some() {
        return Err(invalid(format!(
            "unexpected bias tensor `{bias_name}`: projection must be strictly linear"
        )));
    }
    Ok(())
}

/// Exact linear schema for the 4 resident small helper subgraphs.
pub(crate) fn helper_linear_specs() -> Vec<LinearSpec> {
    vec![
        LinearSpec::new("cpu.write.projection", LM_WIDTH, LM_WIDTH, true),
        // front_cond
        LinearSpec::new("cpu.front.src_proj", DIT_HIDDEN_DIM, LATENT_DIM, true),
        LinearSpec::new("cpu.front.proj_in", DIT_HIDDEN_DIM, FRONT_AUDIO_IN_DIM, true),
        LinearSpec::new("cpu.front.music_proj", DIT_HIDDEN_DIM, MUSIC_EMB_DIM, true),
        // front_step: `step_target_proj` MUST be strictly linear without bias (condition.py:41-43).
        LinearSpec::new(
            "cpu.front.step_target_proj",
            DIT_HIDDEN_DIM,
            LATENT_DIM,
            false,
        ),
        LinearSpec::new("cpu.front.t_embed.mlp.0", DIT_HIDDEN_DIM, FRONT_TIME_DIM, true),
        LinearSpec::new("cpu.front.t_embed.mlp.2", DIT_HIDDEN_DIM, DIT_HIDDEN_DIM, true),
        // tail
        LinearSpec::new("cpu.tail.proj_out", DIT_HIDDEN_DIM, DIT_HIDDEN_DIM, true),
        LinearSpec::new("cpu.tail.flow_head", LATENT_DIM, DIT_HIDDEN_DIM, true),
    ]
}

/// Exact linear schema for a text tower shard (`prompt0/1`, `lyrics0/1`).
pub(crate) fn text_tower_linear_specs(
    tower: &str,
    layer_range: Range<usize>,
    with_final_proj: bool,
    dims: &TextTowerDims,
) -> Vec<LinearSpec> {
    let qkv_dim = dims.gdn_heads * dims.gdn_head_dim * 3;
    let gdn_inner = dims.gdn_heads * dims.gdn_head_dim;
    let attn_q_dim = dims.q_heads * dims.head_dim * 2;
    let attn_inner = dims.q_heads * dims.head_dim;
    let kv_dim = dims.kv_heads * dims.head_dim;

    let mut specs = Vec::with_capacity(layer_range.len() * 9 + usize::from(with_final_proj));
    for layer_idx in layer_range {
        let lp = format!("cpu.{tower}.layers.{layer_idx}");
        if layer_idx % 4 == 3 {
            specs.push(LinearSpec::new(
                format!("{lp}.self_attn.q_proj"),
                attn_q_dim,
                dims.hidden,
                true,
            ));
            specs.push(LinearSpec::new(
                format!("{lp}.self_attn.k_proj"),
                kv_dim,
                dims.hidden,
                true,
            ));
            specs.push(LinearSpec::new(
                format!("{lp}.self_attn.v_proj"),
                kv_dim,
                dims.hidden,
                true,
            ));
            specs.push(LinearSpec::new(
                format!("{lp}.self_attn.o_proj"),
                dims.hidden,
                attn_inner,
                true,
            ));
        } else {
            specs.push(LinearSpec::new(
                format!("{lp}.linear_attn.in_proj_qkv"),
                qkv_dim,
                dims.hidden,
                true,
            ));
            specs.push(LinearSpec::new(
                format!("{lp}.linear_attn.in_proj_b"),
                dims.gdn_heads,
                dims.hidden,
                true,
            ));
            specs.push(LinearSpec::new(
                format!("{lp}.linear_attn.in_proj_a"),
                dims.gdn_heads,
                dims.hidden,
                true,
            ));
            specs.push(LinearSpec::new(
                format!("{lp}.linear_attn.in_proj_z"),
                gdn_inner,
                dims.hidden,
                true,
            ));
            specs.push(LinearSpec::new(
                format!("{lp}.linear_attn.out_proj"),
                dims.hidden,
                gdn_inner,
                true,
            ));
        }
        specs.push(LinearSpec::new(
            format!("{lp}.mlp.gate_proj"),
            dims.ffn,
            dims.hidden,
            true,
        ));
        specs.push(LinearSpec::new(
            format!("{lp}.mlp.up_proj"),
            dims.ffn,
            dims.hidden,
            true,
        ));
        specs.push(LinearSpec::new(
            format!("{lp}.mlp.down_proj"),
            dims.hidden,
            dims.ffn,
            true,
        ));
    }
    if with_final_proj {
        specs.push(LinearSpec::new(
            format!("cpu.{tower}.dit_proj"),
            dims.out_dim,
            dims.hidden,
            true,
        ));
    }
    specs
}

fn validate_write_scale(container: &QttsContainer) -> Result<(), TtsError> {
    let (entry, bytes) = container
        .tensor_bytes("cpu.write.scale")
        .ok_or_else(|| invalid(format!("missing tensor `cpu.write.scale` in {CPU_STAGES_FILENAME}")))?;
    let elem_bytes = float_elem_bytes(entry.dtype).ok_or_else(|| {
        invalid(format!(
            "tensor `cpu.write.scale` expected float dtype, got {:?}",
            entry.dtype
        ))
    })?;
    let valid_shape =
        entry.ndim == 1 && (entry.shape[0] == LM_WIDTH as u64 || entry.shape[0] == 1);
    if !valid_shape {
        return Err(invalid(format!(
            "tensor `cpu.write.scale` expected [1] or [{LM_WIDTH}], got ndim={} shape={:?}",
            entry.ndim,
            &entry.shape[..usize::from(entry.ndim).min(4)]
        )));
    }
    if bytes.len() != (entry.shape[0] as usize) * elem_bytes {
        return Err(invalid("tensor `cpu.write.scale` byte length mismatch"));
    }
    Ok(())
}

fn validate_helper_tensors(container: &QttsContainer) -> Result<(), TtsError> {
    for spec in &helper_linear_specs() {
        validate_linear_spec(container, spec)?;
    }
    validate_write_scale(container)?;
    validate_optional_bias(container, "cpu.front.target_proj", DIT_HIDDEN_DIM)?;
    validate_float_tensor_1d(container, "cpu.tail.final_norm.weight", DIT_HIDDEN_DIM)?;
    Ok(())
}

pub(crate) fn validate_text_tower_tensors(
    container: &QttsContainer,
    tower: &str,
    dims: &TextTowerDims,
) -> Result<(), TtsError> {
    let qkv_dim = dims.gdn_heads * dims.gdn_head_dim * 3;
    for spec in &text_tower_linear_specs(tower, 0..dims.total_layers, true, dims) {
        validate_linear_spec(container, spec)?;
    }
    for layer_idx in 0..dims.total_layers {
        let lp = format!("cpu.{tower}.layers.{layer_idx}");
        validate_float_tensor_1d(container, &format!("{lp}.input_layernorm.weight"), dims.hidden)?;
        validate_float_tensor_1d(
            container,
            &format!("{lp}.post_attention_layernorm.weight"),
            dims.hidden,
        )?;
        if layer_idx % 4 == 3 {
            validate_float_tensor_1d(container, &format!("{lp}.self_attn.q_norm.weight"), dims.head_dim)?;
            validate_float_tensor_1d(container, &format!("{lp}.self_attn.k_norm.weight"), dims.head_dim)?;
        } else {
            validate_float_tensor_2d(container, &format!("{lp}.linear_attn.conv1d.weight"), qkv_dim, 4)?;
            validate_float_tensor_1d(container, &format!("{lp}.linear_attn.dt_bias"), dims.gdn_heads)?;
            validate_float_tensor_1d(container, &format!("{lp}.linear_attn.A_log"), dims.gdn_heads)?;
            validate_float_tensor_1d(container, &format!("{lp}.linear_attn.norm.weight"), dims.gdn_head_dim)?;
        }
    }
    validate_float_tensor_1d(container, &format!("cpu.{tower}.norm.weight"), dims.hidden)?;
    Ok(())
}

/// Fail-fast validation verifying all 8 CPU-hosted logical subgraphs' required tensors,
/// shapes, dtypes, `MAX_Q4_K` bounds, and strict bias contracts inside `container`.
pub fn validate_cpu_stages_container(container: &QttsContainer) -> Result<(), TtsError> {
    validate_helper_tensors(container)?;
    validate_text_tower_tensors(container, "prompt", &TextTowerDims::PROD)?;
    validate_text_tower_tensors(container, "lyrics", &TextTowerDims::PROD)?;
    Ok(())
}

/// Immutable, thread-safe weight store backed by a zero-copy `mmap`'d `cpu_stages.qtts`.
///
/// Only the 4 small helper graphs keep repacked Q4 matrices resident here; text tower shards
/// build ephemeral Q4 caches on open and release all heap on `Drop`.
pub struct CpuStagesStore {
    path: PathBuf,
    container: Arc<QttsContainer>,
    pool: ClusterThreadPool,
    isa_tier: IsaTier,
    kleidi: KleidiCpuBackend,
    helper_q4: Option<Q4Cache>,
    text_dims: TextTowerDims,
}

impl std::fmt::Debug for CpuStagesStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuStagesStore")
            .field("path", &self.path)
            .field("isa_tier", &self.isa_tier)
            .field(
                "resident_q4_bytes",
                &self.helper_q4.as_ref().map_or(0, Q4Cache::packed_bytes),
            )
            .finish()
    }
}

impl CpuStagesStore {
    /// Open and fail-fast validate a production `cpu_stages.qtts` file (optionally pinned to `expected_fp`).
    pub fn open(path: &Path) -> Result<Self, TtsError> {
        Self::open_with_fingerprint(path, None)
    }

    /// Open and validate a production `cpu_stages.qtts`, enforcing `expected_fp` when provided.
    pub fn open_with_fingerprint(
        path: &Path,
        expected_fp: Option<[u8; 16]>,
    ) -> Result<Self, TtsError> {
        if !is_regular_cpu_stages_file(path)? {
            return Err(invalid(format!(
                "missing {CPU_STAGES_FILENAME}: {}",
                path.display()
            )));
        }
        let path_str = path.to_str().ok_or_else(|| {
            invalid(format!(
                "non-UTF-8 {CPU_STAGES_FILENAME} path: {}",
                path.display()
            ))
        })?;
        let container =
            Arc::new(QttsContainer::open(&ModelSource::FilePath(path_str.to_string()))?);
        validate_cpu_stages_fingerprint(&container, expected_fp)?;
        validate_cpu_stages_container(&container)?;
        let helper_specs = helper_linear_specs();
        Self::from_validated_container(
            path.to_path_buf(),
            container,
            TextTowerDims::PROD,
            &helper_specs,
        )
    }

    /// Construct a store from an already validated `QttsContainer`, repacking Q4 ONLY for `resident_specs`.
    pub(crate) fn from_validated_container(
        path: PathBuf,
        container: Arc<QttsContainer>,
        text_dims: TextTowerDims,
        resident_specs: &[LinearSpec],
    ) -> Result<Self, TtsError> {
        Self::from_validated_container_with_threads(path, container, text_dims, resident_specs, None)
    }

    pub(crate) fn from_validated_container_with_threads(
        path: PathBuf,
        container: Arc<QttsContainer>,
        text_dims: TextTowerDims,
        resident_specs: &[LinearSpec],
        max_threads: Option<usize>,
    ) -> Result<Self, TtsError> {
        let profile = DeviceProfile::probe();
        let isa_tier = profile.isa_tier;
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::AllNonLittle, max_threads);
        let kleidi = KleidiCpuBackend::new(isa_tier);

        let helper_q4 = build_q4_cache_for_specs(
            &container,
            isa_tier,
            resident_specs,
            MAX_RESIDENT_Q4_REPACK_BYTES,
        )?;

        Ok(Self {
            path,
            container,
            pool,
            isa_tier,
            kleidi,
            helper_q4,
            text_dims,
        })
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn model_fp(&self) -> [u8; 16] {
        self.container.model_fingerprint
    }

    #[inline]
    pub fn container(&self) -> &QttsContainer {
        &self.container
    }

    #[inline]
    pub(crate) fn pool(&self) -> &ClusterThreadPool {
        &self.pool
    }

    #[inline]
    pub(crate) fn text_dims(&self) -> &TextTowerDims {
        &self.text_dims
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn resident_q4_cache(&self) -> Option<&Q4Cache> {
        self.helper_q4.as_ref()
    }

    pub(crate) fn build_ephemeral_q4_cache(
        &self,
        specs: &[LinearSpec],
    ) -> Result<Option<Q4Cache>, TtsError> {
        build_q4_cache_for_specs(
            &self.container,
            self.isa_tier,
            specs,
            MAX_EPHEMERAL_Q4_REPACK_BYTES,
        )
    }

    /// Instantiate a pure-Rust CPU [`CompiledSubgraph`] for one of [`CPU_HOSTED_SUBGRAPHS`].
    pub fn open_subgraph(
        self: &Arc<Self>,
        subgraph_id: &str,
        health: Arc<AccelBackendHealth>,
    ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
        match subgraph_id {
            "write" => Ok(Arc::new(WriteSubgraph::new(Arc::clone(self), health)?)),
            "front_cond" => Ok(Arc::new(FrontCondSubgraph::new(Arc::clone(self), health)?)),
            "front_step" => Ok(Arc::new(FrontStepSubgraph::new(Arc::clone(self), health)?)),
            "tail" => Ok(Arc::new(TailSubgraph::new(Arc::clone(self), health)?)),
            "prompt0" => Ok(Arc::new(TextTowerSubgraph::new(
                Arc::clone(self),
                health,
                "prompt0",
                "prompt",
                0..self.text_dims.split_layer,
                false,
            )?)),
            "prompt1" => Ok(Arc::new(TextTowerSubgraph::new(
                Arc::clone(self),
                health,
                "prompt1",
                "prompt",
                self.text_dims.split_layer..self.text_dims.total_layers,
                true,
            )?)),
            "lyrics0" => Ok(Arc::new(TextTowerSubgraph::new(
                Arc::clone(self),
                health,
                "lyrics0",
                "lyrics",
                0..self.text_dims.split_layer,
                false,
            )?)),
            "lyrics1" => Ok(Arc::new(TextTowerSubgraph::new(
                Arc::clone(self),
                health,
                "lyrics1",
                "lyrics",
                self.text_dims.split_layer..self.text_dims.total_layers,
                true,
            )?)),
            other => Err(invalid(format!(
                "subgraph `{other}` is not hosted on CPU in {CPU_STAGES_FILENAME}"
            ))),
        }
    }

    pub(crate) fn linear_forward(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        m: usize,
        lhs: &[f32],
        dst: &mut [f32],
    ) -> Result<(), String> {
        CpuLinear::forward_with_cache(
            self,
            self.helper_q4.as_ref(),
            prefix,
            out_dim,
            in_dim,
            m,
            lhs,
            dst,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_forward_with_cache(
        &self,
        q4_cache: Option<&Q4Cache>,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        m: usize,
        lhs: &[f32],
        dst: &mut [f32],
    ) -> Result<(), String> {
        CpuLinear::forward_with_cache(self, q4_cache, prefix, out_dim, in_dim, m, lhs, dst)
    }

    pub(crate) fn load_f32_vec(&self, name: &str, expected_len: usize) -> Result<Vec<f32>, TtsError> {
        self.container.tensor_f32_vec_checked(name, expected_len)
    }

    pub(crate) fn load_optional_f32_vec(
        &self,
        name: &str,
        expected_len: usize,
    ) -> Result<Option<Vec<f32>>, TtsError> {
        if self.container.tensor_bytes(name).is_some() {
            Ok(Some(self.container.tensor_f32_vec_checked(name, expected_len)?))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn advise_dontneed_prefix(&self, prefix: &str) -> usize {
        advise_dontneed_prefix(&self.container, prefix)
    }
}

/// Strictly schema-driven Q4 repacking: ONLY tensors listed in `specs` are inspected or repacked.
/// Undeclared tensors in the container are ignored completely.
pub(crate) fn build_q4_cache_for_specs(
    container: &QttsContainer,
    isa_tier: IsaTier,
    specs: &[LinearSpec],
    max_total_bytes: usize,
) -> Result<Option<Q4Cache>, TtsError> {
    let mut repacked = HashMap::new();
    let mut max_k = 0usize;
    let mut total_bytes = 0usize;

    // Pass 1: validate bounds & accumulate total packed size BEFORE allocating anything.
    let mut to_repack: Vec<(String, usize, usize, usize, &[u8])> = Vec::new();
    for spec in specs {
        let w_name = format!("{}.weight", spec.prefix);
        let Some((entry, bytes)) = container.tensor_bytes(&w_name) else {
            continue;
        };
        if entry.dtype != QuantDType::Q4_0G32 {
            continue;
        }
        if entry.ndim != 2
            || entry.shape[0] != spec.out_dim as u64
            || entry.shape[1] != spec.in_dim as u64
        {
            return Err(invalid(format!(
                "Q4_0G32 tensor `{w_name}` shape mismatch against schema"
            )));
        }
        if spec.in_dim > MAX_Q4_K {
            return Err(invalid(format!(
                "Q4_0G32 tensor `{w_name}` k={} exceeds MAX_Q4_K={MAX_Q4_K}",
                spec.in_dim
            )));
        }
        let gs = usize::from(entry.group_size);
        let layout = query_q4_layout(isa_tier, spec.out_dim, spec.in_dim, gs)
            .map_err(|e| invalid(format!("Q4 layout error for `{w_name}`: {e}")))?;
        total_bytes = total_bytes
            .checked_add(layout.packed_bytes)
            .ok_or_else(|| invalid("Q4 repack byte counter overflow"))?;
        if total_bytes > max_total_bytes {
            return Err(invalid(format!(
                "Q4 repack total {total_bytes} bytes exceeds cap {max_total_bytes} bytes"
            )));
        }
        if CanonicalQ4G32::split_payload(bytes, spec.out_dim, spec.in_dim, gs).is_none() {
            return Err(invalid(format!("invalid Q4 payload for `{w_name}`")));
        }
        max_k = max_k.max(spec.in_dim);
        to_repack.push((w_name, spec.out_dim, spec.in_dim, gs, bytes));
    }

    if to_repack.is_empty() {
        return Ok(None);
    }

    // Pass 2: repack only after every bound and total-byte budget passed.
    for (w_name, n, k, gs, bytes) in to_repack {
        let (scales_bytes, quants_bytes) = CanonicalQ4G32::split_payload(bytes, n, k, gs)
            .ok_or_else(|| invalid(format!("invalid Q4 payload for `{w_name}`")))?;
        let mut scales_bf16 = Vec::with_capacity(scales_bytes.len() / 2);
        for &chunk in scales_bytes.as_chunks::<2>().0 {
            scales_bf16.push(u16::from_le_bytes(chunk));
        }
        let canonical = CanonicalQ4G32 {
            n,
            k,
            group_size: gs,
            scales_bf16,
            quants_qsu4: quants_bytes.to_vec(),
        };
        let matrix = RepackedQ4Matrix::from_canonical(isa_tier, &canonical, None)
            .map_err(|e| invalid(format!("Q4 repack failed for `{w_name}`: {e}")))?;
        repacked.insert(w_name, matrix);
    }

    // Bounded chunked arena (guaranteed finite because max_k <= MAX_Q4_K = 8192 -> <= ~1.3 MiB).
    let cap = (Q4_ROW_CHUNK + 16)
        .checked_mul(max_k.saturating_mul(2).saturating_add(512))
        .ok_or_else(|| invalid("Q4 arena capacity overflow"))?
        .max(1024 * 1024);

    Ok(Some(Q4Cache {
        repacked,
        arena: Some(Mutex::new(StaticArena::new(cap))),
        packed_bytes: total_bytes,
    }))
}

/// Stateless unified linear projection dispatcher supporting all 4 QTTS weight dtypes.
pub struct CpuLinear;

impl CpuLinear {
    pub fn forward(
        store: &CpuStagesStore,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        m: usize,
        lhs: &[f32],
        dst: &mut [f32],
    ) -> Result<(), String> {
        Self::forward_with_cache(
            store,
            store.helper_q4.as_ref(),
            prefix,
            out_dim,
            in_dim,
            m,
            lhs,
            dst,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_cache(
        store: &CpuStagesStore,
        q4_cache: Option<&Q4Cache>,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        m: usize,
        lhs: &[f32],
        dst: &mut [f32],
    ) -> Result<(), String> {
        let expected_lhs = m
            .checked_mul(in_dim)
            .ok_or_else(|| format!("{prefix}: lhs dim overflow ({m}x{in_dim})"))?;
        let expected_dst = m
            .checked_mul(out_dim)
            .ok_or_else(|| format!("{prefix}: dst dim overflow ({m}x{out_dim})"))?;
        if lhs.len() != expected_lhs || dst.len() != expected_dst {
            return Err(format!(
                "{prefix}: linear buffer mismatch (m={m}, k={in_dim}, n={out_dim}, lhs={}, dst={})",
                lhs.len(),
                dst.len()
            ));
        }
        if m == 0 || out_dim == 0 {
            return Ok(());
        }
        check_all_finite(prefix, lhs)?;

        let w_name = format!("{prefix}.weight");
        let (entry, _) = store
            .container
            .tensor_bytes(&w_name)
            .ok_or_else(|| format!("missing linear weight `{w_name}`"))?;
        if entry.ndim != 2 || entry.shape[0] != out_dim as u64 || entry.shape[1] != in_dim as u64 {
            return Err(format!(
                "{prefix}: weight shape mismatch (expected [{out_dim}, {in_dim}], got {:?})",
                &entry.shape[..usize::from(entry.ndim).min(4)]
            ));
        }

        let bias_name = format!("{prefix}.bias");
        let bias: Option<Cow<'_, [f32]>> = if store.container.tensor_bytes(&bias_name).is_some() {
            Some(load_f32_cow(&store.container, &bias_name, out_dim).map_err(|e| e.to_string())?)
        } else {
            None
        };

        let weight_elems = out_dim
            .checked_mul(in_dim)
            .ok_or_else(|| format!("{prefix}: weight element overflow"))?;

        match entry.dtype {
            QuantDType::F32 => {
                let w = load_f32_cow(&store.container, &w_name, weight_elems)
                    .map_err(|e| e.to_string())?;
                sgemm_nt_f32_f32(
                    &store.pool,
                    m,
                    out_dim,
                    in_dim,
                    lhs,
                    in_dim,
                    &w,
                    in_dim,
                    bias.as_deref(),
                    dst,
                    out_dim,
                    0.0,
                );
            }
            QuantDType::F16 => {
                let w = load_f16_cow(&store.container, &w_name, weight_elems)
                    .map_err(|e| e.to_string())?;
                sgemm_nt_f32_f16(
                    &store.pool,
                    m,
                    out_dim,
                    in_dim,
                    lhs,
                    in_dim,
                    &w,
                    in_dim,
                    bias.as_deref(),
                    dst,
                    out_dim,
                    0.0,
                );
            }
            QuantDType::Q8_0G32 => {
                let view = store
                    .container
                    .tensor_q8_view(&w_name)
                    .map_err(|e| e.to_string())?;
                matmul_q8_g32_view(&store.pool, m, lhs, view, dst);
                if let Some(b) = bias.as_deref() {
                    add_bias_inplace(m, out_dim, b, dst);
                }
            }
            QuantDType::Q4_0G32 => {
                if in_dim > MAX_Q4_K {
                    return Err(format!(
                        "{prefix}: Q4_0G32 k={in_dim} exceeds MAX_Q4_K={MAX_Q4_K}"
                    ));
                }
                // Pre-HAL row guard prevents portable_pack_lhs_f32 returning -2 / HAL assert panic.
                validate_q4_lhs_rows(prefix, m, in_dim, lhs)?;
                let cache = q4_cache
                    .ok_or_else(|| format!("missing Q4 repack cache for `{w_name}`"))?;
                let mat = cache
                    .repacked
                    .get(&w_name)
                    .ok_or_else(|| format!("missing repacked Q4 matrix `{w_name}`"))?;
                let arena_mu = cache
                    .arena
                    .as_ref()
                    .ok_or_else(|| "missing Q4 scratch arena".to_string())?;
                let arena = arena_mu
                    .lock()
                    .map_err(|_| "Q4 scratch arena lock poisoned".to_string())?;
                let view = mat.as_view();
                let mut off = 0usize;
                while off < m {
                    let take = (m - off).min(Q4_ROW_CHUNK);
                    store.kleidi.matmul_q4_g32(
                        &store.pool,
                        &arena,
                        take,
                        &lhs[off * in_dim..(off + take) * in_dim],
                        view,
                        &mut dst[off * out_dim..(off + take) * out_dim],
                    );
                    off += take;
                }
                if let Some(b) = bias.as_deref() {
                    add_bias_inplace(m, out_dim, b, dst);
                }
            }
            other => {
                return Err(format!(
                    "{prefix}: unsupported linear weight dtype {other:?}"
                ));
            }
        }
        check_all_finite(prefix, dst)?;
        Ok(())
    }
}

#[inline]
fn add_bias_inplace(m: usize, n: usize, bias: &[f32], dst: &mut [f32]) {
    for row in dst.chunks_exact_mut(n).take(m) {
        for (y, &b) in row.iter_mut().zip(bias.iter()) {
            *y += b;
        }
    }
}

/// Convert a scalar raw float (F32/F16/BF16) helper used by tests & utilities.
#[allow(dead_code)]
#[inline]
pub(crate) fn decode_float_elem(dtype: QuantDType, raw: &[u8]) -> f32 {
    match dtype {
        QuantDType::F32 => f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        QuantDType::F16 => f16_to_f32(u16::from_le_bytes([raw[0], raw[1]])),
        QuantDType::Bf16 => bf16_to_f32(u16::from_le_bytes([raw[0], raw[1]])),
        _ => f32::NAN,
    }
}
