//! Numerical accuracy and schema-validation tests for `cpu_stages` (100% safe Rust).

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use voice_ace::config::{DIT_HIDDEN_DIM, LATENT_DIM, LM_WIDTH, MUSIC_EMB_DIM};
use voice_contract::{CancelToken, ModelSource};
use voice_hal::plugin_abi::{AccelPerfHint, AccelRunParams, TensorIn, TensorOut};
use voice_hal::quant::{f32_slice_to_f16, CanonicalQ4G32, CanonicalQ8G32, QuantDType};
use voice_runtime::package::{crc32_ieee, QttsContainer, QTTS_HEADER_LEN, QTTS_MAGIC, QTTS_VERSION};
use voice_runtime::AccelBackendHealth;

use super::text_tower::{run_gdn_recurrence_head, softplus_f32, TextTowerDims};
use super::weights::{
    advise_dontneed_prefix, build_q4_cache_for_specs, helper_linear_specs,
    text_tower_linear_specs, validate_cpu_stages_container, validate_cpu_stages_fingerprint,
    validate_text_tower_tensors, CpuLinear, CpuStagesStore, FRONT_AUDIO_IN_DIM, FRONT_TIME_DIM,
    MAX_Q4_K, MAX_RESIDENT_Q4_REPACK_BYTES,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "voice_apple_cpu_stages_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn align_up_64(v: u64) -> u64 {
    (v + 63) & !63
}

struct TensorSpec {
    name: String,
    dtype: QuantDType,
    group_size: u16,
    shape: Vec<u64>,
    /// `None` creates a zero-filled sparse payload of `byte_len` (0 physical disk blocks).
    payload: Option<Vec<u8>>,
    byte_len: u64,
}

/// Minimal pure-Rust `QTTS0001` writer supporting real and sparse payloads for tests.
pub(crate) struct QttsTestWriter {
    tensors: Vec<TensorSpec>,
    fingerprint: [u8; 16],
    meta_model_fp: Option<String>,
}

impl QttsTestWriter {
    pub(crate) fn new() -> Self {
        Self {
            tensors: Vec::new(),
            fingerprint: [0xAA; 16],
            meta_model_fp: None,
        }
    }

    pub(crate) fn with_fingerprint(mut self, fp: [u8; 16]) -> Self {
        self.fingerprint = fp;
        self
    }

    pub(crate) fn with_meta_model_fp(mut self, fp_hex: impl Into<String>) -> Self {
        self.meta_model_fp = Some(fp_hex.into());
        self
    }

    pub(crate) fn push_f32(&mut self, name: impl Into<String>, shape: &[usize], data: &[f32]) {
        let elems: usize = shape.iter().product();
        assert_eq!(elems, data.len());
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push(TensorSpec {
            name: name.into(),
            dtype: QuantDType::F32,
            group_size: 0,
            shape: shape.iter().map(|&d| d as u64).collect(),
            byte_len: bytes.len() as u64,
            payload: Some(bytes),
        });
    }

    pub(crate) fn push_f16(&mut self, name: impl Into<String>, shape: &[usize], data: &[f32]) {
        let elems: usize = shape.iter().product();
        assert_eq!(elems, data.len());
        let mut f16s = vec![0u16; data.len()];
        f32_slice_to_f16(data, &mut f16s);
        let mut bytes = Vec::with_capacity(f16s.len() * 2);
        for &v in &f16s {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push(TensorSpec {
            name: name.into(),
            dtype: QuantDType::F16,
            group_size: 0,
            shape: shape.iter().map(|&d| d as u64).collect(),
            byte_len: bytes.len() as u64,
            payload: Some(bytes),
        });
    }

    pub(crate) fn push_q8(&mut self, name: impl Into<String>, n: usize, k: usize, data: &[f32]) -> CanonicalQ8G32 {
        let q8 = CanonicalQ8G32::quantize_from_f32(data, n, k, 32);
        let (scales_bytes, quants_off, total) = CanonicalQ8G32::serialized_offsets(n, k, 32);
        let mut bytes = vec![0u8; total];
        for (i, &s) in q8.scales_bf16.iter().enumerate() {
            bytes[i * 2..i * 2 + 2].copy_from_slice(&s.to_le_bytes());
        }
        assert_eq!(scales_bytes, q8.scales_bf16.len() * 2);
        for (i, &q) in q8.quants_i8.iter().enumerate() {
            bytes[quants_off + i] = q as u8;
        }
        self.tensors.push(TensorSpec {
            name: name.into(),
            dtype: QuantDType::Q8_0G32,
            group_size: 32,
            shape: vec![n as u64, k as u64],
            byte_len: bytes.len() as u64,
            payload: Some(bytes),
        });
        q8
    }

    pub(crate) fn push_q4(&mut self, name: impl Into<String>, n: usize, k: usize, data: &[f32]) -> CanonicalQ4G32 {
        let q4 = CanonicalQ4G32::quantize_from_f32(data, n, k, 32);
        let (scales_bytes, quants_off, total) = CanonicalQ4G32::serialized_offsets(n, k, 32);
        let mut bytes = vec![0u8; total];
        for (i, &s) in q4.scales_bf16.iter().enumerate() {
            bytes[i * 2..i * 2 + 2].copy_from_slice(&s.to_le_bytes());
        }
        assert_eq!(scales_bytes, q4.scales_bf16.len() * 2);
        bytes[quants_off..total].copy_from_slice(&q4.quants_qsu4);
        self.tensors.push(TensorSpec {
            name: name.into(),
            dtype: QuantDType::Q4_0G32,
            group_size: 32,
            shape: vec![n as u64, k as u64],
            byte_len: bytes.len() as u64,
            payload: Some(bytes),
        });
        q4
    }

    pub(crate) fn push_sparse_f16(&mut self, name: impl Into<String>, shape: &[usize]) {
        let elems: u64 = shape.iter().map(|&d| d as u64).product();
        self.tensors.push(TensorSpec {
            name: name.into(),
            dtype: QuantDType::F16,
            group_size: 0,
            shape: shape.iter().map(|&d| d as u64).collect(),
            payload: None,
            byte_len: elems * 2,
        });
    }

    pub(crate) fn push_sparse_q4(&mut self, name: impl Into<String>, n: usize, k: usize) {
        let (_sb, _qo, total) = CanonicalQ4G32::serialized_offsets(n, k, 32);
        self.tensors.push(TensorSpec {
            name: name.into(),
            dtype: QuantDType::Q4_0G32,
            group_size: 32,
            shape: vec![n as u64, k as u64],
            payload: None,
            byte_len: total as u64,
        });
    }

    pub(crate) fn write_to(&self, path: &Path) {
        let meta_str = match &self.meta_model_fp {
            Some(fp_hex) => format!(
                r#"{{"model_arch":"ace_step","model_id":"cpu_stages_test","preset":"test","sample_rate":48000,"frame_rate_hz":25.0,"model_config":{{"model_fp":"{fp_hex}"}}}}"#
            ),
            None => r#"{"model_arch":"ace_step","model_id":"cpu_stages_test","preset":"test","sample_rate":48000,"frame_rate_hz":25.0}"#.to_string(),
        };
        let meta = meta_str.as_bytes();
        let meta_off = QTTS_HEADER_LEN as u64;
        let meta_len = meta.len() as u64;
        let index_off = align_up_64(meta_off + meta_len);

        let index_len: u64 = self
            .tensors
            .iter()
            .map(|t| 4u64 + t.name.len() as u64 + 56u64)
            .sum();
        let mut cursor = align_up_64(index_off + index_len);

        let mut index_buf = Vec::with_capacity(index_len as usize);
        let mut payload_offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let data_off = cursor;
            payload_offsets.push(data_off);
            cursor = align_up_64(data_off + t.byte_len);

            let name_bytes = t.name.as_bytes();
            index_buf.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
            index_buf.extend_from_slice(name_bytes);
            index_buf.extend_from_slice(&4u16.to_le_bytes()); // module = Other
            index_buf.extend_from_slice(&(t.dtype as u16).to_le_bytes());
            index_buf.extend_from_slice(&t.group_size.to_le_bytes());
            index_buf.extend_from_slice(&(t.shape.len() as u16).to_le_bytes());
            for axis in 0..4 {
                let d = t.shape.get(axis).copied().unwrap_or(0);
                index_buf.extend_from_slice(&d.to_le_bytes());
            }
            index_buf.extend_from_slice(&data_off.to_le_bytes());
            index_buf.extend_from_slice(&t.byte_len.to_le_bytes());
        }

        let total_len = cursor;
        let mut hdr = [0u8; QTTS_HEADER_LEN];
        hdr[0..8].copy_from_slice(QTTS_MAGIC);
        hdr[8..12].copy_from_slice(&QTTS_VERSION.to_le_bytes());
        hdr[16..32].copy_from_slice(&self.fingerprint);
        hdr[32..40].copy_from_slice(&meta_off.to_le_bytes());
        hdr[40..48].copy_from_slice(&meta_len.to_le_bytes());
        // vocab & prefix_kv empty (offset=0, len=0)
        hdr[80..88].copy_from_slice(&index_off.to_le_bytes());
        hdr[88..96].copy_from_slice(&index_len.to_le_bytes());
        hdr[96..100].copy_from_slice(&(self.tensors.len() as u32).to_le_bytes());
        let crc = crc32_ieee(&hdr[0..100]);
        hdr[100..104].copy_from_slice(&crc.to_le_bytes());

        let mut file = File::create(path).unwrap();
        file.set_len(total_len).unwrap();
        file.write_all(&hdr).unwrap();
        file.seek(SeekFrom::Start(meta_off)).unwrap();
        file.write_all(meta).unwrap();
        file.seek(SeekFrom::Start(index_off)).unwrap();
        file.write_all(&index_buf).unwrap();
        for (t, off) in self.tensors.iter().zip(payload_offsets) {
            if let Some(ref bytes) = t.payload {
                file.seek(SeekFrom::Start(off)).unwrap();
                file.write_all(bytes).unwrap();
            }
        }
        file.flush().unwrap();
    }
}

/// Write a full production-schema sparse `cpu_stages.qtts` (all 8 subgraphs, ~0 disk/RAM)
/// with the default `0xAA` fingerprint.
pub(crate) fn write_sparse_full_cpu_stages_qtts(path: &Path) {
    write_sparse_full_cpu_stages_qtts_with_fp(path, [0xAA; 16], None);
}

/// Write a full production-schema sparse `cpu_stages.qtts` with explicit header/metadata `model_fp`.
pub(crate) fn write_sparse_full_cpu_stages_qtts_with_fp(
    path: &Path,
    fp: [u8; 16],
    meta_fp_hex: Option<&str>,
) {
    let mut w = QttsTestWriter::new().with_fingerprint(fp);
    if let Some(hex) = meta_fp_hex {
        w = w.with_meta_model_fp(hex);
    }
    // write
    w.push_sparse_f16("cpu.write.projection.weight", &[LM_WIDTH, LM_WIDTH]);
    w.push_f32("cpu.write.scale", &[LM_WIDTH], &vec![1.0; LM_WIDTH]);
    // front_cond
    w.push_f32("cpu.front.target_proj.bias", &[DIT_HIDDEN_DIM], &vec![0.0; DIT_HIDDEN_DIM]);
    w.push_sparse_f16("cpu.front.src_proj.weight", &[DIT_HIDDEN_DIM, LATENT_DIM]);
    w.push_sparse_f16("cpu.front.proj_in.weight", &[DIT_HIDDEN_DIM, FRONT_AUDIO_IN_DIM]);
    w.push_sparse_f16("cpu.front.music_proj.weight", &[DIT_HIDDEN_DIM, MUSIC_EMB_DIM]);
    // front_step
    w.push_sparse_f16("cpu.front.step_target_proj.weight", &[DIT_HIDDEN_DIM, LATENT_DIM]);
    w.push_sparse_f16("cpu.front.t_embed.mlp.0.weight", &[DIT_HIDDEN_DIM, FRONT_TIME_DIM]);
    w.push_sparse_f16("cpu.front.t_embed.mlp.2.weight", &[DIT_HIDDEN_DIM, DIT_HIDDEN_DIM]);
    // tail
    w.push_f32("cpu.tail.final_norm.weight", &[DIT_HIDDEN_DIM], &vec![0.0; DIT_HIDDEN_DIM]);
    w.push_sparse_f16("cpu.tail.proj_out.weight", &[DIT_HIDDEN_DIM, DIT_HIDDEN_DIM]);
    w.push_sparse_f16("cpu.tail.flow_head.weight", &[LATENT_DIM, DIT_HIDDEN_DIM]);
    // text towers (2 x 24L sparse F16)
    let dims = TextTowerDims::PROD;
    let qkv_dim = dims.gdn_heads * dims.gdn_head_dim * 3;
    let gdn_inner = dims.gdn_heads * dims.gdn_head_dim;
    let attn_q_dim = dims.q_heads * dims.head_dim * 2;
    let attn_inner = dims.q_heads * dims.head_dim;
    let kv_dim = dims.kv_heads * dims.head_dim;
    for tower in ["prompt", "lyrics"] {
        for i in 0..dims.total_layers {
            let lp = format!("cpu.{tower}.layers.{i}");
            w.push_sparse_f16(format!("{lp}.input_layernorm.weight"), &[dims.hidden]);
            w.push_sparse_f16(format!("{lp}.post_attention_layernorm.weight"), &[dims.hidden]);
            if i % 4 == 3 {
                w.push_sparse_f16(format!("{lp}.self_attn.q_proj.weight"), &[attn_q_dim, dims.hidden]);
                w.push_sparse_f16(format!("{lp}.self_attn.q_norm.weight"), &[dims.head_dim]);
                w.push_sparse_f16(format!("{lp}.self_attn.k_proj.weight"), &[kv_dim, dims.hidden]);
                w.push_sparse_f16(format!("{lp}.self_attn.k_norm.weight"), &[dims.head_dim]);
                w.push_sparse_f16(format!("{lp}.self_attn.v_proj.weight"), &[kv_dim, dims.hidden]);
                w.push_sparse_f16(format!("{lp}.self_attn.o_proj.weight"), &[dims.hidden, attn_inner]);
            } else {
                w.push_sparse_f16(format!("{lp}.linear_attn.in_proj_qkv.weight"), &[qkv_dim, dims.hidden]);
                w.push_sparse_f16(format!("{lp}.linear_attn.conv1d.weight"), &[qkv_dim, 4]);
                w.push_sparse_f16(format!("{lp}.linear_attn.in_proj_b.weight"), &[dims.gdn_heads, dims.hidden]);
                w.push_sparse_f16(format!("{lp}.linear_attn.in_proj_a.weight"), &[dims.gdn_heads, dims.hidden]);
                w.push_sparse_f16(format!("{lp}.linear_attn.dt_bias"), &[dims.gdn_heads]);
                w.push_sparse_f16(format!("{lp}.linear_attn.A_log"), &[dims.gdn_heads]);
                w.push_sparse_f16(format!("{lp}.linear_attn.norm.weight"), &[dims.gdn_head_dim]);
                w.push_sparse_f16(format!("{lp}.linear_attn.in_proj_z.weight"), &[gdn_inner, dims.hidden]);
                w.push_sparse_f16(format!("{lp}.linear_attn.out_proj.weight"), &[dims.hidden, gdn_inner]);
            }
            w.push_sparse_f16(format!("{lp}.mlp.gate_proj.weight"), &[dims.ffn, dims.hidden]);
            w.push_sparse_f16(format!("{lp}.mlp.up_proj.weight"), &[dims.ffn, dims.hidden]);
            w.push_sparse_f16(format!("{lp}.mlp.down_proj.weight"), &[dims.hidden, dims.ffn]);
        }
        w.push_sparse_f16(format!("cpu.{tower}.norm.weight"), &[dims.hidden]);
        w.push_sparse_f16(format!("cpu.{tower}.dit_proj.weight"), &[dims.out_dim, dims.hidden]);
    }
    w.write_to(path);
}

fn gen_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn naive_matmul_nt(m: usize, n: usize, k: usize, lhs: &[f32], w: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = bias.map_or(0.0f64, |b| b[c] as f64);
            for kk in 0..k {
                acc += (lhs[r * k + kk] as f64) * (w[c * k + kk] as f64);
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

fn naive_rmsnorm(x: &[f32], w: &[f32], eps: f64, plus_one: bool) -> Vec<f32> {
    let d = w.len();
    let rows = x.len() / d;
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let sq: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = (sq / (d as f64) + eps).sqrt().recip();
        for c in 0..d {
            let scale = if plus_one { w[c] as f64 + 1.0 } else { w[c] as f64 };
            out[r * d + c] = ((xr[c] as f64) * inv * scale) as f32;
        }
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn open_store(path: &Path, dims: TextTowerDims) -> Arc<CpuStagesStore> {
    let container = Arc::new(
        QttsContainer::open(&ModelSource::FilePath(path.to_str().unwrap().to_string())).unwrap(),
    );
    let specs: Vec<_> = container
        .tensors()
        .iter()
        .filter(|t| t.dtype == QuantDType::Q4_0G32 && t.ndim == 2)
        .filter_map(|t| {
            let prefix = t.name.strip_suffix(".weight")?;
            Some(super::weights::LinearSpec {
                prefix: prefix.to_string(),
                out_dim: t.shape[0] as usize,
                in_dim: t.shape[1] as usize,
                allow_bias: true,
            })
        })
        .collect();
    Arc::new(CpuStagesStore::from_validated_container(path.to_path_buf(), container, dims, &specs).unwrap())
}

fn dequant_q8(q: &CanonicalQ8G32) -> Vec<f32> {
    let bpr = q.k / q.group_size;
    let mut out = vec![0.0f32; q.n * q.k];
    for r in 0..q.n {
        for b in 0..bpr {
            let s = voice_hal::quant::bf16_to_f32(q.scales_bf16[r * bpr + b]);
            for i in 0..q.group_size {
                out[r * q.k + b * q.group_size + i] = (q.quants_i8[r * q.k + b * q.group_size + i] as f32) * s;
            }
        }
    }
    out
}

#[test]
fn cpu_linear_matches_reference_across_all_four_dtypes_and_q4_chunks() {
    let tmp = TempDir::new("linear_dtypes");
    let path = tmp.0.join("lin.qtts");
    let (n, k) = (48usize, 64usize);
    let w_f32 = gen_vec(n * k, 11, 0.25);
    let bias = gen_vec(n, 12, 0.1);

    let mut writer = QttsTestWriter::new();
    writer.push_f32("lin_f32.weight", &[n, k], &w_f32);
    writer.push_f32("lin_f32.bias", &[n], &bias);
    writer.push_f16("lin_f16.weight", &[n, k], &w_f32);
    writer.push_f16("lin_f16.bias", &[n], &bias);
    let q8 = writer.push_q8("lin_q8.weight", n, k, &w_f32);
    writer.push_f32("lin_q8.bias", &[n], &bias);
    let q4 = writer.push_q4("lin_q4.weight", n, k, &w_f32);
    writer.push_f32("lin_q4.bias", &[n], &bias);
    writer.write_to(&path);

    let store = open_store(&path, TextTowerDims::PROD);
    // m = 70 exercises multi-chunk Q4_ROW_CHUNK (64 + 6).
    let m = 70usize;
    let lhs = gen_vec(m * k, 13, 0.5);
    let ref_fp32 = naive_matmul_nt(m, n, k, &lhs, &w_f32, Some(&bias));
    let ref_q8 = naive_matmul_nt(m, n, k, &lhs, &dequant_q8(&q8), Some(&bias));
    let ref_q4 = naive_matmul_nt(m, n, k, &lhs, &q4.dequantize_to_f32(), Some(&bias));

    let mut out = vec![0.0f32; m * n];
    CpuLinear::forward(&store, "lin_f32", n, k, m, &lhs, &mut out).unwrap();
    assert!(max_abs_diff(&out, &ref_fp32) < 1e-4);

    CpuLinear::forward(&store, "lin_f16", n, k, m, &lhs, &mut out).unwrap();
    assert!(max_abs_diff(&out, &ref_fp32) < 5e-3);

    CpuLinear::forward(&store, "lin_q8", n, k, m, &lhs, &mut out).unwrap();
    let q8_diff = max_abs_diff(&out, &ref_q8);
    let q8_cos = cosine_sim(&out, &ref_q8);
    assert!(
        q8_cos > 0.999 && q8_diff < 2e-2,
        "Q8 mismatch: cos={q8_cos}, max_abs_diff={q8_diff}"
    );

    CpuLinear::forward(&store, "lin_q4", n, k, m, &lhs, &mut out).unwrap();
    let q4_diff = max_abs_diff(&out, &ref_q4);
    let q4_cos = cosine_sim(&out, &ref_q4);
    assert!(
        q4_cos > 0.999 && q4_diff < 2e-2,
        "Q4 mismatch: cos={q4_cos}, max_abs_diff={q4_diff}"
    );
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt())
}

#[test]
fn write_subgraph_matches_naive_reference_for_n1_n8_n16_and_dtypes() {
    let tmp = TempDir::new("write");
    for (tag, dtype) in [("f32", QuantDType::F32), ("f16", QuantDType::F16), ("q8", QuantDType::Q8_0G32)] {
        let path = tmp.0.join(format!("write_{tag}.qtts"));
        let w = gen_vec(LM_WIDTH * LM_WIDTH, 21, 0.02);
        let scale = if tag == "f16" {
            vec![0.75f32]
        } else {
            gen_vec(LM_WIDTH, 22, 0.5)
        };
        let mut writer = QttsTestWriter::new();
        let w_ref = match dtype {
            QuantDType::F32 => {
                writer.push_f32("cpu.write.projection.weight", &[LM_WIDTH, LM_WIDTH], &w);
                w.clone()
            }
            QuantDType::F16 => {
                writer.push_f16("cpu.write.projection.weight", &[LM_WIDTH, LM_WIDTH], &w);
                w.clone()
            }
            QuantDType::Q8_0G32 => {
                let q8 = writer.push_q8("cpu.write.projection.weight", LM_WIDTH, LM_WIDTH, &w);
                dequant_q8(&q8)
            }
            _ => unreachable!(),
        };
        writer.push_f32("cpu.write.scale", &[scale.len()], &scale);
        writer.write_to(&path);

        let store = open_store(&path, TextTowerDims::PROD);
        let health = Arc::new(AccelBackendHealth::new());
        let sg = store.open_subgraph("write", health).unwrap();
        let cancel = CancelToken::new();
        let params = AccelRunParams::new(1, AccelPerfHint::Balanced);

        for n in [1usize, 8, 16] {
            let x = gen_vec(n * LM_WIDTH, 30 + n as u64, 0.5);
            let mut y = vec![0.0f32; n * LM_WIDTH];
            let ins = [TensorIn::new(c"x", &x, 2, [n as u32, LM_WIDTH as u32, 0, 0])];
            let mut outs = [TensorOut::new(c"y", &mut y, 2, [n as u32, LM_WIDTH as u32, 0, 0])];
            sg.run_guarded("test", &ins, &mut outs, &params, &cancel).unwrap();

            let mut expected = naive_matmul_nt(n, LM_WIDTH, LM_WIDTH, &x, &w_ref, None);
            for row in expected.as_chunks_mut::<LM_WIDTH>().0 {
                if scale.len() == 1 {
                    for v in row {
                        *v *= scale[0];
                    }
                } else {
                    for (v, &s) in row.iter_mut().zip(scale.iter()) {
                        *v *= s;
                    }
                }
            }
            let tol = match dtype {
                QuantDType::F32 => 1e-4,
                QuantDType::F16 => 5e-3,
                _ => 2e-2,
            };
            let diff = max_abs_diff(&y, &expected);
            assert!(diff < tol, "write({tag}, n={n}) max_abs_diff={diff} >= {tol}");
        }
    }
}

#[test]
fn front_cond_front_step_and_tail_match_naive_reference() {
    let tmp = TempDir::new("helpers");
    let path = tmp.0.join("helpers.qtts");
    let mut writer = QttsTestWriter::new();

    // front_cond weights
    let tb = gen_vec(DIT_HIDDEN_DIM, 40, 0.2);
    let src_w = gen_vec(DIT_HIDDEN_DIM * LATENT_DIM, 41, 0.03);
    let src_b = gen_vec(DIT_HIDDEN_DIM, 42, 0.1);
    let pin_w = gen_vec(DIT_HIDDEN_DIM * FRONT_AUDIO_IN_DIM, 43, 0.01);
    let pin_b = gen_vec(DIT_HIDDEN_DIM, 44, 0.1);
    let mus_w = gen_vec(DIT_HIDDEN_DIM * MUSIC_EMB_DIM, 45, 0.02);
    writer.push_f32("cpu.front.target_proj.bias", &[DIT_HIDDEN_DIM], &tb);
    writer.push_f32("cpu.front.src_proj.weight", &[DIT_HIDDEN_DIM, LATENT_DIM], &src_w);
    writer.push_f32("cpu.front.src_proj.bias", &[DIT_HIDDEN_DIM], &src_b);
    writer.push_f32("cpu.front.proj_in.weight", &[DIT_HIDDEN_DIM, FRONT_AUDIO_IN_DIM], &pin_w);
    writer.push_f32("cpu.front.proj_in.bias", &[DIT_HIDDEN_DIM], &pin_b);
    writer.push_f32("cpu.front.music_proj.weight", &[DIT_HIDDEN_DIM, MUSIC_EMB_DIM], &mus_w);

    // front_step weights
    let step_w = gen_vec(DIT_HIDDEN_DIM * LATENT_DIM, 50, 0.03);
    let m0_w = gen_vec(DIT_HIDDEN_DIM * FRONT_TIME_DIM, 51, 0.03);
    let m0_b = gen_vec(DIT_HIDDEN_DIM, 52, 0.1);
    let m2_w = gen_vec(DIT_HIDDEN_DIM * DIT_HIDDEN_DIM, 53, 0.02);
    let m2_b = gen_vec(DIT_HIDDEN_DIM, 54, 0.1);
    writer.push_f32("cpu.front.step_target_proj.weight", &[DIT_HIDDEN_DIM, LATENT_DIM], &step_w);
    writer.push_f32("cpu.front.t_embed.mlp.0.weight", &[DIT_HIDDEN_DIM, FRONT_TIME_DIM], &m0_w);
    writer.push_f32("cpu.front.t_embed.mlp.0.bias", &[DIT_HIDDEN_DIM], &m0_b);
    writer.push_f32("cpu.front.t_embed.mlp.2.weight", &[DIT_HIDDEN_DIM, DIT_HIDDEN_DIM], &m2_w);
    writer.push_f32("cpu.front.t_embed.mlp.2.bias", &[DIT_HIDDEN_DIM], &m2_b);

    // tail weights
    let t_norm = gen_vec(DIT_HIDDEN_DIM, 60, 0.2);
    let po_w = gen_vec(DIT_HIDDEN_DIM * DIT_HIDDEN_DIM, 61, 0.02);
    let po_b = gen_vec(DIT_HIDDEN_DIM, 62, 0.1);
    let fh_w = gen_vec(LATENT_DIM * DIT_HIDDEN_DIM, 63, 0.02);
    let fh_b = gen_vec(LATENT_DIM, 64, 0.1);
    writer.push_f32("cpu.tail.final_norm.weight", &[DIT_HIDDEN_DIM], &t_norm);
    writer.push_f32("cpu.tail.proj_out.weight", &[DIT_HIDDEN_DIM, DIT_HIDDEN_DIM], &po_w);
    writer.push_f32("cpu.tail.proj_out.bias", &[DIT_HIDDEN_DIM], &po_b);
    writer.push_f32("cpu.tail.flow_head.weight", &[LATENT_DIM, DIT_HIDDEN_DIM], &fh_w);
    writer.push_f32("cpu.tail.flow_head.bias", &[LATENT_DIM], &fh_b);
    writer.write_to(&path);

    let store = open_store(&path, TextTowerDims::PROD);
    let health = Arc::new(AccelBackendHealth::new());
    let cancel = CancelToken::new();
    let params = AccelRunParams::new(1, AccelPerfHint::Balanced);

    // Verify front_cond (f = 2)
    let f = 2usize;
    let fc_sg = store.open_subgraph("front_cond", Arc::clone(&health)).unwrap();
    let fc_in = gen_vec(f * 37 * LATENT_DIM, 70, 0.4);
    let mut fc_out = vec![0.0f32; f * DIT_HIDDEN_DIM];
    fc_sg
        .run_guarded(
            "fc",
            &[TensorIn::new(c"x", &fc_in, 2, [(f * 37) as u32, LATENT_DIM as u32, 0, 0])],
            &mut [TensorOut::new(c"y", &mut fc_out, 2, [f as u32, DIT_HIDDEN_DIM as u32, 0, 0])],
            &params,
            &cancel,
        )
        .unwrap();
    let src_p = naive_matmul_nt(f, DIT_HIDDEN_DIM, LATENT_DIM, &fc_in[..f * LATENT_DIM], &src_w, Some(&src_b));
    let mut audio = vec![0.0f32; f * FRONT_AUDIO_IN_DIM];
    let mask_off = f * LATENT_DIM;
    let mark_off = mask_off + f * DIT_HIDDEN_DIM;
    let mus_off = mark_off + f * DIT_HIDDEN_DIM;
    for r in 0..f {
        let row = &mut audio[r * FRONT_AUDIO_IN_DIM..(r + 1) * FRONT_AUDIO_IN_DIM];
        row[..DIT_HIDDEN_DIM].copy_from_slice(&tb);
        row[DIT_HIDDEN_DIM..DIT_HIDDEN_DIM * 2].copy_from_slice(&src_p[r * DIT_HIDDEN_DIM..(r + 1) * DIT_HIDDEN_DIM]);
        row[DIT_HIDDEN_DIM * 2..DIT_HIDDEN_DIM * 3].copy_from_slice(&fc_in[mask_off + r * DIT_HIDDEN_DIM..mask_off + (r + 1) * DIT_HIDDEN_DIM]);
        row[DIT_HIDDEN_DIM * 3..].copy_from_slice(&fc_in[mark_off + r * DIT_HIDDEN_DIM..mark_off + (r + 1) * DIT_HIDDEN_DIM]);
    }
    let mut fc_ref = naive_matmul_nt(f, DIT_HIDDEN_DIM, FRONT_AUDIO_IN_DIM, &audio, &pin_w, Some(&pin_b));
    let mus_p = naive_matmul_nt(f, DIT_HIDDEN_DIM, MUSIC_EMB_DIM, &fc_in[mus_off..], &mus_w, None);
    for (a, &b) in fc_ref.iter_mut().zip(mus_p.iter()) {
        *a += b;
    }
    assert!(max_abs_diff(&fc_out, &fc_ref) < 1e-4);

    // Verify front_step (f = 3)
    let f_s = 3usize;
    let fs_sg = store.open_subgraph("front_step", Arc::clone(&health)).unwrap();
    let fs_in = gen_vec((f_s + 2) * LATENT_DIM, 71, 0.4);
    let mut fs_out = vec![0.0f32; (1 + f_s) * DIT_HIDDEN_DIM];
    fs_sg
        .run_guarded(
            "fs",
            &[TensorIn::new(c"x", &fs_in, 2, [(f_s + 2) as u32, LATENT_DIM as u32, 0, 0])],
            &mut [TensorOut::new(c"y", &mut fs_out, 2, [(1 + f_s) as u32, DIT_HIDDEN_DIM as u32, 0, 0])],
            &params,
            &cancel,
        )
        .unwrap();
    let mut t0 = naive_matmul_nt(1, DIT_HIDDEN_DIM, FRONT_TIME_DIM, &fs_in[f_s * LATENT_DIM..], &m0_w, Some(&m0_b));
    for v in &mut t0 {
        *v = *v / (1.0 + (-*v).exp());
    }
    let mut fs_ref = naive_matmul_nt(1, DIT_HIDDEN_DIM, DIT_HIDDEN_DIM, &t0, &m2_w, Some(&m2_b));
    fs_ref.extend(naive_matmul_nt(f_s, DIT_HIDDEN_DIM, LATENT_DIM, &fs_in[..f_s * LATENT_DIM], &step_w, None));
    assert!(max_abs_diff(&fs_out, &fs_ref) < 1e-4);

    // Verify tail (dit_seq = 10, f = 4, no mask, rank-1 mask, rank-2 mask)
    let (dit_seq, f_t) = (10usize, 4usize);
    let prefix = dit_seq - f_t;
    let tail_sg = store.open_subgraph("tail", health).unwrap();
    let tail_in = gen_vec(dit_seq * DIT_HIDDEN_DIM, 72, 0.5);
    let normed = naive_rmsnorm(&tail_in[prefix * DIT_HIDDEN_DIM..], &t_norm, 1e-6, true);
    let po = naive_matmul_nt(f_t, DIT_HIDDEN_DIM, DIT_HIDDEN_DIM, &normed, &po_w, Some(&po_b));
    let tail_unmasked_ref = naive_matmul_nt(f_t, LATENT_DIM, DIT_HIDDEN_DIM, &po, &fh_w, Some(&fh_b));

    let vm = vec![0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let mut tail_masked_ref = tail_unmasked_ref.clone();
    for r in 0..f_t {
        for c in 0..LATENT_DIM {
            tail_masked_ref[r * LATENT_DIM + c] *= vm[prefix + r];
        }
    }
    let mut tail_out = vec![0.0f32; f_t * LATENT_DIM];
    // Missing valid_mask in varlen mode MUST fail closed (isolated health so later tests run).
    let tail_sg_neg = store
        .open_subgraph("tail", Arc::new(AccelBackendHealth::new()))
        .unwrap();
    assert!(
        tail_sg_neg
            .run_guarded(
                "tail_nomask",
                &[TensorIn::new(c"x", &tail_in, 2, [dit_seq as u32, DIT_HIDDEN_DIM as u32, 0, 0])],
                &mut [TensorOut::new(c"y", &mut tail_out, 2, [f_t as u32, LATENT_DIM as u32, 0, 0])],
                &params,
                &cancel,
            )
            .is_err(),
        "varlen tail must reject missing valid_mask"
    );
    for (rank, dims) in [(1u32, [dit_seq as u32, 0, 0, 0]), (2u32, [dit_seq as u32, 1, 0, 0])] {
        tail_sg
            .run_guarded(
                "tail_mask",
                &[
                    TensorIn::new(c"x", &tail_in, 2, [dit_seq as u32, DIT_HIDDEN_DIM as u32, 0, 0]),
                    TensorIn::new(c"valid_mask", &vm, rank, dims),
                ],
                &mut [TensorOut::new(c"y", &mut tail_out, 2, [f_t as u32, LATENT_DIM as u32, 0, 0])],
                &params,
                &cancel,
            )
            .unwrap();
        assert!(max_abs_diff(&tail_out, &tail_masked_ref) < 1e-4);
    }
}

struct NaiveTowerWeights {
    input_norm: Vec<Vec<f32>>,
    post_norm: Vec<Vec<f32>>,
    qkv_w: Vec<Vec<f32>>,
    conv_w: Vec<Vec<f32>>,
    b_w: Vec<Vec<f32>>,
    a_w: Vec<Vec<f32>>,
    dt_bias: Vec<Vec<f32>>,
    a_log: Vec<Vec<f32>>,
    gdn_norm: Vec<Vec<f32>>,
    z_w: Vec<Vec<f32>>,
    out_w: Vec<Vec<f32>>,
    q_w: Vec<Vec<f32>>,
    q_norm: Vec<Vec<f32>>,
    k_w: Vec<Vec<f32>>,
    k_norm: Vec<Vec<f32>>,
    v_w: Vec<Vec<f32>>,
    o_w: Vec<Vec<f32>>,
    gate_w: Vec<Vec<f32>>,
    up_w: Vec<Vec<f32>>,
    down_w: Vec<Vec<f32>>,
    final_norm: Vec<f32>,
    dit_proj_w: Vec<f32>,
    dit_proj_b: Vec<f32>,
}

fn populate_tiny_tower(
    writer: &mut QttsTestWriter,
    tower: &str,
    dims: &TextTowerDims,
    seed_base: u64,
) -> NaiveTowerWeights {
    let qkv_dim = dims.gdn_heads * dims.gdn_head_dim * 3;
    let gdn_inner = dims.gdn_heads * dims.gdn_head_dim;
    let attn_q_dim = dims.q_heads * dims.head_dim * 2;
    let attn_inner = dims.q_heads * dims.head_dim;
    let kv_dim = dims.kv_heads * dims.head_dim;

    let mut nw = NaiveTowerWeights {
        input_norm: vec![Vec::new(); dims.total_layers],
        post_norm: vec![Vec::new(); dims.total_layers],
        qkv_w: vec![Vec::new(); dims.total_layers],
        conv_w: vec![Vec::new(); dims.total_layers],
        b_w: vec![Vec::new(); dims.total_layers],
        a_w: vec![Vec::new(); dims.total_layers],
        dt_bias: vec![Vec::new(); dims.total_layers],
        a_log: vec![Vec::new(); dims.total_layers],
        gdn_norm: vec![Vec::new(); dims.total_layers],
        z_w: vec![Vec::new(); dims.total_layers],
        out_w: vec![Vec::new(); dims.total_layers],
        q_w: vec![Vec::new(); dims.total_layers],
        q_norm: vec![Vec::new(); dims.total_layers],
        k_w: vec![Vec::new(); dims.total_layers],
        k_norm: vec![Vec::new(); dims.total_layers],
        v_w: vec![Vec::new(); dims.total_layers],
        o_w: vec![Vec::new(); dims.total_layers],
        gate_w: vec![Vec::new(); dims.total_layers],
        up_w: vec![Vec::new(); dims.total_layers],
        down_w: vec![Vec::new(); dims.total_layers],
        final_norm: gen_vec(dims.hidden, seed_base + 900, 0.1),
        dit_proj_w: gen_vec(dims.out_dim * dims.hidden, seed_base + 901, 0.08),
        dit_proj_b: gen_vec(dims.out_dim, seed_base + 902, 0.05),
    };

    for i in 0..dims.total_layers {
        let s = seed_base + (i as u64) * 30;
        let lp = format!("cpu.{tower}.layers.{i}");
        nw.input_norm[i] = gen_vec(dims.hidden, s, 0.1);
        nw.post_norm[i] = gen_vec(dims.hidden, s + 1, 0.1);
        writer.push_f32(format!("{lp}.input_layernorm.weight"), &[dims.hidden], &nw.input_norm[i]);
        writer.push_f32(format!("{lp}.post_attention_layernorm.weight"), &[dims.hidden], &nw.post_norm[i]);
        if i % 4 == 3 {
            nw.q_w[i] = gen_vec(attn_q_dim * dims.hidden, s + 2, 0.08);
            nw.q_norm[i] = gen_vec(dims.head_dim, s + 3, 0.1);
            nw.k_w[i] = gen_vec(kv_dim * dims.hidden, s + 4, 0.08);
            nw.k_norm[i] = gen_vec(dims.head_dim, s + 5, 0.1);
            nw.v_w[i] = gen_vec(kv_dim * dims.hidden, s + 6, 0.08);
            nw.o_w[i] = gen_vec(dims.hidden * attn_inner, s + 7, 0.08);
            writer.push_f32(format!("{lp}.self_attn.q_proj.weight"), &[attn_q_dim, dims.hidden], &nw.q_w[i]);
            writer.push_f32(format!("{lp}.self_attn.q_norm.weight"), &[dims.head_dim], &nw.q_norm[i]);
            writer.push_f32(format!("{lp}.self_attn.k_proj.weight"), &[kv_dim, dims.hidden], &nw.k_w[i]);
            writer.push_f32(format!("{lp}.self_attn.k_norm.weight"), &[dims.head_dim], &nw.k_norm[i]);
            writer.push_f32(format!("{lp}.self_attn.v_proj.weight"), &[kv_dim, dims.hidden], &nw.v_w[i]);
            writer.push_f32(format!("{lp}.self_attn.o_proj.weight"), &[dims.hidden, attn_inner], &nw.o_w[i]);
        } else {
            nw.qkv_w[i] = gen_vec(qkv_dim * dims.hidden, s + 2, 0.08);
            nw.conv_w[i] = gen_vec(qkv_dim * 4, s + 3, 0.2);
            nw.b_w[i] = gen_vec(dims.gdn_heads * dims.hidden, s + 4, 0.08);
            nw.a_w[i] = gen_vec(dims.gdn_heads * dims.hidden, s + 5, 0.08);
            nw.dt_bias[i] = gen_vec(dims.gdn_heads, s + 6, 0.2);
            nw.a_log[i] = gen_vec(dims.gdn_heads, s + 7, 0.5);
            nw.gdn_norm[i] = gen_vec(dims.gdn_head_dim, s + 8, 0.5)
                .into_iter()
                .map(|v| v + 0.5)
                .collect();
            nw.z_w[i] = gen_vec(gdn_inner * dims.hidden, s + 9, 0.08);
            nw.out_w[i] = gen_vec(dims.hidden * gdn_inner, s + 10, 0.08);
            writer.push_f32(format!("{lp}.linear_attn.in_proj_qkv.weight"), &[qkv_dim, dims.hidden], &nw.qkv_w[i]);
            writer.push_f32(format!("{lp}.linear_attn.conv1d.weight"), &[qkv_dim, 4], &nw.conv_w[i]);
            writer.push_f32(format!("{lp}.linear_attn.in_proj_b.weight"), &[dims.gdn_heads, dims.hidden], &nw.b_w[i]);
            writer.push_f32(format!("{lp}.linear_attn.in_proj_a.weight"), &[dims.gdn_heads, dims.hidden], &nw.a_w[i]);
            writer.push_f32(format!("{lp}.linear_attn.dt_bias"), &[dims.gdn_heads], &nw.dt_bias[i]);
            writer.push_f32(format!("{lp}.linear_attn.A_log"), &[dims.gdn_heads], &nw.a_log[i]);
            writer.push_f32(format!("{lp}.linear_attn.norm.weight"), &[dims.gdn_head_dim], &nw.gdn_norm[i]);
            writer.push_f32(format!("{lp}.linear_attn.in_proj_z.weight"), &[gdn_inner, dims.hidden], &nw.z_w[i]);
            writer.push_f32(format!("{lp}.linear_attn.out_proj.weight"), &[dims.hidden, gdn_inner], &nw.out_w[i]);
        }
        nw.gate_w[i] = gen_vec(dims.ffn * dims.hidden, s + 11, 0.08);
        nw.up_w[i] = gen_vec(dims.ffn * dims.hidden, s + 12, 0.08);
        nw.down_w[i] = gen_vec(dims.hidden * dims.ffn, s + 13, 0.08);
        writer.push_f32(format!("{lp}.mlp.gate_proj.weight"), &[dims.ffn, dims.hidden], &nw.gate_w[i]);
        writer.push_f32(format!("{lp}.mlp.up_proj.weight"), &[dims.ffn, dims.hidden], &nw.up_w[i]);
        writer.push_f32(format!("{lp}.mlp.down_proj.weight"), &[dims.hidden, dims.ffn], &nw.down_w[i]);
    }
    writer.push_f32(format!("cpu.{tower}.norm.weight"), &[dims.hidden], &nw.final_norm);
    writer.push_f32(format!("cpu.{tower}.dit_proj.weight"), &[dims.out_dim, dims.hidden], &nw.dit_proj_w);
    writer.push_f32(format!("cpu.{tower}.dit_proj.bias"), &[dims.out_dim], &nw.dit_proj_b);
    nw
}

fn naive_run_tower(
    nw: &NaiveTowerWeights,
    dims: &TextTowerDims,
    x_init: &[f32],
    seq_len: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut x = x_init.to_vec();
    let mut mid = Vec::new();
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());

    for i in 0..dims.total_layers {
        let y = naive_rmsnorm(&x, &nw.input_norm[i], 1e-6, true);
        let branch = if i % 4 == 3 {
            let (qh, kvh, hd, rp) = (dims.q_heads, dims.kv_heads, dims.head_dim, dims.rope_pairs);
            let qg = naive_matmul_nt(seq_len, qh * hd * 2, dims.hidden, &y, &nw.q_w[i], None);
            let k_raw = naive_matmul_nt(seq_len, kvh * hd, dims.hidden, &y, &nw.k_w[i], None);
            let v_raw = naive_matmul_nt(seq_len, kvh * hd, dims.hidden, &y, &nw.v_w[i], None);
            let rope = |row: &mut [f32], pos: usize| {
                for j in 0..rp {
                    let ang = (pos as f64) * 1e7_f64.powf(-(j as f64) / (rp as f64));
                    let (c, s) = (ang.cos() as f32, ang.sin() as f32);
                    let (l, r) = (row[j], row[rp + j]);
                    row[j] = l * c - r * s;
                    row[rp + j] = r * c + l * s;
                }
            };
            let mut q = vec![vec![vec![0.0f32; hd]; seq_len]; qh];
            let mut g = vec![vec![vec![0.0f32; hd]; seq_len]; qh];
            let mut k = vec![vec![vec![0.0f32; hd]; seq_len]; kvh];
            let mut v = vec![vec![vec![0.0f32; hd]; seq_len]; kvh];
            for t in 0..seq_len {
                for h in 0..qh {
                    let base = t * qh * hd * 2 + h * hd * 2;
                    let mut qn = naive_rmsnorm(&qg[base..base + hd], &nw.q_norm[i], 1e-6, true);
                    rope(&mut qn, t);
                    q[h][t] = qn;
                    g[h][t] = qg[base + hd..base + hd * 2].to_vec();
                }
                for kh in 0..kvh {
                    let base = t * kvh * hd + kh * hd;
                    let mut kn = naive_rmsnorm(&k_raw[base..base + hd], &nw.k_norm[i], 1e-6, true);
                    rope(&mut kn, t);
                    k[kh][t] = kn;
                    v[kh][t] = v_raw[base..base + hd].to_vec();
                }
            }
            let mut attn = vec![0.0f32; seq_len * qh * hd];
            let scale = (hd as f32).sqrt().recip();
            for h in 0..qh {
                let kh = h / (qh / kvh);
                for t in 0..seq_len {
                    let mut scores: Vec<f32> = (0..=t)
                        .map(|s| q[h][t].iter().zip(&k[kh][s]).map(|(&a, &b)| a * b).sum::<f32>() * scale)
                        .collect();
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f32 = scores.iter().map(|&s| (s - mx).exp()).sum();
                    for s in &mut scores {
                        *s = (*s - mx).exp() / sum;
                    }
                    for d in 0..hd {
                        let acc: f32 = (0..=t).map(|s| scores[s] * v[kh][s][d]).sum();
                        attn[t * qh * hd + h * hd + d] = acc * sigmoid(g[h][t][d]);
                    }
                }
            }
            naive_matmul_nt(seq_len, dims.hidden, qh * hd, &attn, &nw.o_w[i], None)
        } else {
            let (heads, d) = (dims.gdn_heads, dims.gdn_head_dim);
            let inner = heads * d;
            let qkv_dim = inner * 3;
            let raw = naive_matmul_nt(seq_len, qkv_dim, dims.hidden, &y, &nw.qkv_w[i], None);
            let mut mixed = vec![0.0f32; seq_len * qkv_dim];
            for t in 0..seq_len {
                for c in 0..qkv_dim {
                    let mut acc = 0.0f32;
                    for tap in 0..4 {
                        if t + tap >= 3 {
                            acc += raw[(t + tap - 3) * qkv_dim + c] * nw.conv_w[i][c * 4 + tap];
                        }
                    }
                    mixed[t * qkv_dim + c] = silu(acc);
                }
            }
            let bp = naive_matmul_nt(seq_len, heads, dims.hidden, &y, &nw.b_w[i], None);
            let ap = naive_matmul_nt(seq_len, heads, dims.hidden, &y, &nw.a_w[i], None);
            let mut out = vec![0.0f32; seq_len * inner];
            let scale = (d as f32).sqrt().recip();
            for h in 0..heads {
                let mut state = vec![0.0f32; d * d];
                for t in 0..seq_len {
                    let row = &mixed[t * qkv_dim..(t + 1) * qkv_dim];
                    let q_s = &row[h * d..(h + 1) * d];
                    let k_s = &row[inner + h * d..inner + (h + 1) * d];
                    let v_s = &row[inner * 2 + h * d..inner * 2 + (h + 1) * d];
                    let q_inv = q_s.iter().map(|&u| u * u).sum::<f32>().max(1e-4).sqrt().recip();
                    let k_inv = k_s.iter().map(|&u| u * u).sum::<f32>().max(1e-4).sqrt().recip();
                    let q: Vec<f32> = q_s.iter().map(|&u| u * q_inv).collect();
                    let k: Vec<f32> = k_s.iter().map(|&u| u * k_inv).collect();
                    let r = ap[t * heads + h] + nw.dt_bias[i][h];
                    let sp = r.max(0.0) + (-r.abs()).exp().ln_1p();
                    let decay = (sp * (-nw.a_log[i][h].exp())).clamp(-14.0, 0.0).exp();
                    let b = sigmoid(bp[t * heads + h]);
                    for s in &mut state {
                        *s *= decay;
                    }
                    let mut pred = vec![0.0f32; d];
                    for ii in 0..d {
                        for jj in 0..d {
                            pred[jj] += k[ii] * state[ii * d + jj];
                        }
                    }
                    for ii in 0..d {
                        for jj in 0..d {
                            state[ii * d + jj] += k[ii] * (b * (v_s[jj] - pred[jj]));
                        }
                    }
                    for jj in 0..d {
                        let o: f32 = (0..d).map(|ii| q[ii] * state[ii * d + jj]).sum();
                        out[t * inner + h * d + jj] = o * scale;
                    }
                }
            }
            let z = naive_matmul_nt(seq_len, inner, dims.hidden, &y, &nw.z_w[i], None);
            let mut gated = vec![0.0f32; seq_len * inner];
            for t in 0..seq_len {
                for h in 0..heads {
                    let base = t * inner + h * d;
                    let n_h = naive_rmsnorm(&out[base..base + d], &nw.gdn_norm[i], 1e-6, false);
                    for j in 0..d {
                        gated[base + j] = n_h[j] * silu(z[base + j]);
                    }
                }
            }
            naive_matmul_nt(seq_len, dims.hidden, inner, &gated, &nw.out_w[i], None)
        };
        for (xv, &bv) in x.iter_mut().zip(&branch) {
            *xv += bv;
        }
        let yn = naive_rmsnorm(&x, &nw.post_norm[i], 1e-6, true);
        let gate = naive_matmul_nt(seq_len, dims.ffn, dims.hidden, &yn, &nw.gate_w[i], None);
        let up = naive_matmul_nt(seq_len, dims.ffn, dims.hidden, &yn, &nw.up_w[i], None);
        let hidden: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
        let down = naive_matmul_nt(seq_len, dims.hidden, dims.ffn, &hidden, &nw.down_w[i], None);
        for (xv, &dv) in x.iter_mut().zip(&down) {
            *xv += dv;
        }
        if i + 1 == dims.split_layer {
            mid = x.clone();
        }
    }
    let nf = naive_rmsnorm(&x, &nw.final_norm, 1e-6, true);
    let final_out = naive_matmul_nt(seq_len, dims.out_dim, dims.hidden, &nf, &nw.dit_proj_w, Some(&nw.dit_proj_b));
    (mid, final_out)
}

#[test]
fn text_towers_match_naive_reference_and_zero_tail_pruning_is_exact() {
    let dims = TextTowerDims {
        hidden: 64,
        ffn: 96,
        out_dim: 128,
        total_layers: 8,
        split_layer: 4,
        gdn_heads: 2,
        gdn_head_dim: 32,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        rope_pairs: 4,
    };
    let tmp = TempDir::new("text_tower");
    let path = tmp.0.join("tower.qtts");
    let mut writer = QttsTestWriter::new();
    let nw_prompt = populate_tiny_tower(&mut writer, "prompt", &dims, 1000);
    let nw_lyrics = populate_tiny_tower(&mut writer, "lyrics", &dims, 2000);
    writer.write_to(&path);

    let store = open_store(&path, dims);
    validate_text_tower_tensors(store.container(), "prompt", &dims).unwrap();
    validate_text_tower_tensors(store.container(), "lyrics", &dims).unwrap();
    let health = Arc::new(AccelBackendHealth::new());
    let cancel = CancelToken::new();
    let params = AccelRunParams::new(1, AccelPerfHint::Balanced);

    for (s0, s1, nw, seed) in [
        ("prompt0", "prompt1", &nw_prompt, 3000u64),
        ("lyrics0", "lyrics1", &nw_lyrics, 4000u64),
    ] {
        let sg0 = store.open_subgraph(s0, Arc::clone(&health)).unwrap();
        let sg1 = store.open_subgraph(s1, Arc::clone(&health)).unwrap();

        let active_len = 5usize;
        let full_len = 12usize;
        let x_active = gen_vec(active_len * dims.hidden, seed, 0.4);
        let (ref_mid, ref_final) = naive_run_tower(nw, &dims, &x_active, active_len);

        // Run active_len directly
        let mut mid_a = vec![0.0f32; active_len * dims.hidden];
        let mut fin_a = vec![0.0f32; active_len * dims.out_dim];
        sg0.run_guarded(
            s0,
            &[TensorIn::new(c"x", &x_active, 2, [active_len as u32, dims.hidden as u32, 0, 0])],
            &mut [TensorOut::new(c"y", &mut mid_a, 2, [active_len as u32, dims.hidden as u32, 0, 0])],
            &params,
            &cancel,
        )
        .unwrap();
        sg1.run_guarded(
            s1,
            &[TensorIn::new(c"x", &mid_a, 2, [active_len as u32, dims.hidden as u32, 0, 0])],
            &mut [TensorOut::new(c"y", &mut fin_a, 2, [active_len as u32, dims.out_dim as u32, 0, 0])],
            &params,
            &cancel,
        )
        .unwrap();
        assert!(max_abs_diff(&mid_a, &ref_mid) < 1e-4, "{s0} diff={}", max_abs_diff(&mid_a, &ref_mid));
        assert!(max_abs_diff(&fin_a, &ref_final) < 1e-4, "{s1} diff={}", max_abs_diff(&fin_a, &ref_final));

        // Full-sequence execution evaluates every row `0..full_len` identically to the causal
        // prefix (no heuristic zero-row pruning).
        let mut x_pad = vec![0.0f32; full_len * dims.hidden];
        x_pad[..x_active.len()].copy_from_slice(&x_active);
        let (ref_mid_full, ref_final_full) = naive_run_tower(nw, &dims, &x_pad, full_len);

        let mut mid_p = vec![0.0f32; full_len * dims.hidden];
        let mut fin_p = vec![0.0f32; full_len * dims.out_dim];
        sg0.run_guarded(
            s0,
            &[TensorIn::new(c"x", &x_pad, 2, [full_len as u32, dims.hidden as u32, 0, 0])],
            &mut [TensorOut::new(c"y", &mut mid_p, 2, [full_len as u32, dims.hidden as u32, 0, 0])],
            &params,
            &cancel,
        )
        .unwrap();
        sg1.run_guarded(
            s1,
            &[TensorIn::new(c"x", &mid_p, 2, [full_len as u32, dims.hidden as u32, 0, 0])],
            &mut [TensorOut::new(c"y", &mut fin_p, 2, [full_len as u32, dims.out_dim as u32, 0, 0])],
            &params,
            &cancel,
        )
        .unwrap();
        assert!(max_abs_diff(&mid_p, &ref_mid_full) < 1e-4);
        assert!(max_abs_diff(&fin_p, &ref_final_full) < 1e-4);
        assert!(max_abs_diff(&mid_p[..mid_a.len()], &mid_a) < 1e-5);
        assert!(max_abs_diff(&fin_p[..fin_a.len()], &fin_a) < 1e-5);

        // Dropping shards invokes advise_dontneed_prefix cleanly.
        drop(sg0);
        drop(sg1);
    }

    assert_eq!(advise_dontneed_prefix(store.container(), "nonexistent."), 0);
}

#[test]
fn validate_cpu_stages_accepts_sparse_full_schema_and_rejects_missing_tensor() {
    let tmp = TempDir::new("schema");
    let good = tmp.0.join("cpu_stages.qtts");
    write_sparse_full_cpu_stages_qtts(&good);
    let container =
        QttsContainer::open(&ModelSource::FilePath(good.to_str().unwrap().to_string())).unwrap();
    validate_cpu_stages_container(&container).expect("full sparse schema must pass");

    let bad = tmp.0.join("bad.qtts");
    let mut w = QttsTestWriter::new();
    w.push_sparse_f16("cpu.write.projection.weight", &[LM_WIDTH, LM_WIDTH]);
    w.write_to(&bad);
    let bad_c =
        QttsContainer::open(&ModelSource::FilePath(bad.to_str().unwrap().to_string())).unwrap();
    assert!(validate_cpu_stages_container(&bad_c).is_err());
}

#[test]
fn p1_1_schema_q4_ignores_extra_huge_tensor_and_keeps_text_heap_ephemeral() {
    let tmp = TempDir::new("q4_schema_guard");
    let path = tmp.0.join("cpu_stages.qtts");
    let mut w = QttsTestWriter::new();
    // Real small write Q4 matrix (allowed resident helper)
    let small_w = gen_vec(LM_WIDTH * LM_WIDTH, 90, 0.02);
    w.push_q4("cpu.write.projection.weight", LM_WIDTH, LM_WIDTH, &small_w);
    w.push_f32("cpu.write.scale", &[LM_WIDTH], &vec![1.0; LM_WIDTH]);
    // Undeclared adversarial huge Q4 tensor [1, 16_777_216] (sparse, 0 disk blocks)
    w.push_sparse_q4("evil.undeclared.huge.weight", 1, 16_777_216);
    // Schema-exceeding Q4 tensor k > MAX_Q4_K (sparse)
    w.push_sparse_q4("cpu.front.proj_in.weight", 64, MAX_Q4_K + 32);
    w.write_to(&path);

    let container = Arc::new(
        QttsContainer::open(&ModelSource::FilePath(path.to_str().unwrap().to_string())).unwrap(),
    );
    // Schema-driven repack over helper_linear_specs rejects k > MAX_Q4_K without OOM/panic.
    let bad_spec = [super::weights::LinearSpec {
        prefix: "cpu.front.proj_in".to_string(),
        out_dim: 64,
        in_dim: MAX_Q4_K + 32,
        allow_bias: true,
    }];
    assert!(
        build_q4_cache_for_specs(
            &container,
            voice_hal::topology::IsaTier::Scalar,
            &bad_spec,
            MAX_RESIDENT_Q4_REPACK_BYTES,
        )
        .is_err()
    );

    // Passing only the valid write spec MUST completely ignore the undeclared [1, 16_777_216] tensor.
    let write_only: Vec<_> = helper_linear_specs()
        .into_iter()
        .filter(|s| s.prefix == "cpu.write.projection")
        .collect();
    let store = CpuStagesStore::from_validated_container(
        path,
        Arc::clone(&container),
        TextTowerDims::PROD,
        &write_only,
    )
    .expect("undeclared huge Q4 tensor must be ignored without OOM/panic");
    let cache = store.resident_q4_cache().expect("write Q4 cached");
    assert_eq!(cache.tensor_count(), 1);
    assert!(cache.contains("cpu.write.projection.weight"));
    assert!(!cache.contains("evil.undeclared.huge.weight"));

    // Byte cap enforcement rejects before allocating RepackedQ4Matrix.
    assert!(
        build_q4_cache_for_specs(&container, voice_hal::topology::IsaTier::Scalar, &write_only, 64)
            .is_err()
    );

    // Verify Text Tower Q4 tensors are NOT kept resident in CpuStagesStore.
    let dims = TextTowerDims {
        hidden: 32,
        ffn: 32,
        out_dim: 32,
        total_layers: 4,
        split_layer: 2,
        gdn_heads: 1,
        gdn_head_dim: 32,
        q_heads: 1,
        kv_heads: 1,
        head_dim: 32,
        rope_pairs: 4,
    };
    let tpath = tmp.0.join("tower_q4.qtts");
    let mut tw = QttsTestWriter::new();
    let qkv_dim = 96;
    for i in 0..dims.total_layers {
        let lp = format!("cpu.prompt.layers.{i}");
        tw.push_f32(format!("{lp}.input_layernorm.weight"), &[32], &[0.0; 32]);
        tw.push_f32(format!("{lp}.post_attention_layernorm.weight"), &[32], &[0.0; 32]);
        if i % 4 == 3 {
            tw.push_q4(format!("{lp}.self_attn.q_proj.weight"), 64, 32, &gen_vec(64 * 32, 1, 0.1));
            tw.push_f32(format!("{lp}.self_attn.q_norm.weight"), &[32], &[0.0; 32]);
            tw.push_q4(format!("{lp}.self_attn.k_proj.weight"), 32, 32, &gen_vec(32 * 32, 2, 0.1));
            tw.push_f32(format!("{lp}.self_attn.k_norm.weight"), &[32], &[0.0; 32]);
            tw.push_q4(format!("{lp}.self_attn.v_proj.weight"), 32, 32, &gen_vec(32 * 32, 3, 0.1));
            tw.push_q4(format!("{lp}.self_attn.o_proj.weight"), 32, 32, &gen_vec(32 * 32, 4, 0.1));
        } else {
            tw.push_q4(format!("{lp}.linear_attn.in_proj_qkv.weight"), qkv_dim, 32, &gen_vec(qkv_dim * 32, 5, 0.1));
            tw.push_f32(format!("{lp}.linear_attn.conv1d.weight"), &[qkv_dim, 4], &vec![0.1; qkv_dim * 4]);
            tw.push_q4(format!("{lp}.linear_attn.in_proj_b.weight"), 1, 32, &gen_vec(32, 6, 0.1));
            tw.push_q4(format!("{lp}.linear_attn.in_proj_a.weight"), 1, 32, &gen_vec(32, 7, 0.1));
            tw.push_f32(format!("{lp}.linear_attn.dt_bias"), &[1], &[0.0]);
            tw.push_f32(format!("{lp}.linear_attn.A_log"), &[1], &[0.0]);
            tw.push_f32(format!("{lp}.linear_attn.norm.weight"), &[32], &[1.0; 32]);
            tw.push_q4(format!("{lp}.linear_attn.in_proj_z.weight"), 32, 32, &gen_vec(32 * 32, 8, 0.1));
            tw.push_q4(format!("{lp}.linear_attn.out_proj.weight"), 32, 32, &gen_vec(32 * 32, 9, 0.1));
        }
        tw.push_q4(format!("{lp}.mlp.gate_proj.weight"), 32, 32, &gen_vec(32 * 32, 10, 0.1));
        tw.push_q4(format!("{lp}.mlp.up_proj.weight"), 32, 32, &gen_vec(32 * 32, 11, 0.1));
        tw.push_q4(format!("{lp}.mlp.down_proj.weight"), 32, 32, &gen_vec(32 * 32, 12, 0.1));
    }
    tw.push_f32("cpu.prompt.norm.weight", &[32], &[0.0; 32]);
    tw.push_q4("cpu.prompt.dit_proj.weight", 32, 32, &gen_vec(32 * 32, 13, 0.1));
    tw.write_to(&tpath);

    let tc = Arc::new(
        QttsContainer::open(&ModelSource::FilePath(tpath.to_str().unwrap().to_string())).unwrap(),
    );
    // Resident specs = empty (only helpers allowed resident).
    let tstore = Arc::new(
        CpuStagesStore::from_validated_container(tpath, tc, dims, &[]).unwrap(),
    );
    assert!(
        tstore.resident_q4_cache().is_none(),
        "text tower Q4 tensors must NOT remain resident in CpuStagesStore"
    );
    // Ephemeral open & run works, then drops cleanly freeing heap.
    let health = Arc::new(AccelBackendHealth::new());
    let sg0 = tstore.open_subgraph("prompt0", Arc::clone(&health)).unwrap();
    let sg1 = tstore.open_subgraph("prompt1", health).unwrap();
    let x = gen_vec(3 * 32, 77, 0.3);
    let mut mid = vec![0.0f32; 3 * 32];
    let mut fin = vec![0.0f32; 3 * 32];
    let params = AccelRunParams::new(1, AccelPerfHint::Balanced);
    let cancel = CancelToken::new();
    sg0.run_guarded(
        "p0",
        &[TensorIn::new(c"x", &x, 2, [3, 32, 0, 0])],
        &mut [TensorOut::new(c"y", &mut mid, 2, [3, 32, 0, 0])],
        &params,
        &cancel,
    )
    .unwrap();
    sg1.run_guarded(
        "p1",
        &[TensorIn::new(c"x", &mid, 2, [3, 32, 0, 0])],
        &mut [TensorOut::new(c"y", &mut fin, 2, [3, 32, 0, 0])],
        &params,
        &cancel,
    )
    .unwrap();
    drop(sg0);
    drop(sg1);
    assert!(tstore.resident_q4_cache().is_none());
    let _ = text_tower_linear_specs("prompt", 0..2, false, &dims);
}

#[test]
fn p1_2_q4_rejects_extreme_subnormal_and_non_finite_activations_without_panic() {
    let tmp = TempDir::new("q4_act_guard");
    let path = tmp.0.join("write_q4.qtts");
    let mut w = QttsTestWriter::new();
    w.push_q4("cpu.write.projection.weight", LM_WIDTH, LM_WIDTH, &gen_vec(LM_WIDTH * LM_WIDTH, 1, 0.01));
    w.push_f32("cpu.write.scale", &[LM_WIDTH], &vec![1.0; LM_WIDTH]);
    w.write_to(&path);

    let store = open_store(&path, TextTowerDims::PROD);
    let health = Arc::new(AccelBackendHealth::new());
    let sg = store.open_subgraph("write", health).unwrap();
    let params = AccelRunParams::new(1, AccelPerfHint::Balanced);

    let mut cases: Vec<(&str, Vec<f32>)> = Vec::new();
    let mut extreme = vec![0.0f32; LM_WIDTH];
    extreme[0] = f32::MAX;
    extreme[1] = -f32::MAX;
    cases.push(("max_range", extreme));

    let mut subnormal = vec![0.0f32; LM_WIDTH];
    subnormal[0] = f32::from_bits(1);
    cases.push(("subnormal", subnormal));

    let mut nan_row = vec![0.0f32; LM_WIDTH];
    nan_row[3] = f32::NAN;
    cases.push(("nan", nan_row));

    let mut huge_row = vec![0.0f32; LM_WIDTH];
    huge_row[5] = 1e20;
    cases.push(("over_safe_abs", huge_row));

    for (label, x) in cases {
        let mut y = vec![0.0f32; LM_WIDTH];
        let res = sg.run_guarded(
            label,
            &[TensorIn::new(c"x", &x, 2, [1, LM_WIDTH as u32, 0, 0])],
            &mut [TensorOut::new(c"y", &mut y, 2, [1, LM_WIDTH as u32, 0, 0])],
            &params,
            &CancelToken::new(),
        );
        assert!(res.is_err(), "case `{label}` must return Err instead of panicking");
        // Reset health poison for the next independent case.
        let sg2 = store
            .open_subgraph("write", Arc::new(AccelBackendHealth::new()))
            .unwrap();
        let res2 = sg2.run_guarded(
            label,
            &[TensorIn::new(c"x", &x, 2, [1, LM_WIDTH as u32, 0, 0])],
            &mut [TensorOut::new(c"y", &mut y, 2, [1, LM_WIDTH as u32, 0, 0])],
            &params,
            &CancelToken::new(),
        );
        assert!(res2.is_err(), "fresh health case `{label}` must return Err");
    }

    // Exact all-zero row MUST remain valid.
    let zeros = vec![0.0f32; LM_WIDTH];
    let mut y0 = vec![1.0f32; LM_WIDTH];
    store
        .open_subgraph("write", Arc::new(AccelBackendHealth::new()))
        .unwrap()
        .run_guarded(
            "zeros",
            &[TensorIn::new(c"x", &zeros, 2, [1, LM_WIDTH as u32, 0, 0])],
            &mut [TensorOut::new(c"y", &mut y0, 2, [1, LM_WIDTH as u32, 0, 0])],
            &params,
            &CancelToken::new(),
        )
        .unwrap();
    assert!(y0.iter().all(|&v| v == 0.0));

    // Abnormal `norm -> Q4` intermediate activation in `tail` (huge final_norm weight) returns Err.
    let tail_path = tmp.0.join("tail_bad_norm.qtts");
    let mut tw = QttsTestWriter::new();
    tw.push_f32("cpu.tail.final_norm.weight", &[DIT_HIDDEN_DIM], &vec![1e25f32; DIT_HIDDEN_DIM]);
    tw.push_q4("cpu.tail.proj_out.weight", DIT_HIDDEN_DIM, DIT_HIDDEN_DIM, &gen_vec(DIT_HIDDEN_DIM * DIT_HIDDEN_DIM, 2, 0.01));
    tw.push_f32("cpu.tail.flow_head.weight", &[LATENT_DIM, DIT_HIDDEN_DIM], &gen_vec(LATENT_DIM * DIT_HIDDEN_DIM, 3, 0.01));
    tw.write_to(&tail_path);
    let tail_store = open_store(&tail_path, TextTowerDims::PROD);
    let tail_sg = tail_store
        .open_subgraph("tail", Arc::new(AccelBackendHealth::new()))
        .unwrap();
    let tx = vec![1.0f32; DIT_HIDDEN_DIM];
    let tvm = vec![1.0f32];
    let mut ty = vec![0.0f32; LATENT_DIM];
    assert!(
        tail_sg
            .run_guarded(
                "tail_norm_overflow",
                &[
                    TensorIn::new(c"x", &tx, 2, [1, DIT_HIDDEN_DIM as u32, 0, 0]),
                    TensorIn::new(c"valid_mask", &tvm, 2, [1, 1, 0, 0]),
                ],
                &mut [TensorOut::new(c"y", &mut ty, 2, [1, LATENT_DIM as u32, 0, 0])],
                &params,
                &CancelToken::new(),
            )
            .is_err(),
        "abnormal norm -> Q4 intermediate activation must return Err instead of panicking"
    );
}

#[test]
fn p2_1_fingerprint_header_and_metadata_checked() {
    let tmp = TempDir::new("fp_check");
    let ok_path = tmp.0.join("ok.qtts");
    let aa_hex = "aa".repeat(16);
    write_sparse_full_cpu_stages_qtts_with_fp(&ok_path, [0xAA; 16], Some(&aa_hex));
    let c_ok = QttsContainer::open(&ModelSource::FilePath(ok_path.to_str().unwrap().to_string())).unwrap();
    assert!(validate_cpu_stages_fingerprint(&c_ok, Some([0xAA; 16])).is_ok());
    assert!(validate_cpu_stages_fingerprint(&c_ok, Some([0x5A; 16])).is_err());

    let bad_meta_path = tmp.0.join("bad_meta.qtts");
    let bb_hex = "bb".repeat(16);
    write_sparse_full_cpu_stages_qtts_with_fp(&bad_meta_path, [0xAA; 16], Some(&bb_hex));
    let c_bad = QttsContainer::open(&ModelSource::FilePath(bad_meta_path.to_str().unwrap().to_string())).unwrap();
    assert!(validate_cpu_stages_fingerprint(&c_bad, Some([0xAA; 16])).is_err());
}

#[test]
fn p2_2_rejects_front_step_target_proj_bias() {
    let tmp = TempDir::new("step_bias");
    let path = tmp.0.join("bad_step.qtts");
    let mut w = QttsTestWriter::new();
    w.push_sparse_f16("cpu.write.projection.weight", &[LM_WIDTH, LM_WIDTH]);
    w.push_f32("cpu.write.scale", &[LM_WIDTH], &vec![1.0; LM_WIDTH]);
    w.push_sparse_f16("cpu.front.src_proj.weight", &[DIT_HIDDEN_DIM, LATENT_DIM]);
    w.push_sparse_f16("cpu.front.proj_in.weight", &[DIT_HIDDEN_DIM, FRONT_AUDIO_IN_DIM]);
    w.push_sparse_f16("cpu.front.music_proj.weight", &[DIT_HIDDEN_DIM, MUSIC_EMB_DIM]);
    w.push_sparse_f16("cpu.front.step_target_proj.weight", &[DIT_HIDDEN_DIM, LATENT_DIM]);
    w.push_f32("cpu.front.step_target_proj.bias", &[DIT_HIDDEN_DIM], &vec![0.1; DIT_HIDDEN_DIM]);
    w.push_sparse_f16("cpu.front.t_embed.mlp.0.weight", &[DIT_HIDDEN_DIM, FRONT_TIME_DIM]);
    w.push_sparse_f16("cpu.front.t_embed.mlp.2.weight", &[DIT_HIDDEN_DIM, DIT_HIDDEN_DIM]);
    w.push_f32("cpu.tail.final_norm.weight", &[DIT_HIDDEN_DIM], &vec![0.0; DIT_HIDDEN_DIM]);
    w.push_sparse_f16("cpu.tail.proj_out.weight", &[DIT_HIDDEN_DIM, DIT_HIDDEN_DIM]);
    w.push_sparse_f16("cpu.tail.flow_head.weight", &[LATENT_DIM, DIT_HIDDEN_DIM]);
    w.write_to(&path);

    let c = QttsContainer::open(&ModelSource::FilePath(path.to_str().unwrap().to_string())).unwrap();
    assert!(
        validate_cpu_stages_container(&c).is_err(),
        "step_target_proj.bias must be rejected by validator"
    );
    let store = open_store(&path, TextTowerDims::PROD);
    let sg = store.open_subgraph("front_step", Arc::new(AccelBackendHealth::new())).unwrap();
    let x = vec![0.1f32; 4 * LATENT_DIM];
    let mut y = vec![0.0f32; 3 * DIT_HIDDEN_DIM];
    assert!(sg
        .run_guarded(
            "fs",
            &[TensorIn::new(c"x", &x, 2, [4, LATENT_DIM as u32, 0, 0])],
            &mut [TensorOut::new(c"y", &mut y, 2, [3, DIT_HIDDEN_DIM as u32, 0, 0])],
            &AccelRunParams::new(1, AccelPerfHint::Balanced),
            &CancelToken::new(),
        )
        .is_err());
}

/// Independent `chunk_size = 64` WY Gated DeltaNet reference matching `tower.py:305-365`.
fn wy_chunk64_gdn_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    b: &[f32],
    rate: &[f32],
    seq_len: usize,
    d: usize,
) -> Vec<f32> {
    const CS: usize = 64;
    let clamped_exp = |x: f32| x.clamp(-14.0, 0.0).exp();
    let mut state = vec![0.0f32; d * d];
    let mut out = vec![0.0f32; seq_len * d];
    let scale = (d as f32).sqrt().recip();

    let mut start = 0usize;
    while start < seq_len {
        let m = (seq_len - start).min(CS);
        let mut prefix = vec![0.0f32; m];
        let mut acc = 0.0f32;
        for t in 0..m {
            acc += rate[start + t];
            prefix[t] = acc;
        }
        let damping: Vec<f32> = prefix.iter().map(|&p| clamped_exp(p)).collect();
        let mut weights = vec![0.0f32; m * m];
        let mut coeff = vec![0.0f32; m * m];
        for r in 0..m {
            for c in 0..=r {
                let gap = clamped_exp(prefix[r] - prefix[c]);
                weights[r * m + c] = gap;
                if c < r {
                    let mut kk = 0.0f32;
                    for idx in 0..d {
                        kk += k[(start + r) * d + idx] * k[(start + c) * d + idx];
                    }
                    coeff[r * m + c] = -kk * gap * b[start + r];
                }
            }
        }
        // Binary-doubling triangular inverse expansion matching tower.py:328-341.
        let mut inv = vec![0.0f32; m * m];
        for r in 0..m {
            inv[r * m + r] = 1.0;
            for c in 0..r {
                if r / 2 == c / 2 {
                    inv[r * m + c] = coeff[r * m + c];
                }
            }
        }
        let bit_len = usize::BITS - (m.saturating_sub(1)).leading_zeros();
        for level in 1..bit_len {
            let half = 1usize << level;
            let mut cross = vec![0.0f32; m * m];
            for r in 0..m {
                for c in 0..r {
                    if (r / (2 * half) == c / (2 * half)) && (r / half > c / half) {
                        cross[r * m + c] = coeff[r * m + c];
                    }
                }
            }
            let mut tmp = vec![0.0f32; m * m];
            for r in 0..m {
                for c in 0..m {
                    let mut s = 0.0f32;
                    for t in 0..m {
                        s += inv[r * m + t] * cross[t * m + c];
                    }
                    tmp[r * m + c] = s;
                }
            }
            for r in 0..m {
                for c in 0..m {
                    let mut s = 0.0f32;
                    for t in 0..m {
                        s += tmp[r * m + t] * inv[t * m + c];
                    }
                    inv[r * m + c] += s;
                }
            }
        }
        // rhs = b * (v - damping * (k @ state))
        let mut rhs = vec![0.0f32; m * d];
        for r in 0..m {
            let br = b[start + r];
            let dr = damping[r];
            for j in 0..d {
                let mut ks = 0.0f32;
                for i in 0..d {
                    ks += k[(start + r) * d + i] * state[i * d + j];
                }
                rhs[r * d + j] = br * (v[(start + r) * d + j] - dr * ks);
            }
        }
        // updates = inv @ rhs
        let mut updates = vec![0.0f32; m * d];
        for r in 0..m {
            for j in 0..d {
                let mut s = 0.0f32;
                for c in 0..m {
                    s += inv[r * m + c] * rhs[c * d + j];
                }
                updates[r * d + j] = s;
            }
        }
        // out = (damping * (q @ state) + (q @ k^T * weights) @ updates) * scale
        for r in 0..m {
            let dr = damping[r];
            for j in 0..d {
                let mut qs = 0.0f32;
                for i in 0..d {
                    qs += q[(start + r) * d + i] * state[i * d + j];
                }
                let mut att_u = 0.0f32;
                for c in 0..=r {
                    let mut qk = 0.0f32;
                    for i in 0..d {
                        qk += q[(start + r) * d + i] * k[(start + c) * d + i];
                    }
                    att_u += (qk * weights[r * m + c]) * updates[c * d + j];
                }
                out[(start + r) * d + j] = (dr * qs + att_u) * scale;
            }
        }
        // state = state * damping[m-1] + (k^T * weights[m-1, :]) @ updates
        let d_last = damping[m - 1];
        for i in 0..d {
            for j in 0..d {
                let mut add = 0.0f32;
                for c in 0..m {
                    add += (k[(start + c) * d + i] * weights[(m - 1) * m + c]) * updates[c * d + j];
                }
                state[i * d + j] = state[i * d + j] * d_last + add;
            }
        }
        start += m;
    }
    out
}

/// Independent exact FP32 Gated DeltaNet reference (no chunking, no `-14` clamp on gap).
fn exact_fp32_gdn_ref(
    q_raw: &[f32],
    k_raw: &[f32],
    v: &[f32],
    decays: &[f32],
    betas: &[f32],
    seq_len: usize,
    d: usize,
) -> Vec<f32> {
    let scale = (d as f64).sqrt().recip();
    let mut state = vec![0.0f64; d * d];
    let mut out = vec![0.0f32; seq_len * d];
    for t in 0..seq_len {
        let qi = q_raw[t * d..(t + 1) * d]
            .iter()
            .map(|&u| (u as f64) * (u as f64))
            .sum::<f64>()
            .max(1e-4)
            .sqrt()
            .recip();
        let ki = k_raw[t * d..(t + 1) * d]
            .iter()
            .map(|&u| (u as f64) * (u as f64))
            .sum::<f64>()
            .max(1e-4)
            .sqrt()
            .recip();
        let dec = decays[t] as f64;
        let bt = betas[t] as f64;
        let mut pred = vec![0.0f64; d];
        for i in 0..d {
            let k_val = (k_raw[t * d + i] as f64) * ki;
            for j in 0..d {
                let s = state[i * d + j] * dec;
                state[i * d + j] = s;
                pred[j] += k_val * s;
            }
        }
        for i in 0..d {
            let k_val = (k_raw[t * d + i] as f64) * ki;
            for j in 0..d {
                state[i * d + j] += k_val * (bt * ((v[t * d + j] as f64) - pred[j]));
            }
        }
        for j in 0..d {
            let o: f64 = (0..d)
                .map(|i| (q_raw[t * d + i] as f64) * qi * state[i * d + j])
                .sum();
            out[t * d + j] = (o * scale) as f32;
        }
    }
    out
}

#[test]
fn p2_3_production_gdn_matches_exact_fp32_and_wy_chunk64_stress_vector() {
    let d = 16usize;
    for (label, seq_len, rate_bias) in [
        ("n63_normal", 63usize, -0.25f32),
        ("n64_normal", 64usize, -0.25f32),
        ("n65_normal", 65usize, -0.25f32),
        ("n65_strong_decay", 65usize, -8.0f32),
    ] {
        let q_raw = gen_vec(seq_len * d, 501, 0.5);
        let k_raw = gen_vec(seq_len * d, 502, 0.5);
        let v = gen_vec(seq_len * d, 503, 0.5);
        let b: Vec<f32> = gen_vec(seq_len, 504, 1.0)
            .into_iter()
            .map(|u| 1.0 / (1.0 + (-u).exp()))
            .collect();
        let rate: Vec<f32> = (0..seq_len)
            .map(|t| (rate_bias + 0.05 * ((t % 5) as f32)).min(-0.01))
            .collect();
        let decays: Vec<f32> = rate.iter().map(|&r| r.clamp(-14.0, 0.0).exp()).collect();

        // Call the ACTUAL production GDN recurrence function directly.
        let mut prod_out = vec![0.0f32; seq_len * d];
        run_gdn_recurrence_head(&q_raw, &k_raw, &v, &decays, &b, seq_len, d, &mut prod_out);

        // (a) Parity against independent exact FP64/FP32 recurrence (< 1e-6).
        let exact_ref = exact_fp32_gdn_ref(&q_raw, &k_raw, &v, &decays, &b, seq_len, d);
        let exact_diff = max_abs_diff(&prod_out, &exact_ref);
        assert!(
            exact_diff < 1e-6,
            "production GDN vs exact FP32 failed for {label}: max_abs_diff={exact_diff:e}"
        );

        // (b) Parity against tower.py:319-328 chunk_size=64 FP16-clamped WY reference.
        let mut q_norm = vec![0.0f32; seq_len * d];
        let mut k_norm = vec![0.0f32; seq_len * d];
        for t in 0..seq_len {
            let qi = q_raw[t * d..(t + 1) * d].iter().map(|&u| u * u).sum::<f32>().max(1e-4).sqrt().recip();
            let ki = k_raw[t * d..(t + 1) * d].iter().map(|&u| u * u).sum::<f32>().max(1e-4).sqrt().recip();
            for j in 0..d {
                q_norm[t * d + j] = q_raw[t * d + j] * qi;
                k_norm[t * d + j] = k_raw[t * d + j] * ki;
            }
        }
        let wy_out = wy_chunk64_gdn_ref(&q_norm, &k_norm, &v, &b, &rate, seq_len, d);
        let wy_diff = max_abs_diff(&prod_out, &wy_out);
        assert!(
            wy_diff < 2e-5,
            "production GDN vs WY chunk64 failed for {label}: max_abs_diff={wy_diff:e}"
        );
    }

    // Astra's exact WY `-14` clamp floor stress vector:
    // n=64, d=128, q=k=e1, b=0.5, rate=-8.0, v[0..62]=20*e1, v[62..64]=0.
    let (sn, sd) = (64usize, 128usize);
    let mut sq = vec![0.0f32; sn * sd];
    let mut sk = vec![0.0f32; sn * sd];
    let mut sv = vec![0.0f32; sn * sd];
    for t in 0..sn {
        sq[t * sd] = 1.0;
        sk[t * sd] = 1.0;
        if t < 62 {
            sv[t * sd] = 20.0;
        }
    }
    let sb = vec![0.5f32; sn];
    let srate = vec![-8.0f32; sn];
    let sdecays: Vec<f32> = srate.iter().map(|&r| r.clamp(-14.0, 0.0).exp()).collect();

    let mut prod_stress = vec![0.0f32; sn * sd];
    run_gdn_recurrence_head(&sq, &sk, &sv, &sdecays, &sb, sn, sd, &mut prod_stress);
    let exact_stress = exact_fp32_gdn_ref(&sq, &sk, &sv, &sdecays, &sb, sn, sd);
    let wy_stress = wy_chunk64_gdn_ref(&sq, &sk, &sv, &sb, &srate, sn, sd);

    let stress_exact_diff = max_abs_diff(&prod_stress, &exact_stress);
    let stress_wy_diff = max_abs_diff(&prod_stress, &wy_stress);
    assert!(
        stress_exact_diff < 1e-6,
        "stress vector vs exact FP32 failed: {stress_exact_diff:e}"
    );
    assert!(
        stress_wy_diff < 3e-5,
        "stress vector vs WY -14 clamp floor exceeded bound 3e-5: {stress_wy_diff:e}"
    );

    // Quantify post-`linear_attn.norm` (plus=false, eps=1e-6) divergence on the stress vector:
    // on zero-value tail rows `v[62..64]=0`, RMSNorm divides by `sqrt(eps)=1e-3`, amplifying the
    // known WY `-14` clamp floor `2.27e-5` by ~1000x to `~2.27e-2`.
    let norm_w = vec![1.0f32; sd];
    let prod_norm = naive_rmsnorm(&prod_stress, &norm_w, 1e-6, false);
    let wy_norm = naive_rmsnorm(&wy_stress, &norm_w, 1e-6, false);
    let norm_diff = max_abs_diff(&prod_norm, &wy_norm);
    assert!(
        norm_diff < 2.5e-2,
        "stress vector post-norm diff unexpectedly large: {norm_diff:e} (raw wy_diff={stress_wy_diff:e})"
    );

    // Verify softplus matches tower.py:281 verbatim at extreme values.
    for x in [-30.0f32, -14.0, -5.0, 0.0, 5.0, 20.0] {
        let tower_py = x.max(0.0) + (1.0 + (-x.abs()).max(-14.0).exp()).ln();
        assert_eq!(softplus_f32(x), tower_py);
    }
}

#[test]
fn p2_3_last_zero_token_and_all_zero_seq_with_nonzero_dit_proj_bias_match_reference() {
    let dims = TextTowerDims {
        hidden: 64,
        ffn: 96,
        out_dim: 128,
        total_layers: 8,
        split_layer: 4,
        gdn_heads: 2,
        gdn_head_dim: 32,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        rope_pairs: 4,
    };
    let tmp = TempDir::new("zero_tokens_bias");
    let path = tmp.0.join("zero_bias.qtts");
    let mut w2 = QttsTestWriter::new();
    let mut nw2 = populate_tiny_tower(&mut w2, "prompt", &dims, 7000);
    // Prominent non-zero dit_proj.bias exposes any mistaken zero-row pruning.
    nw2.dit_proj_b
        .iter_mut()
        .enumerate()
        .for_each(|(i, b)| *b = 0.5 + (i as f32) * 0.01);
    w2.tensors.retain(|t| t.name != "cpu.prompt.dit_proj.bias");
    w2.push_f32("cpu.prompt.dit_proj.bias", &[dims.out_dim], &nw2.dit_proj_b);
    w2.write_to(&path);

    let store = open_store(&path, dims);
    let health = Arc::new(AccelBackendHealth::new());
    let sg0 = store.open_subgraph("prompt0", Arc::clone(&health)).unwrap();
    let sg1 = store.open_subgraph("prompt1", health).unwrap();
    let params = AccelRunParams::new(1, AccelPerfHint::Balanced);
    let cancel = CancelToken::new();

    // Case 1: interior zero row (row 2) AND last valid token strictly all-zero (row 5).
    let seq_len = 6usize;
    let mut x = vec![0.0f32; seq_len * dims.hidden];
    let r01 = gen_vec(2 * dims.hidden, 8100, 0.4);
    let r34 = gen_vec(2 * dims.hidden, 8101, 0.4);
    x[..2 * dims.hidden].copy_from_slice(&r01);
    x[3 * dims.hidden..5 * dims.hidden].copy_from_slice(&r34);
    // row 5 stays strictly all-zero!
    let (_, ref_final) = naive_run_tower(&nw2, &dims, &x, seq_len);

    let mut mid = vec![0.0f32; seq_len * dims.hidden];
    let mut fin = vec![0.0f32; seq_len * dims.out_dim];
    sg0.run_guarded(
        "p0",
        &[TensorIn::new(c"x", &x, 2, [seq_len as u32, dims.hidden as u32, 0, 0])],
        &mut [TensorOut::new(c"y", &mut mid, 2, [seq_len as u32, dims.hidden as u32, 0, 0])],
        &params,
        &cancel,
    )
    .unwrap();
    sg1.run_guarded(
        "p1",
        &[TensorIn::new(c"x", &mid, 2, [seq_len as u32, dims.hidden as u32, 0, 0])],
        &mut [TensorOut::new(c"y", &mut fin, 2, [seq_len as u32, dims.out_dim as u32, 0, 0])],
        &params,
        &cancel,
    )
    .unwrap();
    let diff1 = max_abs_diff(&fin, &ref_final);
    assert!(diff1 < 1e-5, "last-zero-token + non-zero bias mismatch: {diff1:e}");

    // Case 2: entire valid input sequence is strictly all-zero + non-zero dit_proj.bias.
    let zeros = vec![0.0f32; seq_len * dims.hidden];
    let (_, ref_zero) = naive_run_tower(&nw2, &dims, &zeros, seq_len);
    sg0.run_guarded(
        "p0_zero",
        &[TensorIn::new(c"x", &zeros, 2, [seq_len as u32, dims.hidden as u32, 0, 0])],
        &mut [TensorOut::new(c"y", &mut mid, 2, [seq_len as u32, dims.hidden as u32, 0, 0])],
        &params,
        &cancel,
    )
    .unwrap();
    sg1.run_guarded(
        "p1_zero",
        &[TensorIn::new(c"x", &mid, 2, [seq_len as u32, dims.hidden as u32, 0, 0])],
        &mut [TensorOut::new(c"y", &mut fin, 2, [seq_len as u32, dims.out_dim as u32, 0, 0])],
        &params,
        &cancel,
    )
    .unwrap();
    let diff2 = max_abs_diff(&fin, &ref_zero);
    assert!(diff2 < 1e-5, "all-zero-seq + non-zero bias mismatch: {diff2:e}");
    assert!(fin.iter().any(|&v| v.abs() > 0.4), "dit_proj.bias must be preserved on all-zero seq");
}

#[test]
fn text_tower_matches_naive_reference_with_fewer_workers_than_seq_and_heads() {
    // Regression guard for the Apple M3 Pro (5 P-core) multi-chunk `parallel_chunks_mut` bug:
    // force `max_threads = 2` while `seq_len = 7`, `gdn_heads = 5`, `q_heads = 6` (all > 2) so
    // every parallel_chunks_mut closure receives multiple contiguous chunks per worker.
    let dims = TextTowerDims {
        hidden: 64,
        ffn: 96,
        out_dim: 96,
        total_layers: 8,
        split_layer: 4,
        gdn_heads: 5,
        gdn_head_dim: 16,
        q_heads: 6,
        kv_heads: 2,
        head_dim: 16,
        rope_pairs: 4,
    };
    let tmp = TempDir::new("few_workers");
    let path = tmp.0.join("few_workers.qtts");
    let mut writer = QttsTestWriter::new();
    let nw = populate_tiny_tower(&mut writer, "prompt", &dims, 9100);
    writer.write_to(&path);

    let container = Arc::new(
        QttsContainer::open(&ModelSource::FilePath(path.to_str().unwrap().to_string())).unwrap(),
    );
    let store = Arc::new(
        CpuStagesStore::from_validated_container_with_threads(
            path,
            container,
            dims,
            &[],
            Some(2),
        )
        .unwrap(),
    );
    let health = Arc::new(AccelBackendHealth::new());
    let sg0 = store.open_subgraph("prompt0", Arc::clone(&health)).unwrap();
    let sg1 = store.open_subgraph("prompt1", health).unwrap();
    let params = AccelRunParams::new(1, AccelPerfHint::Balanced);
    let cancel = CancelToken::new();

    let seq_len = 7usize;
    let x = gen_vec(seq_len * dims.hidden, 9200, 0.4);
    let (ref_mid, ref_final) = naive_run_tower(&nw, &dims, &x, seq_len);

    let mut mid = vec![0.0f32; seq_len * dims.hidden];
    let mut fin = vec![0.0f32; seq_len * dims.out_dim];
    sg0.run_guarded(
        "p0_2t",
        &[TensorIn::new(c"x", &x, 2, [seq_len as u32, dims.hidden as u32, 0, 0])],
        &mut [TensorOut::new(c"y", &mut mid, 2, [seq_len as u32, dims.hidden as u32, 0, 0])],
        &params,
        &cancel,
    )
    .unwrap();
    sg1.run_guarded(
        "p1_2t",
        &[TensorIn::new(c"x", &mid, 2, [seq_len as u32, dims.hidden as u32, 0, 0])],
        &mut [TensorOut::new(c"y", &mut fin, 2, [seq_len as u32, dims.out_dim as u32, 0, 0])],
        &params,
        &cancel,
    )
    .unwrap();

    let mid_diff = max_abs_diff(&mid, &ref_mid);
    let fin_diff = max_abs_diff(&fin, &ref_final);
    assert!(mid_diff < 1e-4, "2-worker prompt0 diff={mid_diff:e}");
    assert!(fin_diff < 1e-4, "2-worker prompt1 diff={fin_diff:e}");
}
