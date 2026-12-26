//! Manifest-driven configuration and pure layout helpers for ACE Music Flash.

use std::path::Path;

use serde::{Deserialize, Serialize};
use voice_contract::TtsError;

pub const MAX_TENSOR_LEN: usize = 16 * 1024 * 1024;
pub const LATENT_DIM: usize = 128;
pub const TEXT_DIM: usize = 1024;
pub const DIT_HIDDEN_DIM: usize = 2048;
pub const MUSIC_EMB_DIM: usize = 512;
pub const TIME_ROWS: usize = 2;
pub const LM_WIDTH: usize = 2048;
pub const LM_VOCAB: usize = 32768;
pub const LM_MUSIC_FIRST: usize = 248_077;
pub const TEXT_VOCAB_ROWS: usize = 248_320;
pub const MIN_CAPACITY: usize = 8;
pub const MAX_CAPACITY: usize = 24576;
pub const RECURRENT_MAX_SLOTS: u8 = 4;
pub const RECURRENT_SLOT_SHIFT: u32 = 24;
pub const RECURRENT_SEQ_POS_MAX: usize = 0x00FF_FFFF;

fn default_dspark_layers() -> usize { 5 }
fn default_dspark_kv_heads() -> usize { 2 }
fn default_dspark_head_dim() -> usize { 256 }
fn default_dspark_width() -> usize { 2048 }

/// Optional DSpark speculative drafter metadata declared in manifests.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct DsparkMeta {
    pub block_size: usize,
    pub verify_n: usize,
    #[serde(default = "default_dspark_layers")]
    pub layers: usize,
    #[serde(default = "default_dspark_kv_heads")]
    pub kv_heads: usize,
    #[serde(default = "default_dspark_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_dspark_width")]
    pub width: usize,
    #[serde(default)]
    pub append_seq: Option<usize>,
    #[serde(default)]
    pub append_seqs: Option<Vec<usize>>,
    #[serde(default)]
    pub markov_asset: Option<String>,
}

impl DsparkMeta {
    pub fn supported_append_seqs(&self) -> Vec<usize> {
        match &self.append_seqs {
            Some(seqs) => {
                let mut out = seqs.clone();
                out.sort_unstable();
                out
            }
            None => vec![self.append_seq.unwrap_or(1)],
        }
    }

    pub fn validate(&self, capacity: usize) -> Result<(), TtsError> {
        if self.block_size != 8 || self.verify_n != 8 || self.verify_n > capacity {
            return Err(invalid(format!("unsupported dspark block_size={} verify_n={} for capacity={capacity} (requires 8/8)", self.block_size, self.verify_n)));
        }
        if self.layers != 5 || self.kv_heads != 2 || self.head_dim != 256 || self.width != 2048 {
            return Err(invalid("unsupported dspark architecture dims (requires layers=5 kv_heads=2 head_dim=256 width=2048)"));
        }
        dspark_ctrl_width(capacity, self.block_size)?;
        let base_append = self.append_seq.unwrap_or(1);
        if base_append != 1 {
            return Err(invalid(format!("unsupported dspark append_seq={:?} (requires 1 for partial commits)", self.append_seq)));
        }
        if let Some(ref seqs) = self.append_seqs {
            if seqs.is_empty() {
                return Err(invalid("dspark append_seqs must not be empty"));
            }
            let mut seen = std::collections::BTreeSet::new();
            for &s in seqs {
                if s == 0 || s > capacity {
                    return Err(invalid(format!(
                        "dspark append_seqs entry {s} out of range 1..={capacity}"
                    )));
                }
                if !seen.insert(s) {
                    return Err(invalid(format!("duplicate dspark append_seqs entry {s}")));
                }
            }
            if !seen.contains(&base_append) {
                return Err(invalid(format!(
                    "dspark append_seqs {seqs:?} must contain append_seq={base_append}"
                )));
            }
        }
        if let Some(ref name) = self.markov_asset {
            if name.is_empty() || name.contains("..") || name.contains('/') || name.contains('\\') {
                return Err(invalid(format!("unsafe dspark markov_asset: {name:?}")));
            }
        }
        Ok(())
    }
}

/// Optional short-window DiT metadata declared in manifests.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ShortDitMeta {
    pub frames: usize,
    pub dit_seq: usize,
    #[serde(default)]
    pub text_budget: Option<usize>,
}

impl ShortDitMeta {
    pub fn effective_text_budget(&self, cfg: &AceConfig) -> usize {
        self.text_budget.unwrap_or(cfg.text_budget)
    }

    pub fn validate(&self, cfg: &AceConfig) -> Result<(), TtsError> {
        if self.frames < 4 || self.frames > cfg.frames {
            return Err(invalid(format!("short_dit.frames={} out of range 4..={}", self.frames, cfg.frames)));
        }
        if let Some(tb) = self.text_budget {
            if !cfg.varlen {
                return Err(invalid("short_dit.text_budget requires varlen AceConfig"));
            }
            if tb == 0 || tb > cfg.text_budget {
                return Err(invalid(format!(
                    "short_dit.text_budget={tb} out of range 1..={}",
                    cfg.text_budget
                )));
            }
        }
        let expected = if cfg.varlen {
            self.effective_text_budget(cfg).checked_add(2).and_then(|v| v.checked_add(self.frames))
        } else {
            2usize.checked_add(cfg.prompt_len).and_then(|v| v.checked_add(cfg.lyrics_len)).and_then(|v| v.checked_add(self.frames))
        }.ok_or_else(|| invalid("short_dit.dit_seq overflow"))?;
        if self.dit_seq != expected {
            return Err(invalid(format!("short_dit.dit_seq={} != expected {expected}", self.dit_seq)));
        }
        self.dit_seq.checked_mul(DIT_HIDDEN_DIM).filter(|&n| n <= MAX_TENSOR_LEN)
            .ok_or_else(|| invalid("short_dit.dit_seq * DIT_HIDDEN_DIM overflow or exceeds MAX_TENSOR_LEN"))?;
        Ok(())
    }
}

/// Compute the 128-aligned control row width matching `export_dspark.dspark_ctrl_width`.
pub fn dspark_ctrl_width(capacity: usize, n: usize) -> Result<usize, TtsError> {
    if capacity == 0 || n == 0 {
        return Err(invalid(format!("invalid dspark_ctrl_width args: capacity={capacity}, n={n}")));
    }
    let raw = 256usize
        .checked_add(capacity)
        .and_then(|v| v.checked_add(n))
        .and_then(|v| v.checked_add(127))
        .ok_or_else(|| invalid("dspark_ctrl_width overflow"))?;
    Ok((raw / 128) * 128)
}

const COND_FLOATS_PER_FRAME: usize =
    LATENT_DIM + LATENT_DIM + DIT_HIDDEN_DIM + DIT_HIDDEN_DIM + MUSIC_EMB_DIM;

fn invalid(msg: impl Into<String>) -> TtsError {
    TtsError::InvalidModel(msg.into())
}

/// Parse a Hexagon target bucket such as `"v75"` or `"v79"` into its numeric arch.
pub fn parse_target_arch(target: &str) -> Result<u16, TtsError> {
    let digits = target.strip_prefix('v').ok_or_else(|| invalid("target must start with 'v'"))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid(format!("target must be v<arch>: {target:?}")));
    }
    let arch: u16 = digits.parse().map_err(|_| invalid("target arch out of range"))?;
    if arch == 0 {
        return Err(invalid("target arch must be > 0"));
    }
    Ok(arch)
}

/// Parse a 32-character lowercase hex `.qtts` model fingerprint into 16 bytes.
pub fn parse_model_fp_hex(hex: &str) -> Result<[u8; 16], TtsError> {
    if hex.len() != 32 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(invalid(format!("model_fp must be 32 lowercase hex chars: {hex:?}")));
    }
    let mut fp = [0u8; 16];
    for (i, dst) in fp.iter_mut().enumerate() {
        *dst = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).map_err(|_| invalid("invalid model_fp byte"))?;
    }
    Ok(fp)
}

/// Compute the 128-aligned control row width matching `cache_graph.layout`.
pub fn ctrl_width(capacity: usize, max_n: usize) -> Result<usize, TtsError> {
    if !(MIN_CAPACITY..=MAX_CAPACITY).contains(&capacity) || max_n == 0 {
        return Err(invalid(format!("invalid ctrl_width args: capacity={capacity}, max_n={max_n}")));
    }
    let raw = 64usize
        .checked_add(capacity)
        .and_then(|v| v.checked_add(max_n))
        .and_then(|v| v.checked_add(127))
        .ok_or_else(|| invalid("ctrl_width overflow"))?;
    Ok((raw / 128) * 128)
}

/// Pack `(slot, pos)` into ABI v3 `seq_pos` (`plugins/voice-plugin-qnn/graph_plan.h`).
///
/// Bits `[31:24]` hold `slot` (`< RECURRENT_MAX_SLOTS`) and bits `[23:0]` hold `pos` (`<= 0x00FF_FFFF`).
pub fn pack_recurrent_seq_pos(slot: u8, pos: usize) -> Result<u32, TtsError> {
    if slot >= RECURRENT_MAX_SLOTS {
        return Err(invalid(format!("slot {slot} >= RECURRENT_MAX_SLOTS ({RECURRENT_MAX_SLOTS})")));
    }
    if pos > RECURRENT_SEQ_POS_MAX {
        return Err(invalid(format!("seq_pos {pos} exceeds {RECURRENT_SEQ_POS_MAX:#x}")));
    }
    Ok(((slot as u32) << RECURRENT_SLOT_SHIFT) | (pos as u32))
}

/// Exact FP32 element count of a packed DiT `condition` file (`tools/ace-flash/npu/condition.py`).
pub fn expected_condition_floats(prompt_len: usize, lyrics_len: usize, frames: usize) -> Result<usize, TtsError> {
    if prompt_len == 0 || lyrics_len == 0 || frames == 0 {
        return Err(invalid("prompt_len, lyrics_len, and frames must be > 0"));
    }
    let text = prompt_len
        .checked_add(lyrics_len)
        .and_then(|t| t.checked_mul(TEXT_DIM))
        .ok_or_else(|| invalid("condition text floats overflow"))?;
    frames
        .checked_mul(COND_FLOATS_PER_FRAME)
        .and_then(|v| v.checked_add(TIME_ROWS * LATENT_DIM))
        .and_then(|v| v.checked_add(text))
        .ok_or_else(|| invalid("condition float count overflow"))
}

/// Manifest-declared rendering tier combining LM loop depth with an orthogonal DiT solver spec.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderProfile {
    pub loop_depth: usize,
    pub dit_steps: usize,
    pub grid: crate::flow::TimeGrid,
    pub rk2: bool,
    pub cache: crate::flow::FlowCachePolicy,
}

impl RenderProfile {
    pub fn solver(&self) -> crate::flow::FlowSolverSpec {
        crate::flow::FlowSolverSpec {
            steps: self.dit_steps,
            grid: self.grid.clone(),
            use_rk2: self.rk2,
            cache: self.cache.clone(),
        }
    }

    pub fn validate(&self) -> Result<(), TtsError> {
        if self.loop_depth != 1 && self.loop_depth != 2 {
            return Err(invalid(format!(
                "render_profile loop_depth {} must be 1 or 2",
                self.loop_depth
            )));
        }
        self.solver().validate_declared_profile()
    }
}

fn default_fast_profile() -> RenderProfile {
    RenderProfile {
        loop_depth: 1,
        dit_steps: 5,
        grid: crate::flow::TimeGrid::Power { gamma: 1.4 },
        rk2: false,
        cache: crate::flow::FlowCachePolicy::TaylorSeerDit01 {
            min_steps: 4,
            skip_steps: vec![2],
            damp_d0: 0.75,
            damp_d1: 0.65,
        },
    }
}

fn default_balanced_profile() -> RenderProfile {
    RenderProfile {
        loop_depth: 2,
        dit_steps: 6,
        grid: crate::flow::TimeGrid::Power { gamma: 1.5 },
        rk2: false,
        cache: crate::flow::FlowCachePolicy::None {},
    }
}

fn default_studio_profile() -> RenderProfile {
    RenderProfile {
        loop_depth: 2,
        dit_steps: 15,
        grid: crate::flow::TimeGrid::Uniform {},
        rk2: true,
        cache: crate::flow::FlowCachePolicy::None {},
    }
}

/// Three semantic render profiles driven by bundle manifest `render_profiles`.
/// Defaults match shipped `ace-v3` recipes bit-for-bit (PR #223).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderProfiles {
    #[serde(default = "default_fast_profile")]
    pub fast: RenderProfile,
    #[serde(default = "default_balanced_profile")]
    pub balanced: RenderProfile,
    #[serde(default = "default_studio_profile")]
    pub studio: RenderProfile,
}

impl Default for RenderProfiles {
    fn default() -> Self {
        Self {
            fast: default_fast_profile(),
            balanced: default_balanced_profile(),
            studio: default_studio_profile(),
        }
    }
}

impl RenderProfiles {
    pub fn get(&self, tier: crate::flow::QualityProfile) -> &RenderProfile {
        match tier {
            crate::flow::QualityProfile::Fast => &self.fast,
            crate::flow::QualityProfile::Balanced => &self.balanced,
            crate::flow::QualityProfile::Studio => &self.studio,
        }
    }

    pub fn validate(&self) -> Result<(), TtsError> {
        self.fast.validate()?;
        self.balanced.validate()?;
        self.studio.validate()?;
        Ok(())
    }
}

/// Metadata for `dec_pre` (Stage 1: latent -> stereo side features) in `ace_bundle.npu_decoder`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct NpuDecoderPreMeta {
    pub subgraph: String,
    pub input: String,
    pub output: String,
    pub input_shape: [usize; 2],
    pub output_shape: [usize; 4],
    pub frames: usize,
    pub halo_frames: usize,
    pub stride_frames: usize,
}

/// Metadata for `dec_front` (Stage 2: side features -> `b4` features) in `ace_bundle.npu_decoder`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct NpuDecoderFrontMeta {
    pub subgraph: String,
    pub input: String,
    pub output: String,
    pub input_shape: [usize; 4],
    pub output_shape: [usize; 4],
    pub frames: usize,
    pub halo_frames: usize,
    pub stride_frames: usize,
}

/// One frequency-strip input descriptor for `dec_tail` in `ace_bundle.npu_decoder`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct NpuDecoderStripMeta {
    pub input: String,
    pub b4_lo: usize,
    pub b4_hi: usize,
    pub out_lo: usize,
    pub out_hi: usize,
}

/// One Snake activation input descriptor mapped into `mid_snake_f32_le_b64` for `dec_tail_mid`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct NpuDecoderSnakeInputMeta {
    pub name: String,
    pub row: usize,
    pub offset: usize,
    pub len: usize,
}

/// Optional 3-subgraph micro-kernel contract (`dec_tail_{lo,mid,hi}`) in `ace_bundle.npu_decoder.tail`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct NpuDecoderMicroKernelMeta {
    pub lo_subgraph: String,
    pub mid_subgraph: String,
    pub hi_subgraph: String,
    pub x_input: String,
    pub snake_table_shape: [usize; 3],
    pub snake_inputs: Vec<NpuDecoderSnakeInputMeta>,
    pub mid_snake_f32_le_b64: String,
}

impl NpuDecoderMicroKernelMeta {
    /// Strictly decode `mid_snake_f32_le_b64` into `[rows, 2, cols]` finite f32 values.
    pub fn decode_snake_table(&self) -> Result<Vec<f32>, TtsError> {
        let [rows, pair, cols] = self.snake_table_shape;
        let expected_elems = rows
            .checked_mul(pair)
            .and_then(|v| v.checked_mul(cols))
            .ok_or_else(|| invalid("npu_decoder micro_kernel snake_table_shape overflow"))?;
        let expected_bytes = expected_elems
            .checked_mul(4)
            .ok_or_else(|| invalid("npu_decoder micro_kernel snake byte length overflow"))?;
        let expected_b64_len = expected_bytes
            .checked_add(2)
            .map(|v| (v / 3) * 4)
            .ok_or_else(|| invalid("npu_decoder micro_kernel base64 length overflow"))?;
        if self.mid_snake_f32_le_b64.len() != expected_b64_len {
            return Err(invalid(format!(
                "npu_decoder micro_kernel mid_snake_f32_le_b64 len {} != expected {expected_b64_len}",
                self.mid_snake_f32_le_b64.len()
            )));
        }
        let values = decode_base64_f32_le(&self.mid_snake_f32_le_b64)?;
        if values.len() != expected_elems {
            return Err(invalid(format!(
                "npu_decoder micro_kernel decoded {} floats != expected {expected_elems}",
                values.len()
            )));
        }
        Ok(values)
    }
}

/// Strict zero-dependency RFC 4648 base64 decoder returning little-endian finite `f32` values.
///
/// Rejects non-alphabet characters (including whitespace), invalid length, misplaced padding,
/// non-zero trailing pad bits, byte counts not divisible by 4, and any NaN/Inf decoded float.
pub fn decode_base64_f32_le(b64: &str) -> Result<Vec<f32>, TtsError> {
    #[inline]
    fn b64_val(b: u8) -> Result<u8, TtsError> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(invalid("invalid character in base64 payload")),
        }
    }

    let bytes = b64.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(invalid("base64 payload must be non-empty with length divisible by 4"));
    }
    let n_groups = bytes.len() / 4;
    let pad = if bytes[bytes.len() - 1] == b'=' {
        if bytes[bytes.len() - 2] == b'=' { 2usize } else { 1usize }
    } else {
        0usize
    };
    let raw_len = n_groups * 3 - pad;
    if !raw_len.is_multiple_of(4) || raw_len / 4 > MAX_TENSOR_LEN {
        return Err(invalid(format!("decoded base64 byte length {raw_len} invalid for f32 array")));
    }

    let mut raw = Vec::with_capacity(raw_len);
    for g in 0..n_groups {
        let i = g * 4;
        let is_last = g + 1 == n_groups;
        let (c0, c1, c2, c3) = (bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]);
        if !is_last || pad == 0 {
            if c0 == b'=' || c1 == b'=' || c2 == b'=' || c3 == b'=' {
                return Err(invalid("unexpected '=' padding in base64 payload"));
            }
            let (v0, v1, v2, v3) = (b64_val(c0)?, b64_val(c1)?, b64_val(c2)?, b64_val(c3)?);
            raw.push((v0 << 2) | (v1 >> 4));
            raw.push((v1 << 4) | (v2 >> 2));
            raw.push((v2 << 6) | v3);
        } else if pad == 1 {
            if c0 == b'=' || c1 == b'=' || c2 == b'=' {
                return Err(invalid("malformed '=' padding in base64 payload"));
            }
            let (v0, v1, v2) = (b64_val(c0)?, b64_val(c1)?, b64_val(c2)?);
            if (v2 & 0x03) != 0 {
                return Err(invalid("non-zero trailing pad bits in base64 payload"));
            }
            raw.push((v0 << 2) | (v1 >> 4));
            raw.push((v1 << 4) | (v2 >> 2));
        } else {
            if c0 == b'=' || c1 == b'=' {
                return Err(invalid("malformed '==' padding in base64 payload"));
            }
            let (v0, v1) = (b64_val(c0)?, b64_val(c1)?);
            if (v1 & 0x0F) != 0 {
                return Err(invalid("non-zero trailing pad bits in base64 payload"));
            }
            raw.push((v0 << 2) | (v1 >> 4));
        }
    }

    let mut out = Vec::with_capacity(raw.len() / 4);
    for &chunk in raw.as_chunks::<4>().0 {
        let val = f32::from_le_bytes(chunk);
        if !val.is_finite() {
            return Err(invalid("non-finite f32 value in decoded base64 payload"));
        }
        out.push(val);
    }
    Ok(out)
}

/// Metadata for `dec_tail` (Stage 3: 16 frequency strips -> complex STFT) in `ace_bundle.npu_decoder`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct NpuDecoderTailMeta {
    pub subgraph: String,
    pub output: String,
    pub output_shape: [usize; 4],
    pub stft_frames: usize,
    pub halo_stft: usize,
    pub stride_stft: usize,
    pub num_strips: usize,
    pub b4_freq_bins: usize,
    pub strips: Vec<NpuDecoderStripMeta>,
    #[serde(default)]
    pub micro_kernel: Option<NpuDecoderMicroKernelMeta>,
}

/// Optional V79 NPU FP16 vocoder contract declared in `ace_bundle.npu_decoder`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct NpuDecoderMeta {
    pub schema_version: u32,
    pub sample_rate: u32,
    pub stft_scale: usize,
    pub freq_bins: usize,
    pub pre: NpuDecoderPreMeta,
    pub front: NpuDecoderFrontMeta,
    pub tail: NpuDecoderTailMeta,
}

fn check_tensor_name(label: &str, name: &str) -> Result<(), TtsError> {
    if name.is_empty() || name.contains('\0') {
        return Err(invalid(format!("invalid npu_decoder tensor name for {label}: {name:?}")));
    }
    Ok(())
}

fn check_tensor_elems(label: &str, dims: &[usize]) -> Result<usize, TtsError> {
    let total = dims
        .iter()
        .try_fold(1usize, |acc, &d| if d == 0 { None } else { acc.checked_mul(d) })
        .ok_or_else(|| invalid(format!("npu_decoder {label} shape has zero or overflows: {dims:?}")))?;
    if total > MAX_TENSOR_LEN {
        return Err(invalid(format!("npu_decoder {label} shape {dims:?} ({total}) exceeds MAX_TENSOR_LEN")));
    }
    Ok(total)
}

impl NpuDecoderMeta {
    /// Subgraph IDs for the 3rd resident NPU group:
    /// `[pre, front, lo, mid, hi]` for `ace-v6` micro-kernels, or `[pre, front, tail]` for `ace-v5`.
    pub fn subgraph_ids(&self) -> Vec<&str> {
        match &self.tail.micro_kernel {
            Some(mk) => vec![
                self.pre.subgraph.as_str(),
                self.front.subgraph.as_str(),
                mk.lo_subgraph.as_str(),
                mk.mid_subgraph.as_str(),
                mk.hi_subgraph.as_str(),
            ],
            None => vec![
                self.pre.subgraph.as_str(),
                self.front.subgraph.as_str(),
                self.tail.subgraph.as_str(),
            ],
        }
    }

    /// Return `true` if all compiled NPU decoder subgraphs and their audit files exist.
    pub fn has_bundle_files(&self, bundle_dir: &Path, flat_layout: bool) -> bool {
        self.subgraph_ids().iter().all(|id| {
            let (audit, ctx) = if flat_layout {
                (bundle_dir.join(format!("{id}.audit.json")), bundle_dir.join(format!("{id}.ctx.onnx")))
            } else {
                let d = bundle_dir.join(id);
                (d.join("audit.json"), d.join(format!("{id}.ctx.onnx")))
            };
            let ok_file = |p: &Path| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0);
            ok_file(&audit) && ok_file(&ctx)
        })
    }

    pub fn validate(&self) -> Result<(), TtsError> {
        self.validate_structural()?;

        // Enforce exact pre/front v1 geometry (fail closed on drifted halos or widths).
        if self.pre.frames != 128
            || self.pre.halo_frames != 2
            || self.pre.stride_frames != 124
            || self.pre.input_shape != [128, LATENT_DIM]
            || self.pre.output_shape != [2, 1024, 128, 8]
        {
            return Err(invalid(format!(
                "unsupported npu_decoder.pre v1 geometry: frames={} halo={} stride={} in={:?} out={:?}",
                self.pre.frames,
                self.pre.halo_frames,
                self.pre.stride_frames,
                self.pre.input_shape,
                self.pre.output_shape
            )));
        }
        if self.front.frames != 64
            || self.front.halo_frames != 5
            || self.front.stride_frames != 54
            || self.front.input_shape != [1, 1024, 64, 8]
            || self.front.output_shape != [1, 512, 256, 128]
        {
            return Err(invalid(format!(
                "unsupported npu_decoder.front v1 geometry: frames={} halo={} stride={} in={:?} out={:?}",
                self.front.frames,
                self.front.halo_frames,
                self.front.stride_frames,
                self.front.input_shape,
                self.front.output_shape
            )));
        }
        if self.tail.micro_kernel.is_some() {
            let tail = &self.tail;
            if !self.freq_bins.is_multiple_of(tail.b4_freq_bins) {
                return Err(invalid(format!(
                    "npu_decoder micro_kernel freq_bins={} not divisible by b4_freq_bins={}",
                    self.freq_bins, tail.b4_freq_bins
                )));
            }
            let freq_scale = self.freq_bins / tail.b4_freq_bins;
            if !tail.strips[0].out_lo.is_multiple_of(freq_scale)
                || !tail.strips[0].out_hi.is_multiple_of(freq_scale)
            {
                return Err(invalid(format!(
                    "npu_decoder micro_kernel strip[0] out range [{}..{}) not aligned to freq_scale={freq_scale}",
                    tail.strips[0].out_lo, tail.strips[0].out_hi
                )));
            }
            let core_hi_0 = tail.strips[0].out_hi / freq_scale;
            // Require strictly unclipped interior halo (`1 <= b4_halo < core_hi_0`) so
            // saturated halos cannot collapse interior strips onto repeated `[0, b4_freq_bins)` ranges.
            let b4_halo = tail.strips[0]
                .b4_hi
                .checked_sub(core_hi_0)
                .filter(|&h| h >= 1 && h < core_hi_0)
                .ok_or_else(|| {
                    invalid(format!(
                        "invalid npu_decoder micro_kernel b4_halo from strip[0].b4_hi={} core_hi_0={core_hi_0} (b4_freq_bins={})",
                        tail.strips[0].b4_hi, tail.b4_freq_bins
                    ))
                })?;
            for (idx, s) in tail.strips.iter().enumerate() {
                if !s.out_lo.is_multiple_of(freq_scale) || !s.out_hi.is_multiple_of(freq_scale) {
                    return Err(invalid(format!(
                        "npu_decoder micro_kernel strip[{idx}] out range [{}..{}) not aligned to freq_scale={freq_scale}",
                        s.out_lo, s.out_hi
                    )));
                }
                let core_lo = s.out_lo / freq_scale;
                let core_hi = s.out_hi / freq_scale;
                let exp_b4_lo = core_lo.saturating_sub(b4_halo);
                let exp_b4_hi = core_hi.saturating_add(b4_halo).min(tail.b4_freq_bins);
                if s.b4_lo != exp_b4_lo || s.b4_hi != exp_b4_hi {
                    return Err(invalid(format!(
                        "npu_decoder micro_kernel strip[{idx}] b4 range [{}..{}) != expected [{exp_b4_lo}..{exp_b4_hi}) for core [{core_lo}..{core_hi}) halo={b4_halo}",
                        s.b4_lo, s.b4_hi
                    )));
                }
            }
            return Ok(());
        }
        if self.tail.stft_frames != 64
            || self.tail.halo_stft != 9
            || self.tail.stride_stft != 46
            || self.tail.num_strips != 16
            || self.tail.b4_freq_bins != 128
            || self.tail.output_shape != [1, 2, 64, 2048]
            || self.tail.strips.len() != 16
        {
            return Err(invalid(format!(
                "unsupported npu_decoder.tail v1 geometry: stft={} halo={} stride={} strips={} (len={}) b4_bins={} out={:?}",
                self.tail.stft_frames,
                self.tail.halo_stft,
                self.tail.stride_stft,
                self.tail.num_strips,
                self.tail.strips.len(),
                self.tail.b4_freq_bins,
                self.tail.output_shape
            )));
        }
        const EXPECTED_V5_STRIPS: [(&str, usize, usize, usize, usize); 16] = [
            ("x_0", 0, 11, 0, 128),
            ("x_1", 5, 19, 128, 256),
            ("x_2", 13, 27, 256, 384),
            ("x_3", 21, 35, 384, 512),
            ("x_4", 29, 43, 512, 640),
            ("x_5", 37, 51, 640, 768),
            ("x_6", 45, 59, 768, 896),
            ("x_7", 53, 67, 896, 1024),
            ("x_8", 61, 75, 1024, 1152),
            ("x_9", 69, 83, 1152, 1280),
            ("x_10", 77, 91, 1280, 1408),
            ("x_11", 85, 99, 1408, 1536),
            ("x_12", 93, 107, 1536, 1664),
            ("x_13", 101, 115, 1664, 1792),
            ("x_14", 109, 123, 1792, 1920),
            ("x_15", 117, 128, 1920, 2048),
        ];
        for (idx, (strip, &(exp_name, exp_b4_lo, exp_b4_hi, exp_out_lo, exp_out_hi))) in
            self.tail.strips.iter().zip(EXPECTED_V5_STRIPS.iter()).enumerate()
        {
            if strip.input != exp_name
                || strip.b4_lo != exp_b4_lo
                || strip.b4_hi != exp_b4_hi
                || strip.out_lo != exp_out_lo
                || strip.out_hi != exp_out_hi
            {
                return Err(invalid(format!(
                    "unsupported npu_decoder.tail.strips[{idx}]: got ({:?}, [{}..{}), [{}..{})) != expected ({exp_name:?}, [{exp_b4_lo}..{exp_b4_hi}), [{exp_out_lo}..{exp_out_hi}))",
                    strip.input, strip.b4_lo, strip.b4_hi, strip.out_lo, strip.out_hi
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn validate_structural(&self) -> Result<(), TtsError> {
        if self.schema_version != 1 {
            return Err(invalid(format!("unsupported npu_decoder.schema_version={} (expected 1)", self.schema_version)));
        }
        if self.sample_rate != 48_000 {
            return Err(invalid(format!("unsupported npu_decoder.sample_rate={} (expected 48000)", self.sample_rate)));
        }
        if self.stft_scale != 4 {
            return Err(invalid(format!("unsupported npu_decoder.stft_scale={} (expected 4)", self.stft_scale)));
        }
        if self.freq_bins != 2048 {
            return Err(invalid(format!("unsupported npu_decoder.freq_bins={} (expected 2048)", self.freq_bins)));
        }

        let ids = self.subgraph_ids();
        for (i, id) in ids.iter().enumerate() {
            crate::validate_subgraph_id(id)?;
            if ids[i + 1..].contains(id) {
                return Err(invalid(format!("duplicate npu_decoder subgraph id: {id:?}")));
            }
        }

        // Validate Stage 1: pre.
        let pre = &self.pre;
        check_tensor_name("pre.input", &pre.input)?;
        check_tensor_name("pre.output", &pre.output)?;
        if pre.frames == 0 || pre.halo_frames.saturating_mul(2) >= pre.frames {
            return Err(invalid(format!(
                "invalid npu_decoder.pre frames={} halo_frames={}",
                pre.frames, pre.halo_frames
            )));
        }
        let expected_pre_stride = pre.frames - 2 * pre.halo_frames;
        if pre.stride_frames != expected_pre_stride {
            return Err(invalid(format!(
                "npu_decoder.pre.stride_frames={} != expected {expected_pre_stride}",
                pre.stride_frames
            )));
        }
        if pre.input_shape != [pre.frames, LATENT_DIM] {
            return Err(invalid(format!(
                "npu_decoder.pre.input_shape={:?} != [{}, {LATENT_DIM}]",
                pre.input_shape, pre.frames
            )));
        }
        if pre.output_shape[0] != 2 || pre.output_shape[2] != pre.frames {
            return Err(invalid(format!(
                "npu_decoder.pre.output_shape={:?} must be [2, C, {}, W]",
                pre.output_shape, pre.frames
            )));
        }
        check_tensor_elems("pre.input", &pre.input_shape)?;
        check_tensor_elems("pre.output", &pre.output_shape)?;

        // Validate Stage 2: front.
        let front = &self.front;
        check_tensor_name("front.input", &front.input)?;
        check_tensor_name("front.output", &front.output)?;
        if front.frames == 0 || front.halo_frames.saturating_mul(2) >= front.frames {
            return Err(invalid(format!(
                "invalid npu_decoder.front frames={} halo_frames={}",
                front.frames, front.halo_frames
            )));
        }
        let expected_front_stride = front.frames - 2 * front.halo_frames;
        if front.stride_frames != expected_front_stride {
            return Err(invalid(format!(
                "npu_decoder.front.stride_frames={} != expected {expected_front_stride}",
                front.stride_frames
            )));
        }
        let expected_front_in = [1, pre.output_shape[1], front.frames, pre.output_shape[3]];
        if front.input_shape != expected_front_in {
            return Err(invalid(format!(
                "npu_decoder.front.input_shape={:?} != {expected_front_in:?}",
                front.input_shape
            )));
        }
        let expected_b4_t = front
            .frames
            .checked_mul(self.stft_scale)
            .ok_or_else(|| invalid("npu_decoder.front output time overflow"))?;
        if front.output_shape[0] != 1
            || front.output_shape[2] != expected_b4_t
            || front.output_shape[3] != self.tail.b4_freq_bins
        {
            return Err(invalid(format!(
                "npu_decoder.front.output_shape={:?} must be [1, C_b4, {expected_b4_t}, {}]",
                front.output_shape, self.tail.b4_freq_bins
            )));
        }
        check_tensor_elems("front.input", &front.input_shape)?;
        check_tensor_elems("front.output", &front.output_shape)?;

        // Validate Stage 3: tail.
        let tail = &self.tail;
        crate::validate_subgraph_id(&tail.subgraph)?;
        check_tensor_name("tail.output", &tail.output)?;
        if tail.stft_frames == 0 || tail.halo_stft.saturating_mul(2) >= tail.stft_frames {
            return Err(invalid(format!(
                "invalid npu_decoder.tail stft_frames={} halo_stft={}",
                tail.stft_frames, tail.halo_stft
            )));
        }
        let expected_tail_stride = tail.stft_frames - 2 * tail.halo_stft;
        if tail.stride_stft != expected_tail_stride {
            return Err(invalid(format!(
                "npu_decoder.tail.stride_stft={} != expected {expected_tail_stride}",
                tail.stride_stft
            )));
        }
        let b4_c = front.output_shape[1];
        if let Some(ref mk) = tail.micro_kernel {
            if tail.b4_freq_bins == 0
                || tail.num_strips < 3
                || tail.num_strips > 16
                || tail.strips.len() != tail.num_strips
            {
                return Err(invalid(format!(
                    "invalid npu_decoder micro_kernel strips: num_strips={} len={} b4_freq_bins={}",
                    tail.num_strips,
                    tail.strips.len(),
                    tail.b4_freq_bins
                )));
            }
            check_tensor_name("tail.micro_kernel.x_input", &mk.x_input)?;
            let strip_out_w = tail.strips[0].out_hi.saturating_sub(tail.strips[0].out_lo);
            if strip_out_w == 0 {
                return Err(invalid("npu_decoder micro_kernel strip output width must be > 0"));
            }
            if tail.output_shape != [1, 2, tail.stft_frames, strip_out_w] {
                return Err(invalid(format!(
                    "npu_decoder.tail.output_shape={:?} != [1, 2, {}, {strip_out_w}]",
                    tail.output_shape, tail.stft_frames
                )));
            }
            check_tensor_elems("tail.output", &tail.output_shape)?;
            let mut prev_out_hi = 0usize;
            let mut mid_b4_w: Option<usize> = None;
            for (idx, s) in tail.strips.iter().enumerate() {
                if s.input != mk.x_input {
                    return Err(invalid(format!(
                        "npu_decoder micro_kernel strip[{idx}].input {:?} != x_input {:?}",
                        s.input, mk.x_input
                    )));
                }
                if s.b4_lo >= s.b4_hi || s.b4_hi > tail.b4_freq_bins {
                    return Err(invalid(format!(
                        "invalid micro_kernel strip[{idx}] b4 range [{}..{}) for b4_freq_bins={}",
                        s.b4_lo, s.b4_hi, tail.b4_freq_bins
                    )));
                }
                let w = s.b4_hi - s.b4_lo;
                if idx > 0 && idx + 1 < tail.num_strips {
                    match mid_b4_w {
                        None => mid_b4_w = Some(w),
                        Some(exp) if exp != w => {
                            return Err(invalid(format!(
                                "npu_decoder micro_kernel interior strip[{idx}] b4 width {w} != {exp}"
                            )));
                        }
                        Some(_) => {}
                    }
                }
                if s.out_lo != prev_out_hi
                    || s.out_lo >= s.out_hi
                    || s.out_hi > self.freq_bins
                    || s.out_hi - s.out_lo != strip_out_w
                {
                    return Err(invalid(format!(
                        "invalid micro_kernel strip[{idx}] out range [{}..{}) (expected start {prev_out_hi}, width {strip_out_w}, max {})",
                        s.out_lo, s.out_hi, self.freq_bins
                    )));
                }
                check_tensor_elems(&format!("tail.strips[{idx}]"), &[1, b4_c, tail.stft_frames, w])?;
                prev_out_hi = s.out_hi;
            }
            if prev_out_hi != self.freq_bins {
                return Err(invalid(format!(
                    "npu_decoder micro_kernel strips end at {prev_out_hi} != freq_bins={}",
                    self.freq_bins
                )));
            }
            let [rows, pair, cols] = mk.snake_table_shape;
            if rows != tail.num_strips - 2 || pair != 2 || cols == 0 || cols > 4096 {
                return Err(invalid(format!(
                    "invalid npu_decoder micro_kernel snake_table_shape={:?} (expected [{}, 2, 1..=4096])",
                    mk.snake_table_shape,
                    tail.num_strips - 2
                )));
            }
            if mk.snake_inputs.is_empty() {
                return Err(invalid("npu_decoder micro_kernel snake_inputs must not be empty"));
            }
            let mut seen_snake = std::collections::BTreeSet::new();
            for (idx, si) in mk.snake_inputs.iter().enumerate() {
                check_tensor_name(&format!("tail.micro_kernel.snake_inputs[{idx}].name"), &si.name)?;
                if si.name == mk.x_input {
                    return Err(invalid(format!(
                        "npu_decoder micro_kernel snake_inputs[{idx}].name {:?} collides with x_input",
                        si.name
                    )));
                }
                if !seen_snake.insert(si.name.as_str()) {
                    return Err(invalid(format!(
                        "duplicate npu_decoder micro_kernel snake input: {:?}",
                        si.name
                    )));
                }
                if si.row >= 2
                    || si.len == 0
                    || si.offset.checked_add(si.len).is_none_or(|end| end > cols)
                {
                    return Err(invalid(format!(
                        "invalid npu_decoder micro_kernel snake_inputs[{idx}]: row={} offset={} len={} (cols={cols})",
                        si.row, si.offset, si.len
                    )));
                }
            }
            mk.decode_snake_table()?;
        } else {
            if tail.output_shape != [1, 2, tail.stft_frames, self.freq_bins] {
                return Err(invalid(format!(
                    "npu_decoder.tail.output_shape={:?} != [1, 2, {}, {}]",
                    tail.output_shape, tail.stft_frames, self.freq_bins
                )));
            }
            check_tensor_elems("tail.output", &tail.output_shape)?;
            if tail.b4_freq_bins == 0
                || tail.num_strips == 0
                || tail.num_strips > 16
                || tail.strips.len() != tail.num_strips
            {
                return Err(invalid(format!(
                    "invalid npu_decoder.tail strips: num_strips={} len={} b4_freq_bins={}",
                    tail.num_strips,
                    tail.strips.len(),
                    tail.b4_freq_bins
                )));
            }
            let mut prev_out_hi = 0usize;
            let mut seen_names = std::collections::BTreeSet::new();
            for (idx, s) in tail.strips.iter().enumerate() {
                check_tensor_name(&format!("tail.strips[{idx}].input"), &s.input)?;
                if !seen_names.insert(s.input.as_str()) {
                    return Err(invalid(format!("duplicate npu_decoder tail strip input: {:?}", s.input)));
                }
                if s.b4_lo >= s.b4_hi || s.b4_hi > tail.b4_freq_bins {
                    return Err(invalid(format!(
                        "invalid strip[{idx}] b4 range [{}..{}) for b4_freq_bins={}",
                        s.b4_lo, s.b4_hi, tail.b4_freq_bins
                    )));
                }
                if s.out_lo != prev_out_hi || s.out_lo >= s.out_hi || s.out_hi > self.freq_bins {
                    return Err(invalid(format!(
                        "invalid/overlapping strip[{idx}] out range [{}..{}) (expected start {prev_out_hi}, max {})",
                        s.out_lo, s.out_hi, self.freq_bins
                    )));
                }
                check_tensor_elems(
                    &format!("tail.strips[{idx}]"),
                    &[1, b4_c, tail.stft_frames, s.b4_hi - s.b4_lo],
                )?;
                prev_out_hi = s.out_hi;
            }
            if prev_out_hi != self.freq_bins {
                return Err(invalid(format!(
                    "npu_decoder tail strips end at {prev_out_hi} != freq_bins={}",
                    self.freq_bins
                )));
            }
        }
        Ok(())
    }
}

/// Active latent-to-STFT decoder backend choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoderBackendChoice {
    Npu,
    Vulkan,
}

/// Resolve the decoder backend from `ACE_DECODER_BACKEND` (`auto`/unset, `npu`, `vulkan`).
pub fn resolve_decoder_backend_with_env(
    cfg: &AceConfig,
    bundle_dir: &Path,
    env_override: Option<&str>,
) -> Result<DecoderBackendChoice, TtsError> {
    let raw = env_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    match raw.as_deref() {
        None | Some("auto") => {
            if cfg
                .npu_decoder
                .as_ref()
                .is_some_and(|m| m.has_bundle_files(bundle_dir, cfg.flat_layout))
            {
                Ok(DecoderBackendChoice::Npu)
            } else {
                Ok(DecoderBackendChoice::Vulkan)
            }
        }
        Some("vulkan") => Ok(DecoderBackendChoice::Vulkan),
        Some("npu") => {
            let meta = cfg
                .npu_decoder
                .as_ref()
                .ok_or_else(|| invalid("ACE_DECODER_BACKEND=npu requested, but bundle lacks ace_bundle.npu_decoder"))?;
            if !meta.has_bundle_files(bundle_dir, cfg.flat_layout) {
                return Err(invalid("ACE_DECODER_BACKEND=npu requested, but dec_pre/dec_front/dec_tail files are missing"));
            }
            Ok(DecoderBackendChoice::Npu)
        }
        Some(other) => Err(invalid(format!(
            "unsupported ACE_DECODER_BACKEND={other:?} (expected auto, npu, or vulkan)"
        ))),
    }
}

/// Resolve decoder backend using live `ACE_DECODER_BACKEND` environment variable.
pub fn resolve_decoder_backend(cfg: &AceConfig, bundle_dir: &Path) -> Result<DecoderBackendChoice, TtsError> {
    let raw = std::env::var("ACE_DECODER_BACKEND").ok();
    resolve_decoder_backend_with_env(cfg, bundle_dir, raw.as_deref())
}

/// Runtime configuration for an ACE Music Flash bundle.
#[derive(Debug, Clone, PartialEq)]
pub struct AceConfig {
    pub backend_id: String,
    pub target: String,
    pub capacity: usize,
    pub frames: usize,
    pub prefill: usize,
    pub prompt_len: usize,
    pub lyrics_len: usize,
    pub dit_seq: usize,
    pub loop_depth: usize,
    pub dit_steps: usize,
    pub dit_cache: u32,
    pub tokens: usize,
    pub varlen: bool,
    pub prompt_max: usize,
    pub lyrics_max: usize,
    pub text_budget: usize,
    pub flat_layout: bool,
    pub model_fp: Option<[u8; 16]>,
    pub dspark: Option<DsparkMeta>,
    pub short_dit: Option<ShortDitMeta>,
    pub npu_decoder: Option<NpuDecoderMeta>,
    pub render_profiles: RenderProfiles,
    pub solver_override: Option<crate::flow::FlowSolverSpec>,
}

#[derive(Debug, Deserialize)]
struct ManifestDto {
    target: String,
    capacity: usize,
    frames: usize,
    prefill: usize,
    #[serde(default)] prompt_len: usize,
    #[serde(default)] lyrics_len: usize,
    dit_seq: usize,
    // Legacy fields accepted and ignored for backward compatibility with existing manifests.
    #[serde(default, rename = "include_decoder")] _include_decoder: Option<bool>,
    #[serde(default)] decoder_backend: Option<String>,
    #[serde(default)] loop_depth: Option<usize>,
    #[serde(default)] dit_steps: Option<usize>,
    #[serde(default)] dit_cache: Option<u32>,
    #[serde(default)] tokens: Option<usize>,
    #[serde(default)] varlen: bool,
    #[serde(default)] prompt_max: Option<usize>,
    #[serde(default)] lyrics_max: Option<usize>,
    #[serde(default)] text_budget: Option<usize>,
    #[serde(default, rename = "dit_masked")] _dit_masked: bool,
    #[serde(default, rename = "front_split")] _front_split: bool,
    #[serde(default)] layout: Option<String>,
    #[serde(default)] dspark: Option<DsparkMeta>,
    #[serde(default)] short_dit: Option<ShortDitMeta>,
    #[serde(default)] npu_decoder: Option<NpuDecoderMeta>,
    #[serde(default)] render_profiles: RenderProfiles,
}

#[derive(Debug, Deserialize)]
struct AccelBundleDto {
    model_fp: String,
    #[serde(default)] backend_id: Option<String>,
    #[serde(default)] compile_options: Option<AccelCompileOpts>,
    #[serde(default)] target_tag: Option<String>,
    ace_bundle: AceBundleMeta,
}
#[derive(Debug, Deserialize)]
struct AccelCompileOpts {
    #[serde(default)] htp_arch: Option<String>,
    #[serde(default)] lm_max_seq: Option<usize>,
}
#[derive(Debug, Deserialize)]
struct AceBundleMeta {
    #[serde(default)] varlen: bool,
    capacity: usize, frames: usize, prompt_max: usize, lyrics_max: usize, text_budget: usize,
    dit_seq: usize, prefill: usize,
    // Legacy fields accepted and ignored for backward compatibility with existing manifests.
    #[serde(default, rename = "dit_masked")] _dit_masked: bool,
    #[serde(default, rename = "front_split")] _front_split: bool,
    #[serde(default, rename = "include_decoder")] _include_decoder: Option<bool>,
    #[serde(default)] decoder_backend: Option<String>,
    #[serde(default)] dspark: Option<DsparkMeta>, #[serde(default)] short_dit: Option<ShortDitMeta>,
    #[serde(default)] npu_decoder: Option<NpuDecoderMeta>,
    #[serde(default)] render_profiles: RenderProfiles,
}

fn validate_legacy_decoder_backend(backend: Option<&str>, backend_id: &str) -> Result<(), TtsError> {
    let Some(b) = backend else {
        return Ok(());
    };
    if backend_id == "qnn" {
        return if matches!(b, "qnn" | "vulkan") {
            Ok(())
        } else {
            Err(invalid(format!("unsupported decoder_backend: {b:?}")))
        };
    }
    if b == "vulkan" || b == backend_id {
        return Ok(());
    }
    if let Some(suffix) = b.strip_prefix(backend_id).and_then(|rest| rest.strip_prefix('_')) {
        if !suffix.is_empty()
            && suffix
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
        {
            return Ok(());
        }
    }
    Err(invalid(format!("unsupported decoder_backend: {b:?}")))
}

impl AceConfig {
    pub fn from_manifest_json(json: &str) -> Result<Self, TtsError> {
        let value: serde_json::Value = serde_json::from_str(json).map_err(|e| invalid(format!("bad manifest JSON: {e}")))?;
        let cfg = if value.get("ace_bundle").is_some() {
            let d: AccelBundleDto = serde_json::from_value(value).map_err(|e| invalid(format!("bad accel_bundle_manifest: {e}")))?;
            let backend_id = match d.backend_id.as_deref() {
                Some(id) => {
                    if !voice_hal::plugin_abi::is_valid_backend_id(id) {
                        return Err(invalid(format!("invalid accel bundle backend_id: {id:?}")));
                    }
                    id.to_string()
                }
                None => match d.target_tag.as_deref() {
                    Some(tag) => {
                        if !voice_hal::plugin_abi::is_valid_target_tag(tag) {
                            return Err(invalid(format!("invalid accel bundle target_tag: {tag:?}")));
                        }
                        tag.split(':').next().unwrap_or("qnn").to_string()
                    }
                    None => "qnn".to_string(),
                },
            };
            let fp = Some(parse_model_fp_hex(&d.model_fp)?);
            let b = d.ace_bundle;
            let target = if backend_id == "qnn" {
                let co = d.compile_options.as_ref().ok_or_else(|| invalid("missing compile_options"))?;
                let htp = co.htp_arch.clone().ok_or_else(|| invalid("missing compile_options.htp_arch"))?;
                parse_target_arch(&htp)?;
                if d.target_tag.as_deref().is_some_and(|t| t != format!("qnn:{htp}")) {
                    return Err(invalid(format!("target_tag disagrees with htp_arch {htp}")));
                }
                htp
            } else {
                if d.compile_options.as_ref().and_then(|co| co.htp_arch.as_deref()).is_some() {
                    return Err(invalid(format!("{backend_id} bundle must not specify compile_options.htp_arch")));
                }
                let tag = d.target_tag.as_deref().ok_or_else(|| {
                    invalid(format!("{backend_id} bundle requires target_tag"))
                })?;
                if !voice_hal::plugin_abi::is_valid_target_tag(tag) {
                    return Err(invalid(format!("invalid target_tag: {tag:?}")));
                }
                let (tag_backend, tag_target) = tag.split_once(':').ok_or_else(|| {
                    invalid(format!("invalid target_tag: {tag:?}"))
                })?;
                if tag_backend != backend_id || tag_target.is_empty() {
                    return Err(invalid(format!(
                        "target_tag {tag:?} does not match backend_id {backend_id:?}"
                    )));
                }
                tag_target.to_string()
            };
            if d.compile_options.as_ref().and_then(|co| co.lm_max_seq).is_some_and(|m| m != b.capacity) {
                return Err(invalid("compile_options.lm_max_seq disagrees with ace_bundle.capacity"));
            }
            validate_legacy_decoder_backend(b.decoder_backend.as_deref(), &backend_id)?;
            let render_profiles = b.render_profiles;
            Self {
                backend_id, target, capacity: b.capacity, frames: b.frames, prefill: b.prefill,
                prompt_len: b.prompt_max, lyrics_len: b.lyrics_max, dit_seq: b.dit_seq,
                loop_depth: 2, dit_steps: 15, dit_cache: 0, tokens: b.frames,
                varlen: b.varlen, prompt_max: b.prompt_max, lyrics_max: b.lyrics_max,
                text_budget: b.text_budget,
                flat_layout: true, model_fp: fp, dspark: b.dspark, short_dit: b.short_dit,
                npu_decoder: b.npu_decoder,
                render_profiles, solver_override: None,
            }
        } else {
            let dto: ManifestDto = serde_json::from_value(value).map_err(|e| invalid(format!("bad manifest JSON: {e}")))?;
            let flat_layout = match dto.layout.as_deref() {
                Some("flat") => true,
                Some("nested") | None => false,
                Some(o) => return Err(invalid(format!("unsupported bundle layout: {o:?}"))),
            };
            parse_target_arch(&dto.target)?;
            validate_legacy_decoder_backend(dto.decoder_backend.as_deref(), "qnn")?;
            let render_profiles = dto.render_profiles;
            let (p_max, l_max) = (dto.prompt_max.unwrap_or(if dto.varlen { dto.prompt_len } else { 0 }), dto.lyrics_max.unwrap_or(if dto.varlen { dto.lyrics_len } else { 0 }));
            Self {
                backend_id: "qnn".to_string(), target: dto.target, capacity: dto.capacity, frames: dto.frames, prefill: dto.prefill,
                prompt_len: if dto.prompt_len > 0 { dto.prompt_len } else { p_max },
                lyrics_len: if dto.lyrics_len > 0 { dto.lyrics_len } else { l_max },
                dit_seq: dto.dit_seq,
                loop_depth: dto.loop_depth.unwrap_or(2), dit_steps: dto.dit_steps.unwrap_or(15),
                dit_cache: dto.dit_cache.unwrap_or(0), tokens: dto.tokens.unwrap_or(dto.frames),
                varlen: dto.varlen, prompt_max: p_max, lyrics_max: l_max, text_budget: dto.text_budget.unwrap_or(0),
                flat_layout, model_fp: None,
                dspark: dto.dspark, short_dit: dto.short_dit, npu_decoder: dto.npu_decoder,
                render_profiles, solver_override: None,
            }
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Discover `accel_bundle_manifest.json` (flat) first, then `bundle_manifest.json` (nested).
    pub fn from_bundle_dir(dir: &Path) -> Result<Self, TtsError> {
        for name in ["accel_bundle_manifest.json", "bundle_manifest.json"] {
            let p = dir.join(name);
            if p.is_file() { return Self::from_manifest_path(&p); }
        }
        Err(invalid(format!("no ACE manifest found in {}", dir.display())))
    }

    pub fn from_manifest_path(path: &Path) -> Result<Self, TtsError> {
        let text = std::fs::read_to_string(path).map_err(|e| invalid(format!("read {}: {e}", path.display())))?;
        Self::from_manifest_json(&text)
    }

    pub fn validate(&self) -> Result<(), TtsError> {
        if !voice_hal::plugin_abi::is_valid_backend_id(&self.backend_id) {
            return Err(invalid(format!("invalid backend_id: {:?}", self.backend_id)));
        }
        let expected_tag = self.expected_target_tag();
        if !voice_hal::plugin_abi::is_valid_target_tag(&expected_tag) {
            return Err(invalid(format!("invalid target_tag: {expected_tag:?}")));
        }
        if self.backend_id == "qnn" {
            parse_target_arch(&self.target)?;
        }
        if !(MIN_CAPACITY..=MAX_CAPACITY).contains(&self.capacity) {
            return Err(invalid(format!("capacity {} out of range", self.capacity)));
        }
        if self.frames == 0 || (self.prefill != 8 && self.prefill != 16) || self.prefill > self.capacity {
            return Err(invalid("invalid frames or prefill"));
        }
        let expected_seq = if self.varlen {
            if self.prompt_max == 0 || self.lyrics_max == 0 || self.text_budget == 0 || self.capacity <= self.frames {
                return Err(invalid("invalid varlen dimensions (need positive budgets and capacity > frames)"));
            }
            self.text_budget.checked_add(2).and_then(|v| v.checked_add(self.frames))
        } else {
            if self.prompt_len == 0 || self.lyrics_len == 0 {
                return Err(invalid("frames, prompt_len, and lyrics_len must be > 0"));
            }
            2usize.checked_add(self.prompt_len).and_then(|v| v.checked_add(self.lyrics_len)).and_then(|v| v.checked_add(self.frames))
        }.ok_or_else(|| invalid("dit_seq overflow"))?;
        if self.dit_seq != expected_seq {
            return Err(invalid(format!("dit_seq {} != expected {expected_seq}", self.dit_seq)));
        }
        self.dit_seq.checked_mul(DIT_HIDDEN_DIM).filter(|&n| n <= MAX_TENSOR_LEN)
            .ok_or_else(|| invalid("dit_seq * DIT_HIDDEN_DIM overflow or exceeds MAX_TENSOR_LEN"))?;
        for (label, len, dim) in [
            ("prompt_max * TEXT_DIM", self.prompt_max, TEXT_DIM),
            ("prompt_max * DIT_HIDDEN_DIM", self.prompt_max, DIT_HIDDEN_DIM),
            ("lyrics_max * TEXT_DIM", self.lyrics_max, TEXT_DIM),
            ("lyrics_max * DIT_HIDDEN_DIM", self.lyrics_max, DIT_HIDDEN_DIM),
        ] {
            len.checked_mul(dim).filter(|&n| n <= MAX_TENSOR_LEN)
                .ok_or_else(|| invalid(format!("{label} overflow or exceeds MAX_TENSOR_LEN")))?;
        }
        if (self.loop_depth != 1 && self.loop_depth != 2) || self.dit_steps == 0 || self.dit_steps > crate::flow::MAX_DIT_STEPS || !matches!(self.dit_cache, 0 | 3 | 4) || self.tokens == 0 || self.tokens > self.capacity {
            return Err(invalid("invalid runtime parameter in AceConfig"));
        }
        self.render_profiles.validate()?;
        self.effective_solver()?;
        if let Some(ref ds) = self.dspark {
            ds.validate(self.capacity)?;
        }
        if let Some(ref sd) = self.short_dit {
            sd.validate(self)?;
        }
        if let Some(ref nd) = self.npu_decoder {
            nd.validate()?;
        }
        Ok(())
    }

    /// Return the validated active [`FlowSolverSpec`]: `solver_override` if set, otherwise mapped
    /// from legacy `(dit_steps, dit_cache)`.
    pub fn effective_solver(&self) -> Result<crate::flow::FlowSolverSpec, TtsError> {
        let spec = match &self.solver_override {
            Some(s) => s.clone(),
            None => crate::flow::FlowSolverSpec::from_legacy(self.dit_steps, self.dit_cache)?,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Apply an optional semantic [`QualityProfile`] from `self.render_profiles`, followed by
    /// optional raw `(loop_depth, dit_steps, dit_cache)` overrides (which always take precedence).
    pub fn apply_profile_and_overrides(
        &mut self,
        quality_profile: Option<crate::flow::QualityProfile>,
        loop_depth: Option<usize>,
        dit_steps: Option<usize>,
        dit_cache: Option<u32>,
    ) -> Result<(), TtsError> {
        if let Some(tier) = quality_profile {
            let prof = self.render_profiles.get(tier);
            self.loop_depth = prof.loop_depth;
            self.dit_steps = prof.dit_steps;
            self.solver_override = Some(prof.solver());
        }
        if let Some(d) = loop_depth {
            self.loop_depth = d;
        }
        match (dit_steps, dit_cache) {
            (opt_s, Some(c)) => {
                let steps = opt_s.unwrap_or(self.dit_steps);
                let spec = crate::flow::FlowSolverSpec::from_legacy(steps, c)?;
                self.dit_steps = steps;
                self.dit_cache = c;
                self.solver_override = Some(spec);
            }
            (Some(s), None) => {
                self.dit_steps = s;
                if let Some(ref mut spec) = self.solver_override {
                    if let crate::flow::TimeGrid::Explicit { ref timesteps } = spec.grid {
                        if timesteps.len().checked_sub(1) != Some(s) {
                            return Err(TtsError::InvalidArgument(format!(
                                "cannot override dit_steps={s} on explicit time grid with {} steps (requires explicit dit_cache override)",
                                timesteps.len().saturating_sub(1),
                            )));
                        }
                    }
                    spec.steps = s;
                }
            }
            (None, None) => {}
        }
        Ok(())
    }

    /// Bind this runtime config to the opened `.qtts` container's fingerprint and varlen dims.
    pub fn verify_against_assets(&self, assets: &crate::assets::AceAssets) -> Result<(), TtsError> {
        self.validate()?;
        if (self.flat_layout || self.model_fp.is_some()) && self.model_fp != Some(assets.model_fp()) {
            return Err(invalid("bundle model_fp missing or does not match .qtts container"));
        }
        let (cfg_dims, q_dims) = ((self.capacity, self.frames, self.prompt_max, self.lyrics_max, self.text_budget), assets.dims_tuple());
        if cfg_dims != q_dims { return Err(invalid(format!("bundle varlen dims {cfg_dims:?} != .qtts dims {q_dims:?}"))); }
        Ok(())
    }

    pub fn target_arch(&self) -> Result<u16, TtsError> {
        if self.backend_id != "qnn" {
            return Err(invalid(format!(
                "target_arch is only defined for backend_id=\"qnn\", got {:?}",
                self.backend_id
            )));
        }
        parse_target_arch(&self.target)
    }
    /// Expected accelerator `backend_id` for this configuration (e.g. `"qnn"`).
    pub fn expected_backend_id(&self) -> &str {
        &self.backend_id
    }
    /// Expected accelerator `target_tag` for this configuration (e.g. `"qnn:v79"`).
    pub fn expected_target_tag(&self) -> String {
        format!("{}:{}", self.backend_id, self.target)
    }
    /// Verify that an injected [`voice_runtime::AccelBackend`] matches this config's expected
    /// backend ID and target tag before opening any subgraphs.
    pub fn verify_against_backend(&self, backend: &dyn voice_runtime::AccelBackend) -> Result<(), TtsError> {
        let exp_tag = self.expected_target_tag();
        if backend.backend_id() != self.backend_id || backend.target().as_str() != exp_tag {
            return Err(TtsError::InvalidArgument(format!(
                "ACE config expects backend={:?} target={exp_tag:?}, got backend={:?} target={:?}",
                self.backend_id, backend.backend_id(), backend.target().as_str(),
            )));
        }
        Ok(())
    }
    pub fn ctrl_width(&self) -> Result<usize, TtsError> { ctrl_width(self.capacity, self.prefill.max(16)) }
    pub fn dspark_ctrl_width(&self) -> Result<usize, TtsError> {
        let ds = self.dspark.as_ref().ok_or_else(|| invalid("bundle does not declare dspark metadata"))?;
        dspark_ctrl_width(self.capacity, ds.block_size)
    }
    pub fn condition_floats(&self) -> Result<usize, TtsError> { expected_condition_floats(self.prompt_len, self.lyrics_len, self.frames) }
    pub fn dit_prefix(&self) -> usize { self.dit_seq.saturating_sub(self.frames) }
    pub fn window_secs(&self) -> f64 { self.tokens as f64 / 25.0 }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
