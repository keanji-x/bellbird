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
    pub markov_asset: Option<String>,
}

impl DsparkMeta {
    pub fn validate(&self, capacity: usize) -> Result<(), TtsError> {
        if self.block_size != 8 || self.verify_n != 8 || self.verify_n > capacity {
            return Err(invalid(format!("unsupported dspark block_size={} verify_n={} for capacity={capacity} (requires 8/8)", self.block_size, self.verify_n)));
        }
        if self.layers != 5 || self.kv_heads != 2 || self.head_dim != 256 || self.width != 2048 {
            return Err(invalid("unsupported dspark architecture dims (requires layers=5 kv_heads=2 head_dim=256 width=2048)"));
        }
        dspark_ctrl_width(capacity, self.block_size)?;
        if self.append_seq.unwrap_or(1) != 1 {
            return Err(invalid(format!("unsupported dspark append_seq={:?} (requires 1 for partial commits)", self.append_seq)));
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
    /// Subgraph IDs `[pre, front, tail]` for the 3rd resident NPU group.
    pub fn subgraph_ids(&self) -> [&str; 3] {
        [
            self.pre.subgraph.as_str(),
            self.front.subgraph.as_str(),
            self.tail.subgraph.as_str(),
        ]
    }

    /// Return `true` if all three compiled NPU decoder subgraphs and their audit files exist.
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

        // Enforce exact ace-v5 schema v1 geometry (fail closed on drifted halos, widths, or strips).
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
        let b4_c = front.output_shape[1];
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
    pub target: String,
    pub capacity: usize,
    pub frames: usize,
    pub prefill: usize,
    pub prompt_len: usize,
    pub lyrics_len: usize,
    pub dit_seq: usize,
    pub include_decoder: bool,
    pub loop_depth: usize,
    pub dit_steps: usize,
    pub dit_cache: u32,
    pub tokens: usize,
    pub varlen: bool,
    pub prompt_max: usize,
    pub lyrics_max: usize,
    pub text_budget: usize,
    pub dit_masked: bool,
    pub front_split: bool,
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
    #[serde(default)] include_decoder: Option<bool>,
    #[serde(default)] decoder_backend: Option<String>,
    #[serde(default)] loop_depth: Option<usize>,
    #[serde(default)] dit_steps: Option<usize>,
    #[serde(default)] dit_cache: Option<u32>,
    #[serde(default)] tokens: Option<usize>,
    #[serde(default)] varlen: bool,
    #[serde(default)] prompt_max: Option<usize>,
    #[serde(default)] lyrics_max: Option<usize>,
    #[serde(default)] text_budget: Option<usize>,
    #[serde(default)] dit_masked: bool,
    #[serde(default)] front_split: bool,
    #[serde(default)] layout: Option<String>,
    #[serde(default)] dspark: Option<DsparkMeta>,
    #[serde(default)] short_dit: Option<ShortDitMeta>,
    #[serde(default)] npu_decoder: Option<NpuDecoderMeta>,
    #[serde(default)] render_profiles: RenderProfiles,
}

#[derive(Debug, Deserialize)]
struct AccelBundleDto {
    model_fp: String,
    compile_options: AccelCompileOpts,
    #[serde(default)] target_tag: Option<String>,
    ace_bundle: AceBundleMeta,
}
#[derive(Debug, Deserialize)]
struct AccelCompileOpts { htp_arch: String, #[serde(default)] lm_max_seq: Option<usize> }
#[derive(Debug, Deserialize)]
struct AceBundleMeta {
    #[serde(default)] varlen: bool,
    capacity: usize, frames: usize, prompt_max: usize, lyrics_max: usize, text_budget: usize,
    dit_seq: usize, prefill: usize,
    #[serde(default)] dit_masked: bool, #[serde(default)] front_split: bool,
    #[serde(default)] include_decoder: Option<bool>, #[serde(default)] decoder_backend: Option<String>,
    #[serde(default)] dspark: Option<DsparkMeta>, #[serde(default)] short_dit: Option<ShortDitMeta>,
    #[serde(default)] npu_decoder: Option<NpuDecoderMeta>,
    #[serde(default)] render_profiles: RenderProfiles,
}

fn resolve_decoder(explicit: Option<bool>, backend: Option<&str>) -> Result<bool, TtsError> {
    match (explicit, backend) {
        (Some(v), _) => Ok(v),
        (None, Some("qnn")) => Ok(true),
        (None, Some("vulkan")) | (None, None) => Ok(false),
        (None, Some(other)) => Err(invalid(format!("unsupported decoder_backend: {other:?}"))),
    }
}

impl AceConfig {
    pub fn from_manifest_json(json: &str) -> Result<Self, TtsError> {
        let value: serde_json::Value = serde_json::from_str(json).map_err(|e| invalid(format!("bad manifest JSON: {e}")))?;
        let cfg = if value.get("ace_bundle").is_some() {
            let d: AccelBundleDto = serde_json::from_value(value).map_err(|e| invalid(format!("bad accel_bundle_manifest: {e}")))?;
            let (fp, target, b) = (Some(parse_model_fp_hex(&d.model_fp)?), d.compile_options.htp_arch, d.ace_bundle);
            if d.target_tag.as_deref().is_some_and(|t| t != format!("qnn:{target}")) {
                return Err(invalid(format!("target_tag disagrees with htp_arch {target}")));
            }
            if d.compile_options.lm_max_seq.is_some_and(|m| m != b.capacity) {
                return Err(invalid("compile_options.lm_max_seq disagrees with ace_bundle.capacity"));
            }
            let render_profiles = b.render_profiles;
            Self {
                target, capacity: b.capacity, frames: b.frames, prefill: b.prefill,
                prompt_len: b.prompt_max, lyrics_len: b.lyrics_max, dit_seq: b.dit_seq,
                include_decoder: resolve_decoder(b.include_decoder, b.decoder_backend.as_deref())?,
                loop_depth: 2, dit_steps: 15, dit_cache: 0, tokens: b.frames,
                varlen: b.varlen, prompt_max: b.prompt_max, lyrics_max: b.lyrics_max,
                text_budget: b.text_budget, dit_masked: b.dit_masked, front_split: b.front_split,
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
            let render_profiles = dto.render_profiles;
            let (p_max, l_max) = (dto.prompt_max.unwrap_or(if dto.varlen { dto.prompt_len } else { 0 }), dto.lyrics_max.unwrap_or(if dto.varlen { dto.lyrics_len } else { 0 }));
            Self {
                target: dto.target, capacity: dto.capacity, frames: dto.frames, prefill: dto.prefill,
                prompt_len: if dto.prompt_len > 0 { dto.prompt_len } else { p_max },
                lyrics_len: if dto.lyrics_len > 0 { dto.lyrics_len } else { l_max },
                dit_seq: dto.dit_seq, include_decoder: resolve_decoder(dto.include_decoder, dto.decoder_backend.as_deref())?,
                loop_depth: dto.loop_depth.unwrap_or(2), dit_steps: dto.dit_steps.unwrap_or(15),
                dit_cache: dto.dit_cache.unwrap_or(0), tokens: dto.tokens.unwrap_or(dto.frames),
                varlen: dto.varlen, prompt_max: p_max, lyrics_max: l_max, text_budget: dto.text_budget.unwrap_or(0),
                dit_masked: dto.dit_masked, front_split: dto.front_split, flat_layout, model_fp: None,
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
        parse_target_arch(&self.target)?;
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

    pub fn target_arch(&self) -> Result<u16, TtsError> { parse_target_arch(&self.target) }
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
mod tests {
    use super::*;

    fn manifest_json(target: &str, cap: usize, frames: usize, prefill: usize, p: usize, l: usize, backend: &str) -> String {
        let dit_seq = 2 + p + l + frames;
        format!(
            r#"{{"target":"{target}","capacity":{cap},"frames":{frames},"prefill":{prefill},"prompt_len":{p},"lyrics_len":{l},"dit_seq":{dit_seq},"decoder_backend":"{backend}"}}"#
        )
    }

    #[test]
    fn parses_v79_short_and_v75_long_manifests() {
        let s = AceConfig::from_manifest_json(&manifest_json("v79", 328, 128, 16, 122, 27, "vulkan")).unwrap();
        assert_eq!((s.target_arch().unwrap(), s.ctrl_width().unwrap(), s.tokens), (79, 512, 128));
        assert!(!s.include_decoder);
        assert_eq!(s.condition_floats().unwrap(), 6058 * 128);

        let l = AceConfig::from_manifest_json(&manifest_json("v75", 1104, 768, 8, 147, 91, "qnn")).unwrap();
        assert_eq!((l.target_arch().unwrap(), l.ctrl_width().unwrap(), l.dit_prefix()), (75, 1280, 240));
        assert!(l.include_decoder);
        assert_eq!(l.condition_floats().unwrap(), 768 * 4864 + 256 + 238 * 1024);
    }

    #[test]
    fn rejects_invalid_manifest_configs() {
        for json in [
            manifest_json("v0", 328, 128, 16, 122, 27, "vulkan"),
            manifest_json("sm8750", 328, 128, 16, 122, 27, "vulkan"),
            manifest_json("v79", 24577, 128, 16, 122, 27, "vulkan"),
            manifest_json("v79", 7, 4, 8, 1, 1, "vulkan"),
            manifest_json("v79", 12, 4, 16, 1, 1, "vulkan"),
            manifest_json("v79", 328, 0, 16, 122, 27, "vulkan"),
            manifest_json("v79", 328, 128, 16, 0, 27, "vulkan"),
            manifest_json("v79", 328, 128, 16, 122, 27, "metal"),
            r#"{"target":"v79","capacity":328,"frames":128,"prefill":16,"prompt_len":122,"lyrics_len":27,"dit_seq":280}"#.into(),
        ] {
            assert!(AceConfig::from_manifest_json(&json).is_err(), "expected err: {json}");
        }
        let mut c = AceConfig::from_manifest_json(&manifest_json("v79", 328, 128, 16, 122, 27, "vulkan")).unwrap();
        for f in [
            (|x: &mut AceConfig| x.loop_depth = 3) as fn(&mut AceConfig),
            |x| x.dit_steps = 0,
            |x| x.dit_cache = 1,
            |x| x.dit_cache = 2,
            |x| x.dit_cache = 5,
            |x| x.tokens = 329,
        ] {
            let mut bad = c.clone();
            f(&mut bad);
            assert!(bad.validate().is_err());
        }
        for mode in [0, 3, 4] {
            let mut ok = c.clone();
            ok.dit_cache = mode;
            assert!(ok.validate().is_ok(), "dit_cache={mode} should be valid");
        }
        let mut ok_max_steps = c.clone();
        ok_max_steps.dit_steps = crate::flow::MAX_DIT_STEPS;
        assert!(ok_max_steps.validate().is_ok());
        for bad_steps in [crate::flow::MAX_DIT_STEPS + 1, usize::MAX] {
            let mut bad = c.clone();
            bad.dit_steps = bad_steps;
            assert!(bad.validate().is_err(), "dit_steps={bad_steps} should be rejected");
        }
        c.include_decoder = true;
        assert!(c.validate().is_ok());
    }

    #[test]
    fn pack_recurrent_seq_pos_boundaries() {
        assert_eq!(pack_recurrent_seq_pos(0, 0).unwrap(), 0);
        assert_eq!(pack_recurrent_seq_pos(0, 0x00FF_FFFF).unwrap(), 0x00FF_FFFF);
        assert_eq!(pack_recurrent_seq_pos(3, 0).unwrap(), 0x0300_0000);
        assert_eq!(pack_recurrent_seq_pos(3, 0x00FF_FFFF).unwrap(), 0x03FF_FFFF);
        assert!(pack_recurrent_seq_pos(4, 0).is_err());
        assert!(pack_recurrent_seq_pos(255, 0).is_err());
        assert!(pack_recurrent_seq_pos(0, 0x0100_0000).is_err());
        assert!(pack_recurrent_seq_pos(3, 0x0100_0000).is_err());
    }

    #[test]
    fn ctrl_width_and_condition_floats_match_python() {
        assert_eq!((ctrl_width(328, 16).unwrap(), ctrl_width(1104, 16).unwrap(), ctrl_width(8, 8).unwrap()), (512, 1280, 128));
        assert!(ctrl_width(7, 8).is_err() && ctrl_width(24577, 16).is_err() && ctrl_width(328, 0).is_err());
        assert_eq!(expected_condition_floats(122, 27, 128).unwrap(), 6058 * 128);
        assert_eq!(expected_condition_floats(147, 91, 768).unwrap(), 768 * 4864 + 256 + 238 * 1024);
        assert!(expected_condition_floats(0, 27, 128).is_err() && expected_condition_floats(usize::MAX, 1, 1).is_err());
    }

    #[test]
    fn parses_flat_varlen_manifest_and_dir_discovery() {
        let fp = "0123456789abcdef0123456789abcdef";
        let flat = format!(
            r#"{{"schema_version":1,"model_fp":"{fp}","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v79","lm_max_seq":2048}},"ace_bundle":{{"varlen":true,"capacity":2048,"frames":768,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":1280,"prefill":16,"dit_masked":true,"front_split":true,"decoder_backend":"vulkan"}}}}"#
        );
        let v = AceConfig::from_manifest_json(&flat).unwrap();
        assert!(v.varlen && v.dit_masked && v.front_split && v.flat_layout && !v.include_decoder);
        assert_eq!((v.capacity, v.frames, v.prompt_max, v.lyrics_max, v.text_budget, v.dit_seq, v.dit_prefix()), (2048, 768, 256, 384, 510, 1280, 512));
        assert_eq!(v.model_fp.unwrap()[0], 0x01);
        for bad in [
            r#"{"target":"v79","capacity":768,"frames":768,"prefill":16,"dit_seq":1280,"varlen":true,"prompt_max":256,"lyrics_max":384,"text_budget":510}"#,
            r#"{"target":"v79","capacity":2048,"frames":768,"prefill":16,"dit_seq":1280,"varlen":true,"prompt_max":256,"lyrics_max":384,"text_budget":0}"#,
            r#"{"model_fp":"BAD","compile_options":{"htp_arch":"v79","lm_max_seq":2048},"ace_bundle":{"varlen":true,"capacity":2048,"frames":768,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":1280,"prefill":16}}"#,
            r#"{"model_fp":"0123456789abcdef0123456789abcdef","compile_options":{"htp_arch":"v79","lm_max_seq":1024},"ace_bundle":{"varlen":true,"capacity":2048,"frames":768,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":1280,"prefill":16}}"#,
        ] {
            assert!(AceConfig::from_manifest_json(bad).is_err(), "{bad}");
        }
        let tmp = crate::TempTestDir::new("cfg_dir");
        std::fs::write(tmp.0.join("bundle_manifest.json"), manifest_json("v75", 328, 128, 16, 122, 27, "vulkan")).unwrap();
        assert!(!AceConfig::from_bundle_dir(&tmp.0).unwrap().flat_layout);
        std::fs::write(tmp.0.join("accel_bundle_manifest.json"), &flat).unwrap();
        assert!(AceConfig::from_bundle_dir(&tmp.0).unwrap().flat_layout);

        // verify_against_assets enforces model_fp binding on flat bundles and all 5 varlen dims.
        let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("bind.qtts"), 8, 4, 16, 16, 24, [0xAB; 16]);
        let mut bind = AceConfig {
            target: "v79".into(), capacity: 8, frames: 4, prefill: 8, prompt_len: 16, lyrics_len: 16,
            dit_seq: 30, include_decoder: false, loop_depth: 2, dit_steps: 15, dit_cache: 0, tokens: 4,
            varlen: true, prompt_max: 16, lyrics_max: 16, text_budget: 24, dit_masked: true, front_split: true,
            flat_layout: true, model_fp: Some([0xAB; 16]), dspark: None, short_dit: None, npu_decoder: None,
            render_profiles: RenderProfiles::default(), solver_override: None,
        };
        assert!(bind.verify_against_assets(&assets).is_ok());
        for mutate in [
            (|c: &mut AceConfig| c.model_fp = None) as fn(&mut AceConfig),
            |c| c.model_fp = Some([0xCD; 16]),
            |c| { c.capacity = 9; },
            |c| { c.prompt_max = 15; },
            |c| { c.lyrics_max = 15; },
            |c| { c.text_budget = 23; c.dit_seq = 29; },
            |c| { c.frames = 3; c.dit_seq = 29; },
        ] {
            let mut bad = bind.clone();
            mutate(&mut bad);
            assert!(bad.verify_against_assets(&assets).is_err());
        }
        bind.capacity = 16;
        bind.prompt_max = 16;
        assert!(bind.verify_against_assets(&assets).is_err());
    }

    #[test]
    fn parses_and_validates_dspark_and_short_dit_metadata() {
        let fp = "0123456789abcdef0123456789abcdef";
        let v1 = format!(
            r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":2048}},"ace_bundle":{{"varlen":true,"capacity":2048,"frames":768,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":1280,"prefill":16,"dit_masked":true,"front_split":true}}}}"#
        );
        let c1 = AceConfig::from_manifest_json(&v1).unwrap();
        assert!(c1.dspark.is_none() && c1.short_dit.is_none() && c1.dspark_ctrl_width().is_err());

        let v2 = format!(
            r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":2048}},"ace_bundle":{{"varlen":true,"capacity":2048,"frames":768,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":1280,"prefill":16,"dit_masked":true,"front_split":true,"dspark":{{"block_size":8,"verify_n":8,"append_seq":1,"markov_asset":"dspark_markov.bin"}},"short_dit":{{"frames":128,"dit_seq":640}}}}}}"#
        );
        let c2 = AceConfig::from_manifest_json(&v2).unwrap();
        assert_eq!((c2.dspark_ctrl_width().unwrap(), c2.short_dit.as_ref().unwrap().frames, c2.dspark.as_ref().unwrap().layers), (2432, 128, 5));
        assert_eq!(dspark_ctrl_width(1104, 8).unwrap(), 1408);
        assert!(dspark_ctrl_width(0, 8).is_err() && dspark_ctrl_width(usize::MAX, 8).is_err());

        for bad in [
            v2.replace("\"block_size\":8", "\"block_size\":4"),
            v2.replace("\"verify_n\":8", "\"verify_n\":9"),
            v2.replace("\"append_seq\":1", "\"append_seq\":16"),
            v2.replace("\"append_seq\":1", "\"append_seq\":0"),
            v2.replace("\"verify_n\":8", "\"verify_n\":8,\"layers\":4"),
            v2.replace("\"verify_n\":8", "\"verify_n\":8,\"kv_heads\":4"),
            v2.replace("\"verify_n\":8", "\"verify_n\":8,\"head_dim\":128"),
            v2.replace("\"verify_n\":8", "\"verify_n\":8,\"width\":1024"),
            v2.replace("\"markov_asset\":\"dspark_markov.bin\"", "\"markov_asset\":\"../evil.bin\""),
            v2.replace("\"frames\":128", "\"frames\":769"),
            v2.replace("\"dit_seq\":640", "\"dit_seq\":641"),
        ] {
            assert!(AceConfig::from_manifest_json(&bad).is_err(), "expected err: {bad}");
        }
        // Fixed (non-varlen) short_dit requires exact 2 + prompt_len + lyrics_len + frames and frames >= 4.
        let fixed_ok = r#"{"target":"v79","capacity":328,"frames":256,"prefill":16,"prompt_len":10,"lyrics_len":20,"dit_seq":288,"short_dit":{"frames":128,"dit_seq":160}}"#;
        assert!(AceConfig::from_manifest_json(fixed_ok).is_ok());
        assert!(AceConfig::from_manifest_json(&fixed_ok.replace("\"dit_seq\":160", "\"dit_seq\":159")).is_err());
        assert!(AceConfig::from_manifest_json(&fixed_ok.replace("\"frames\":128,\"dit_seq\":160", "\"frames\":4,\"dit_seq\":36")).is_ok());
        assert!(AceConfig::from_manifest_json(&fixed_ok.replace("\"frames\":128,\"dit_seq\":160", "\"frames\":3,\"dit_seq\":35")).is_err());
        assert!(AceConfig::from_manifest_json(&fixed_ok.replace("\"frames\":128,\"dit_seq\":160", "\"frames\":2,\"dit_seq\":34")).is_err());
    }

    #[test]
    fn parses_and_validates_ace_v3_dual_text_short_dit() {
        let fp = "0123456789abcdef0123456789abcdef";
        let v3 = format!(
            r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"dit_masked":true,"front_split":true,"short_dit":{{"frames":256,"text_budget":126,"dit_seq":384}}}}}}"#
        );
        let c3 = AceConfig::from_manifest_json(&v3).unwrap();
        let sd = c3.short_dit.as_ref().unwrap();
        assert_eq!((sd.frames, sd.text_budget, sd.effective_text_budget(&c3), sd.dit_seq), (256, Some(126), 126, 384));

        // ace-v2 without short_dit.text_budget inherits cfg.text_budget.
        let v2_sd = ShortDitMeta { frames: 128, dit_seq: 640, text_budget: None };
        assert_eq!(v2_sd.effective_text_budget(&c3), 510);

        for bad in [
            v3.replace("\"text_budget\":126,\"dit_seq\":384", "\"text_budget\":0,\"dit_seq\":258"),
            v3.replace("\"text_budget\":126,\"dit_seq\":384", "\"text_budget\":511,\"dit_seq\":769"),
            v3.replace("\"text_budget\":126,\"dit_seq\":384", "\"text_budget\":126,\"dit_seq\":385"),
            // Non-varlen bundle with short_dit.text_budget must fail validation.
            r#"{"target":"v79","capacity":328,"frames":256,"prefill":16,"prompt_len":10,"lyrics_len":20,"dit_seq":288,"short_dit":{"frames":128,"text_budget":12,"dit_seq":160}}"#.to_string(),
        ] {
            assert!(AceConfig::from_manifest_json(&bad).is_err(), "expected err: {bad}");
        }
    }

    #[test]
    fn parses_validates_and_defaults_render_profiles_in_both_manifests() {
        use crate::flow::{FlowCachePolicy, QualityProfile, TimeGrid};

        // 1. Default recipes match PR #223 bit-for-bit when omitted.
        let fp = "0123456789abcdef0123456789abcdef";
        let old_accel = format!(
            r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16}}}}"#
        );
        let c_old = AceConfig::from_manifest_json(&old_accel).unwrap();
        let rp = &c_old.render_profiles;
        assert_eq!(rp.fast.loop_depth, 1);
        assert_eq!(rp.fast.dit_steps, 5);
        assert_eq!(rp.fast.grid, TimeGrid::Power { gamma: 1.4 });
        assert!(!rp.fast.rk2);
        assert_eq!(
            rp.fast.cache,
            FlowCachePolicy::TaylorSeerDit01 {
                min_steps: 4,
                skip_steps: vec![2],
                damp_d0: 0.75,
                damp_d1: 0.65,
            }
        );
        assert_eq!(rp.balanced.loop_depth, 2);
        assert_eq!(rp.balanced.dit_steps, 6);
        assert_eq!(rp.balanced.grid, TimeGrid::Power { gamma: 1.5 });
        assert!(!rp.balanced.rk2);
        assert_eq!(rp.balanced.cache, FlowCachePolicy::None {});
        assert_eq!(rp.studio.loop_depth, 2);
        assert_eq!(rp.studio.dit_steps, 15);
        assert_eq!(rp.studio.grid, TimeGrid::Uniform {});
        assert!(rp.studio.rk2);
        assert_eq!(rp.studio.cache, FlowCachePolicy::None {});

        // Round-trip serialization directly on domain types.
        let json = serde_json::to_string(rp).unwrap();
        let roundtrip: RenderProfiles = serde_json::from_str(&json).unwrap();
        assert_eq!(&roundtrip, rp);

        // 2. Partial override in accel_bundle_manifest.json keeps omitted tiers at default.
        let custom_accel = format!(
            r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"render_profiles":{{"fast":{{"loop_depth":1,"dit_steps":7,"grid":{{"type":"power","gamma":1.6}},"rk2":false,"cache":{{"type":"taylor_seer_dit01","min_steps":5,"skip_steps":[2,4],"damp_d0":0.8,"damp_d1":0.5}}}}}}}}}}"#
        );
        let c_accel = AceConfig::from_manifest_json(&custom_accel).unwrap();
        assert_eq!(c_accel.render_profiles.get(QualityProfile::Fast).dit_steps, 7);
        assert_eq!(
            c_accel.render_profiles.get(QualityProfile::Fast).grid,
            TimeGrid::Power { gamma: 1.6 }
        );
        assert_eq!(
            c_accel.render_profiles.get(QualityProfile::Fast).cache,
            FlowCachePolicy::TaylorSeerDit01 {
                min_steps: 5,
                skip_steps: vec![2, 4],
                damp_d0: 0.8,
                damp_d1: 0.5,
            }
        );
        assert_eq!(c_accel.render_profiles.balanced, RenderProfiles::default().balanced);
        assert_eq!(c_accel.render_profiles.studio, RenderProfiles::default().studio);

        // 3. bundle_manifest.json supports custom render_profiles including TimeGrid::Explicit.
        let custom_nested = r#"{"target":"v79","capacity":328,"frames":128,"prefill":16,"prompt_len":122,"lyrics_len":27,"dit_seq":279,"decoder_backend":"vulkan","render_profiles":{"fast":{"loop_depth":2,"dit_steps":4,"grid":{"type":"power","gamma":1.2},"rk2":false,"cache":{"type":"none"}},"balanced":{"loop_depth":1,"dit_steps":8,"grid":{"type":"uniform"},"rk2":true,"cache":{"type":"taylor_seer_dit01","min_steps":4,"skip_steps":[2],"damp_d0":0.75,"damp_d1":0.65}},"studio":{"loop_depth":2,"dit_steps":4,"grid":{"type":"explicit","timesteps":[1.0,0.7,0.4,0.15,0.0]},"rk2":true,"cache":{"type":"none"}}}}"#;
        let c_nested = AceConfig::from_manifest_json(custom_nested).unwrap();
        assert_eq!(c_nested.render_profiles.fast.loop_depth, 2);
        assert_eq!(c_nested.render_profiles.fast.cache, FlowCachePolicy::None {});
        assert_eq!(c_nested.render_profiles.balanced.loop_depth, 1);
        assert!(matches!(c_nested.render_profiles.balanced.cache, FlowCachePolicy::TaylorSeerDit01 { .. }));
        assert_eq!(
            c_nested.render_profiles.studio.grid,
            TimeGrid::Explicit { timesteps: vec![1.0, 0.7, 0.4, 0.15, 0.0] }
        );

        // Explicit time grid rejects mismatched dit_steps override without dit_cache.
        let mut mismatch = c_nested.clone();
        let err = mismatch.apply_profile_and_overrides(Some(QualityProfile::Studio), None, Some(6), None).unwrap_err();
        assert!(matches!(err, TtsError::InvalidArgument(_)), "expected InvalidArgument, got {err:?}");
        let mut exact = c_nested.clone();
        exact.apply_profile_and_overrides(Some(QualityProfile::Studio), None, Some(4), None).unwrap();
        exact.validate().unwrap();
        let mut legacy = c_nested.clone();
        legacy.apply_profile_and_overrides(Some(QualityProfile::Studio), None, Some(6), Some(0)).unwrap();
        legacy.validate().unwrap();

        // 4. deny_unknown_fields and invalid hyperparameters rejected strictly.
        for bad in [
            // Unknown tier key
            custom_accel.replace(r#""fast":"#, r#""ultra":"#),
            // Unknown field inside RenderProfile
            custom_accel.replace(r#""rk2":false"#, r#""rk2":false,"extra":1"#),
            // Unknown field inside grid
            custom_accel.replace(r#""gamma":1.6"#, r#""gamma":1.6,"foo":2"#),
            // Unknown field inside cache
            custom_accel.replace(r#""damp_d1":0.5"#, r#""damp_d1":0.5,"bar":3"#),
            // Invalid loop_depth
            custom_accel.replace(r#""loop_depth":1"#, r#""loop_depth":3"#),
            // Invalid gamma
            custom_accel.replace(r#""gamma":1.6"#, r#""gamma":0.05"#),
            custom_accel.replace(r#""gamma":1.6"#, r#""gamma":8.5"#),
            // Invalid damp
            custom_accel.replace(r#""damp_d0":0.8"#, r#""damp_d0":-0.1"#),
            custom_accel.replace(r#""damp_d1":0.5"#, r#""damp_d1":2.1"#),
            // Invalid skip_steps (step < 2, duplicate, empty)
            custom_accel.replace(r#""skip_steps":[2,4]"#, r#""skip_steps":[1]"#),
            custom_accel.replace(r#""skip_steps":[2,4]"#, r#""skip_steps":[2,2]"#),
            custom_accel.replace(r#""skip_steps":[2,4]"#, r#""skip_steps":[]"#),
            // Invalid min_steps
            custom_accel.replace(r#""min_steps":5"#, r#""min_steps":2"#),
            // Extra fields inside internally-tagged empty struct variants MUST be rejected
            custom_nested.replace(r#"{"type":"uniform"}"#, r#"{"type":"uniform","gamma":1.5}"#),
            custom_nested.replace(r#"{"type":"none"}"#, r#"{"type":"none","damp_d0":0.5}"#),
            // Deleted legacy 0-order dit1 cache policies MUST be rejected
            custom_nested.replace(r#"{"type":"none"}"#, r#"{"type":"reuse_dit1_odd"}"#),
            custom_nested.replace(r#"{"type":"none"}"#, r#"{"type":"reuse_dit1_interior"}"#),
            // Extra field or invalid schedule inside explicit time grid
            custom_nested.replace(r#"[1.0,0.7,0.4,0.15,0.0]"#, r#"[1.0,0.7,0.4,0.15,0.0],"extra":1"#),
            custom_nested.replace(r#"[1.0,0.7,0.4,0.15,0.0]"#, r#"[1.0,0.5,0.0]"#),
            custom_nested.replace(r#"[1.0,0.7,0.4,0.15,0.0]"#, r#"[0.9,0.7,0.4,0.15,0.0]"#),
            custom_nested.replace(r#"[1.0,0.7,0.4,0.15,0.0]"#, r#"[1.0,0.7,0.4,0.15,0.05]"#),
            custom_nested.replace(r#"[1.0,0.7,0.4,0.15,0.0]"#, r#"[1.0,0.4,0.7,0.15,0.0]"#),
            // Unreachable skip_steps (>= declared steps) and min_steps > declared steps MUST be rejected
            custom_accel.replace(r#""dit_steps":7"#, r#""dit_steps":5"#).replace(r#""skip_steps":[2,4]"#, r#""skip_steps":[5]"#),
            custom_accel.replace(r#""dit_steps":7"#, r#""dit_steps":3"#).replace(r#""min_steps":5"#, r#""min_steps":4"#),
        ] {
            assert!(AceConfig::from_manifest_json(&bad).is_err(), "expected err: {bad}");
        }
    }

    #[test]
    fn parses_validates_ace_v5_npu_decoder_and_backend_resolution() {
        let fp = "85fffbd4f55bbdce2072f2503d3c3b80";
        let npu_json = r#"{
            "schema_version": 1,
            "sample_rate": 48000,
            "stft_scale": 4,
            "freq_bins": 2048,
            "pre": {"subgraph": "dec_pre", "input": "latent", "output": "pre_out", "input_shape": [128, 128], "output_shape": [2, 1024, 128, 8], "frames": 128, "halo_frames": 2, "stride_frames": 124},
            "front": {"subgraph": "dec_front", "input": "side_in", "output": "b4_out", "input_shape": [1, 1024, 64, 8], "output_shape": [1, 512, 256, 128], "frames": 64, "halo_frames": 5, "stride_frames": 54},
            "tail": {
                "subgraph": "dec_tail", "output": "spectrum", "output_shape": [1, 2, 64, 2048],
                "stft_frames": 64, "halo_stft": 9, "stride_stft": 46, "num_strips": 16, "b4_freq_bins": 128,
                "strips": [
                    {"input": "x_0", "b4_lo": 0, "b4_hi": 11, "out_lo": 0, "out_hi": 128},
                    {"input": "x_1", "b4_lo": 5, "b4_hi": 19, "out_lo": 128, "out_hi": 256},
                    {"input": "x_2", "b4_lo": 13, "b4_hi": 27, "out_lo": 256, "out_hi": 384},
                    {"input": "x_3", "b4_lo": 21, "b4_hi": 35, "out_lo": 384, "out_hi": 512},
                    {"input": "x_4", "b4_lo": 29, "b4_hi": 43, "out_lo": 512, "out_hi": 640},
                    {"input": "x_5", "b4_lo": 37, "b4_hi": 51, "out_lo": 640, "out_hi": 768},
                    {"input": "x_6", "b4_lo": 45, "b4_hi": 59, "out_lo": 768, "out_hi": 896},
                    {"input": "x_7", "b4_lo": 53, "b4_hi": 67, "out_lo": 896, "out_hi": 1024},
                    {"input": "x_8", "b4_lo": 61, "b4_hi": 75, "out_lo": 1024, "out_hi": 1152},
                    {"input": "x_9", "b4_lo": 69, "b4_hi": 83, "out_lo": 1152, "out_hi": 1280},
                    {"input": "x_10", "b4_lo": 77, "b4_hi": 91, "out_lo": 1280, "out_hi": 1408},
                    {"input": "x_11", "b4_lo": 85, "b4_hi": 99, "out_lo": 1408, "out_hi": 1536},
                    {"input": "x_12", "b4_lo": 93, "b4_hi": 107, "out_lo": 1536, "out_hi": 1664},
                    {"input": "x_13", "b4_lo": 101, "b4_hi": 115, "out_lo": 1664, "out_hi": 1792},
                    {"input": "x_14", "b4_lo": 109, "b4_hi": 123, "out_lo": 1792, "out_hi": 1920},
                    {"input": "x_15", "b4_lo": 117, "b4_hi": 128, "out_lo": 1920, "out_hi": 2048}
                ]
            }
        }"#;
        let full = format!(
            r#"{{"model_fp":"{fp}","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"dit_masked":true,"front_split":true,"decoder_backend":"vulkan","npu_decoder":{npu_json}}}}}"#
        );
        let cfg = AceConfig::from_manifest_json(&full).unwrap();
        let meta = cfg.npu_decoder.as_ref().unwrap();
        assert_eq!(meta.subgraph_ids(), ["dec_pre", "dec_front", "dec_tail"]);

        // Reject invalid metadata mutations (fail-closed).
        for bad in [
            full.replace(r#""schema_version": 1"#, r#""schema_version": 2"#),
            full.replace(r#""sample_rate": 48000"#, r#""sample_rate": 44100"#),
            full.replace(r#""stft_scale": 4"#, r#""stft_scale": 2"#),
            full.replace(r#""freq_bins": 2048"#, r#""freq_bins": 1024"#),
            full.replace(r#""halo_frames": 2, "stride_frames": 124"#, r#""halo_frames": 64, "stride_frames": 0"#),
            full.replace(r#""halo_frames": 2, "stride_frames": 124"#, r#""halo_frames": 0, "stride_frames": 128"#),
            full.replace(r#""stride_frames": 124"#, r#""stride_frames": 120"#),
            full.replace(r#""input_shape": [128, 128]"#, r#""input_shape": [128, 64]"#),
            full.replace(r#""output_shape": [2, 1024, 128, 8]"#, r#""output_shape": [1, 1024, 128, 8]"#),
            full.replace(r#""halo_frames": 5, "stride_frames": 54"#, r#""halo_frames": 0, "stride_frames": 64"#),
            full.replace(r#""output_shape": [1, 512, 256, 128]"#, r#""output_shape": [1, 512, 128, 128]"#),
            full.replace(r#""halo_stft": 9, "stride_stft": 46"#, r#""halo_stft": 0, "stride_stft": 64"#),
            full.replace(r#""stride_stft": 46"#, r#""stride_stft": 48"#),
            full.replace(r#""num_strips": 16"#, r#""num_strips": 15"#),
            full.replace(r#""b4_lo": 5, "b4_hi": 19"#, r#""b4_lo": 6, "b4_hi": 20"#),
            full.replace(r#""input": "x_1""#, r#""input": "x_0""#),
            full.replace(r#""input": "x_1""#, r#""input": "x_99""#),
            full.replace(r#""b4_hi": 128, "out_lo": 1920"#, r#""b4_hi": 129, "out_lo": 1920"#),
            full.replace(r#""b4_lo": 0, "b4_hi": 11"#, r#""b4_lo": 11, "b4_hi": 11"#),
            full.replace(r#""out_lo": 128, "out_hi": 256"#, r#""out_lo": 120, "out_hi": 256"#),
            full.replace(r#""out_lo": 1920, "out_hi": 2048"#, r#""out_lo": 1920, "out_hi": 2000"#),
            full.replace(r#""input": "x_1""#, r#""input": "x_0""#),
            full.replace(r#""subgraph": "dec_tail""#, r#""subgraph": "dec_pre""#),
            full.replace(r#""subgraph": "dec_tail""#, r#""subgraph": "../bad""#),
        ] {
            assert!(AceConfig::from_manifest_json(&bad).is_err(), "expected err for: {bad}");
        }

        // Backend resolution rules (auto / npu / vulkan / invalid / missing files).
        let tmp = crate::TempTestDir::new("dec_choice");
        // Without files: auto -> Vulkan, npu -> Err, vulkan -> Vulkan, bogus -> Err.
        assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, None).unwrap(), DecoderBackendChoice::Vulkan);
        assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("auto")).unwrap(), DecoderBackendChoice::Vulkan);
        assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("vulkan")).unwrap(), DecoderBackendChoice::Vulkan);
        assert!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("npu")).is_err());
        assert!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("metal")).is_err());

        // With all 3 decoder files present: auto -> Npu, npu -> Npu, vulkan -> Vulkan override!
        for id in meta.subgraph_ids() {
            std::fs::write(tmp.0.join(format!("{id}.audit.json")), "{}").unwrap();
            std::fs::write(tmp.0.join(format!("{id}.ctx.onnx")), b"ctx").unwrap();
        }
        assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, None).unwrap(), DecoderBackendChoice::Npu);
        assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("npu")).unwrap(), DecoderBackendChoice::Npu);
        assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("VULKAN")).unwrap(), DecoderBackendChoice::Vulkan);

        // Pack without npu_decoder: auto -> Vulkan, npu -> Err.
        let mut v4_cfg = cfg.clone();
        v4_cfg.npu_decoder = None;
        assert_eq!(resolve_decoder_backend_with_env(&v4_cfg, &tmp.0, None).unwrap(), DecoderBackendChoice::Vulkan);
        assert!(resolve_decoder_backend_with_env(&v4_cfg, &tmp.0, Some("npu")).is_err());
    }
}
