//! Manifest-driven configuration and pure layout helpers for ACE Music Flash.

use std::path::Path;

use serde::Deserialize;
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
#[derive(Debug, Clone, PartialEq)]
pub struct RenderProfile {
    pub loop_depth: usize,
    pub solver: crate::flow::FlowSolverSpec,
}

impl RenderProfile {
    pub fn validate(&self) -> Result<(), TtsError> {
        if self.loop_depth != 1 && self.loop_depth != 2 {
            return Err(invalid(format!(
                "render_profile loop_depth {} must be 1 or 2",
                self.loop_depth
            )));
        }
        self.solver.validate_declared_profile()
    }
}

/// Three semantic render profiles driven by bundle manifest `render_profiles`.
/// Defaults match shipped `ace-v3` recipes bit-for-bit (PR #223).
#[derive(Debug, Clone, PartialEq)]
pub struct RenderProfiles {
    pub fast: RenderProfile,
    pub balanced: RenderProfile,
    pub studio: RenderProfile,
}

impl Default for RenderProfiles {
    fn default() -> Self {
        use crate::flow::{FlowCachePolicy, FlowSolverSpec, TimeGrid};
        Self {
            fast: RenderProfile {
                loop_depth: 1,
                solver: FlowSolverSpec {
                    steps: 5,
                    grid: TimeGrid::Power { gamma: 1.4 },
                    use_rk2: false,
                    cache: FlowCachePolicy::TaylorSeerDit01 {
                        min_steps: 4,
                        skip_steps: vec![2],
                        damp_d0: 0.75,
                        damp_d1: 0.65,
                    },
                },
            },
            balanced: RenderProfile {
                loop_depth: 2,
                solver: FlowSolverSpec {
                    steps: 6,
                    grid: TimeGrid::Power { gamma: 1.5 },
                    use_rk2: false,
                    cache: FlowCachePolicy::None,
                },
            },
            studio: RenderProfile {
                loop_depth: 2,
                solver: FlowSolverSpec {
                    steps: 15,
                    grid: TimeGrid::Uniform,
                    use_rk2: true,
                    cache: FlowCachePolicy::None,
                },
            },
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

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum TimeGridDto {
    Uniform {},
    Power { gamma: f64 },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum CachePolicyDto {
    None {},
    ReuseDit1Odd {},
    ReuseDit1Interior {},
    TaylorSeerDit01 {
        min_steps: usize,
        skip_steps: Vec<usize>,
        damp_d0: f32,
        damp_d1: f32,
    },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RenderProfileDto {
    loop_depth: usize,
    dit_steps: usize,
    grid: TimeGridDto,
    rk2: bool,
    cache: CachePolicyDto,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RenderProfilesDto {
    #[serde(default)]
    fast: Option<RenderProfileDto>,
    #[serde(default)]
    balanced: Option<RenderProfileDto>,
    #[serde(default)]
    studio: Option<RenderProfileDto>,
}

impl RenderProfileDto {
    fn into_profile(self) -> Result<RenderProfile, TtsError> {
        let grid = match self.grid {
            TimeGridDto::Uniform {} => crate::flow::TimeGrid::Uniform,
            TimeGridDto::Power { gamma } => crate::flow::TimeGrid::Power { gamma },
        };
        let cache = match self.cache {
            CachePolicyDto::None {} => crate::flow::FlowCachePolicy::None,
            CachePolicyDto::ReuseDit1Odd {} => crate::flow::FlowCachePolicy::ReuseDit1Odd,
            CachePolicyDto::ReuseDit1Interior {} => crate::flow::FlowCachePolicy::ReuseDit1Interior,
            CachePolicyDto::TaylorSeerDit01 {
                min_steps,
                skip_steps,
                damp_d0,
                damp_d1,
            } => crate::flow::FlowCachePolicy::TaylorSeerDit01 {
                min_steps,
                skip_steps,
                damp_d0,
                damp_d1,
            },
        };
        let profile = RenderProfile {
            loop_depth: self.loop_depth,
            solver: crate::flow::FlowSolverSpec {
                steps: self.dit_steps,
                grid,
                use_rk2: self.rk2,
                cache,
            },
        };
        profile.validate()?;
        Ok(profile)
    }
}

fn resolve_render_profiles(dto: Option<RenderProfilesDto>) -> Result<RenderProfiles, TtsError> {
    let mut profiles = RenderProfiles::default();
    if let Some(d) = dto {
        if let Some(fast) = d.fast {
            profiles.fast = fast.into_profile()?;
        }
        if let Some(balanced) = d.balanced {
            profiles.balanced = balanced.into_profile()?;
        }
        if let Some(studio) = d.studio {
            profiles.studio = studio.into_profile()?;
        }
    }
    profiles.validate()?;
    Ok(profiles)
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
    #[serde(default)] render_profiles: Option<RenderProfilesDto>,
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
    #[serde(default)] render_profiles: Option<RenderProfilesDto>,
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
            let render_profiles = resolve_render_profiles(b.render_profiles)?;
            Self {
                target, capacity: b.capacity, frames: b.frames, prefill: b.prefill,
                prompt_len: b.prompt_max, lyrics_len: b.lyrics_max, dit_seq: b.dit_seq,
                include_decoder: resolve_decoder(b.include_decoder, b.decoder_backend.as_deref())?,
                loop_depth: 2, dit_steps: 15, dit_cache: 0, tokens: b.frames,
                varlen: b.varlen, prompt_max: b.prompt_max, lyrics_max: b.lyrics_max,
                text_budget: b.text_budget, dit_masked: b.dit_masked, front_split: b.front_split,
                flat_layout: true, model_fp: fp, dspark: b.dspark, short_dit: b.short_dit,
                render_profiles, solver_override: None,
            }
        } else {
            let dto: ManifestDto = serde_json::from_value(value).map_err(|e| invalid(format!("bad manifest JSON: {e}")))?;
            let flat_layout = match dto.layout.as_deref() {
                Some("flat") => true,
                Some("nested") | None => false,
                Some(o) => return Err(invalid(format!("unsupported bundle layout: {o:?}"))),
            };
            let render_profiles = resolve_render_profiles(dto.render_profiles)?;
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
                dspark: dto.dspark, short_dit: dto.short_dit,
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
        if (self.loop_depth != 1 && self.loop_depth != 2) || self.dit_steps == 0 || self.dit_steps > crate::flow::MAX_DIT_STEPS || self.dit_cache > 4 || self.tokens == 0 || self.tokens > self.capacity {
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
            let prof = self.render_profiles.get(tier).clone();
            self.loop_depth = prof.loop_depth;
            self.dit_steps = prof.solver.steps;
            self.solver_override = Some(prof.solver);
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
            |x| x.dit_cache = 5,
            |x| x.tokens = 329,
        ] {
            let mut bad = c.clone();
            f(&mut bad);
            assert!(bad.validate().is_err());
        }
        for mode in 0..=4 {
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
            flat_layout: true, model_fp: Some([0xAB; 16]), dspark: None, short_dit: None,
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
        assert_eq!(rp.fast.solver.steps, 5);
        assert_eq!(rp.fast.solver.grid, TimeGrid::Power { gamma: 1.4 });
        assert!(!rp.fast.solver.use_rk2);
        assert_eq!(
            rp.fast.solver.cache,
            FlowCachePolicy::TaylorSeerDit01 {
                min_steps: 4,
                skip_steps: vec![2],
                damp_d0: 0.75,
                damp_d1: 0.65,
            }
        );
        assert_eq!(rp.balanced.loop_depth, 2);
        assert_eq!(rp.balanced.solver.steps, 6);
        assert_eq!(rp.balanced.solver.grid, TimeGrid::Power { gamma: 1.5 });
        assert!(!rp.balanced.solver.use_rk2);
        assert_eq!(rp.balanced.solver.cache, FlowCachePolicy::None);
        assert_eq!(rp.studio.loop_depth, 2);
        assert_eq!(rp.studio.solver.steps, 15);
        assert_eq!(rp.studio.solver.grid, TimeGrid::Uniform);
        assert!(rp.studio.solver.use_rk2);
        assert_eq!(rp.studio.solver.cache, FlowCachePolicy::None);

        // 2. Partial override in accel_bundle_manifest.json keeps omitted tiers at default.
        let custom_accel = format!(
            r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"render_profiles":{{"fast":{{"loop_depth":1,"dit_steps":7,"grid":{{"type":"power","gamma":1.6}},"rk2":false,"cache":{{"type":"taylor_seer_dit01","min_steps":5,"skip_steps":[2,4],"damp_d0":0.8,"damp_d1":0.5}}}}}}}}}}"#
        );
        let c_accel = AceConfig::from_manifest_json(&custom_accel).unwrap();
        assert_eq!(c_accel.render_profiles.get(QualityProfile::Fast).solver.steps, 7);
        assert_eq!(
            c_accel.render_profiles.get(QualityProfile::Fast).solver.grid,
            TimeGrid::Power { gamma: 1.6 }
        );
        assert_eq!(
            c_accel.render_profiles.get(QualityProfile::Fast).solver.cache,
            FlowCachePolicy::TaylorSeerDit01 {
                min_steps: 5,
                skip_steps: vec![2, 4],
                damp_d0: 0.8,
                damp_d1: 0.5,
            }
        );
        assert_eq!(c_accel.render_profiles.balanced, RenderProfiles::default().balanced);
        assert_eq!(c_accel.render_profiles.studio, RenderProfiles::default().studio);

        // 3. bundle_manifest.json supports custom render_profiles across all 3 tiers.
        let custom_nested = r#"{"target":"v79","capacity":328,"frames":128,"prefill":16,"prompt_len":122,"lyrics_len":27,"dit_seq":279,"decoder_backend":"vulkan","render_profiles":{"fast":{"loop_depth":2,"dit_steps":4,"grid":{"type":"power","gamma":1.2},"rk2":false,"cache":{"type":"reuse_dit1_odd"}},"balanced":{"loop_depth":1,"dit_steps":8,"grid":{"type":"uniform"},"rk2":true,"cache":{"type":"reuse_dit1_interior"}},"studio":{"loop_depth":2,"dit_steps":20,"grid":{"type":"uniform"},"rk2":true,"cache":{"type":"none"}}}}"#;
        let c_nested = AceConfig::from_manifest_json(custom_nested).unwrap();
        assert_eq!(c_nested.render_profiles.fast.loop_depth, 2);
        assert_eq!(c_nested.render_profiles.fast.solver.cache, FlowCachePolicy::ReuseDit1Odd);
        assert_eq!(c_nested.render_profiles.balanced.loop_depth, 1);
        assert_eq!(c_nested.render_profiles.balanced.solver.cache, FlowCachePolicy::ReuseDit1Interior);
        assert_eq!(c_nested.render_profiles.studio.solver.steps, 20);

        // 4. deny_unknown_fields and invalid hyperparameters rejected strictly.
        for bad in [
            // Unknown tier key
            custom_accel.replace(r#""fast":"#, r#""ultra":"#),
            // Unknown field inside RenderProfileDto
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
            custom_nested.replace(r#"{"type":"reuse_dit1_odd"}"#, r#"{"type":"reuse_dit1_odd","extra":1}"#),
            custom_nested.replace(r#"{"type":"reuse_dit1_interior"}"#, r#"{"type":"reuse_dit1_interior","extra":1}"#),
            // Unreachable skip_steps (>= declared steps) and min_steps > declared steps MUST be rejected
            custom_accel.replace(r#""dit_steps":7"#, r#""dit_steps":5"#).replace(r#""skip_steps":[2,4]"#, r#""skip_steps":[5]"#),
            custom_accel.replace(r#""dit_steps":7"#, r#""dit_steps":3"#).replace(r#""min_steps":5"#, r#""min_steps":4"#),
        ] {
            assert!(AceConfig::from_manifest_json(&bad).is_err(), "expected err: {bad}");
        }
    }
}
