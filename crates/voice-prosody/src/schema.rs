//! Strongly-typed, versioned `model_config.prosody_lm` schema and strict validation.

use std::collections::HashMap;
use serde::Deserialize;
use voice_contract::{ProsodyModelSummary, TtsError};
use voice_hal::quant::QuantDType;
use voice_models::style::sanitize_control_prompt;
use voice_runtime::package::{ModelArch, QttsMetadata, QttsTensorEntry};

pub const SUPPORTED_SCHEMA_VERSION: u32 = 1;
pub const MAX_PROSODY_LABELS: usize = 16;
pub const MAX_PROSODY_SEQ_LEN: usize = 1024;
pub const MAX_PREFIX_TOKENS: usize = 512;
pub const MAX_TEMPLATE_TOKENS: usize = 64;
pub const MAX_PAUSE_MS: u32 = 1_500;
pub const MAX_ABS_GAIN_DB: f32 = 6.0;
pub const MAX_ATTENTION_HEADS: usize = 32;
pub const MAX_KV_HEADS: usize = 16;
pub const MAX_PROSODY_RAM_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize)]
pub struct ProsodyChatTemplate {
    /// Static system-prompt prefix tokens (cached once into Prefix KV).
    pub prefix_ids: Vec<u32>,
    /// Tokens prepended before raw sentence body (e.g. `<|im_start|>user\n`).
    pub user_prefix_ids: Vec<u32>,
    /// Tokens appended after raw sentence body (e.g. `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`).
    pub user_suffix_ids: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProsodyLabelSpec {
    /// Stable label ID (e.g. `"Neutral"`, `"Warm"`, `"Tense"`, `"Angry"`, `"Sad"`, `"Happy"`).
    pub id: String,
    /// Original vocabulary token ID corresponding to this row of `sys1.label_head.weight`.
    pub orig_token_id: u32,
    /// VoxCPM2 natural language control instruction without enclosing parentheses (`""` = neutral).
    #[serde(default)]
    pub control: String,
    /// Post-sentence pause duration in milliseconds.
    #[serde(default = "default_pause_ms")]
    pub pause_ms: u32,
    /// Optional gentle loudness gain offset in dB (`0.0` = neutral).
    #[serde(default)]
    pub gain_db: f32,
    /// Minimum probability required to override Neutral on narration sentences (`0.0..=1.0`).
    #[serde(default = "default_narr_min_conf")]
    pub narration_min_conf: f32,
    /// Minimum probability required to override Neutral on dialogue sentences (`0.0..=1.0`).
    #[serde(default = "default_dial_min_conf")]
    pub dialogue_min_conf: f32,
}

fn default_pause_ms() -> u32 {
    260
}
fn default_narr_min_conf() -> f32 {
    0.75
}
fn default_dial_min_conf() -> f32 {
    0.35
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct ProsodyRulesSpec {
    #[serde(default)]
    pub whisper_keywords: Vec<String>,
    #[serde(default)]
    pub whisper_control: String,
    #[serde(default = "default_whisper_pause")]
    pub whisper_pause_ms: u32,
    #[serde(default = "default_whisper_gain")]
    pub whisper_gain_db: f32,
}

fn default_whisper_pause() -> u32 {
    320
}
fn default_whisper_gain() -> f32 {
    -1.5
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProsodyBackboneDims {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_max_seq")]
    pub max_seq: usize,
}

fn default_rms_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_max_seq() -> usize {
    512
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProsodyLmProfile {
    pub schema_version: u32,
    pub backbone: String,
    pub quant: String,
    pub display_name: String,
    pub dims: ProsodyBackboneDims,
    pub chat_template: ProsodyChatTemplate,
    pub labels: Vec<ProsodyLabelSpec>,
    #[serde(default)]
    pub rules: ProsodyRulesSpec,
}

impl ProsodyLmProfile {
    /// Extract and strictly validate `model_config.prosody_lm` from a QTTS metadata header.
    pub fn from_metadata(meta: &QttsMetadata) -> Result<Self, TtsError> {
        if meta.arch() != ModelArch::ProsodyLm {
            return Err(TtsError::InvalidModel(format!(
                "expected model_arch=prosody_lm, got {}",
                meta.model_arch
            )));
        }
        let raw = meta
            .model_config
            .get("prosody_lm")
            .ok_or_else(|| TtsError::InvalidModel("missing model_config.prosody_lm section".into()))?;
        let mut profile: Self = serde_json::from_value(raw.clone())
            .map_err(|e| TtsError::InvalidModel(format!("invalid prosody_lm profile: {e}")))?;
        profile.validate_and_sanitize()?;
        Ok(profile)
    }

    pub fn to_summary(&self, meta: &QttsMetadata, file_size_bytes: u64) -> ProsodyModelSummary {
        ProsodyModelSummary {
            model_id: meta.model_id.clone(),
            display_name: self.display_name.clone(),
            backbone: self.backbone.clone(),
            quant: self.quant.clone(),
            schema_version: self.schema_version,
            file_size_bytes,
            label_count: self.labels.len(),
        }
    }

    pub(crate) fn validate_and_sanitize(&mut self) -> Result<(), TtsError> {
        if self.schema_version != SUPPORTED_SCHEMA_VERSION {
            return Err(TtsError::InvalidModel(format!(
                "unsupported prosody_lm schema_version {} (expected {})",
                self.schema_version, SUPPORTED_SCHEMA_VERSION
            )));
        }
        let backbone = self.backbone.trim().to_ascii_lowercase();
        if backbone != "qwen3" {
            return Err(TtsError::InvalidModel(format!(
                "unsupported prosody backbone '{}' (supported: qwen3)",
                self.backbone
            )));
        }
        self.backbone = backbone;

        let quant = self.quant.trim().to_ascii_lowercase();
        if quant != "q8_0_g32" {
            return Err(TtsError::InvalidModel(format!(
                "unsupported prosody quant '{}' (supported: q8_0_g32)",
                self.quant
            )));
        }
        self.quant = quant;

        if self.display_name.trim().is_empty() || self.display_name.chars().count() > 64 {
            return Err(TtsError::InvalidModel("invalid prosody display_name".into()));
        }

        // Validate verified Qwen3 dimensions (prevent pathological/corrupt allocations)
        let d = &self.dims;
        if d.vocab_size == 0
            || d.vocab_size > 262_144
            || d.hidden_size == 0
            || !d.hidden_size.is_multiple_of(32)
            || d.hidden_size > 4096
            || d.intermediate_size == 0
            || !d.intermediate_size.is_multiple_of(32)
            || d.intermediate_size > 16384
            || d.num_hidden_layers == 0
            || d.num_hidden_layers > 48
            || d.num_attention_heads == 0
            || d.num_attention_heads > MAX_ATTENTION_HEADS
            || d.num_key_value_heads == 0
            || d.num_key_value_heads > MAX_KV_HEADS
            || d.num_attention_heads < d.num_key_value_heads
            || !d.num_attention_heads.is_multiple_of(d.num_key_value_heads)
            || d.head_dim != 128
            || !d.rms_norm_eps.is_finite()
            || d.rms_norm_eps <= 0.0
            || !d.rope_theta.is_finite()
            || d.rope_theta <= 1.0
            || d.max_seq < 64
            || d.max_seq > MAX_PROSODY_SEQ_LEN
        {
            return Err(TtsError::InvalidModel(
                "prosody_lm backbone dims outside verified Qwen3 bounds".into(),
            ));
        }

        // Checked arithmetic for projection dimensions and worst-case RAM budget (Prefix KV + WorkBuffers)
        let q_dim = d
            .num_attention_heads
            .checked_mul(d.head_dim)
            .ok_or_else(|| TtsError::InvalidModel("prosody_lm q_dim overflow".into()))?;
        let kv_dim = d
            .num_key_value_heads
            .checked_mul(d.head_dim)
            .ok_or_else(|| TtsError::InvalidModel("prosody_lm kv_dim overflow".into()))?;
        let prefix_kv_bytes = d
            .num_hidden_layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(kv_dim))
            .and_then(|v| v.checked_mul(self.chat_template.prefix_ids.len()))
            .and_then(|v| v.checked_mul(std::mem::size_of::<u16>()))
            .ok_or_else(|| TtsError::InvalidModel("prosody_lm prefix_kv size overflow".into()))?;
        let per_tok_work_floats = d
            .hidden_size
            .saturating_mul(3)
            .saturating_add(q_dim.saturating_mul(2))
            .saturating_add(kv_dim.saturating_mul(4))
            .saturating_add(d.intermediate_size.saturating_mul(3));
        let work_bytes = d
            .max_seq
            .checked_mul(per_tok_work_floats)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| TtsError::InvalidModel("prosody_lm workspace size overflow".into()))?;
        let norm_and_head_bytes = d
            .num_hidden_layers
            .saturating_mul(d.hidden_size.saturating_mul(2).saturating_add(d.head_dim.saturating_mul(2)))
            .saturating_add(self.labels.len().saturating_mul(d.hidden_size))
            .saturating_add(d.hidden_size)
            .saturating_mul(std::mem::size_of::<f32>());
        // Reserve 48 MiB fixed ceiling for bounded BPE tokenizer maps inside the unified budget
        const TOKENIZER_RAM_ALLOWANCE: usize = 48 * 1024 * 1024;
        let total_ram = prefix_kv_bytes
            .saturating_add(work_bytes)
            .saturating_add(norm_and_head_bytes)
            .saturating_add(TOKENIZER_RAM_ALLOWANCE);
        if total_ram > MAX_PROSODY_RAM_BYTES {
            return Err(TtsError::InvalidModel(format!(
                "prosody_lm memory budget {total_ram} bytes exceeds {MAX_PROSODY_RAM_BYTES} byte cap",
            )));
        }

        // Validate chat template token IDs
        let t = &self.chat_template;
        if t.prefix_ids.is_empty()
            || t.prefix_ids.len() > MAX_PREFIX_TOKENS
            || t.user_prefix_ids.len() > MAX_TEMPLATE_TOKENS
            || t.user_suffix_ids.is_empty()
            || t.user_suffix_ids.len() > MAX_TEMPLATE_TOKENS
        {
            return Err(TtsError::InvalidModel("invalid prosody chat_template lengths".into()));
        }
        if t.prefix_ids.len() + t.user_prefix_ids.len() + t.user_suffix_ids.len() + 8 > d.max_seq {
            return Err(TtsError::InvalidModel(
                "prosody chat_template exceeds max_seq budget".into(),
            ));
        }
        let max_id = d.vocab_size as u32;
        for &id in t
            .prefix_ids
            .iter()
            .chain(&t.user_prefix_ids)
            .chain(&t.user_suffix_ids)
        {
            if id >= max_id {
                return Err(TtsError::InvalidModel(format!(
                    "chat_template token id {id} out of vocab bounds ({max_id})"
                )));
            }
        }

        // Validate label specs (require explicit, unique Neutral label with empty control)
        if self.labels.len() < 2 || self.labels.len() > MAX_PROSODY_LABELS {
            return Err(TtsError::InvalidModel(format!(
                "invalid prosody label count {}",
                self.labels.len()
            )));
        }
        let mut seen_ids = std::collections::HashSet::new();
        let mut seen_toks = std::collections::HashSet::new();
        let mut neutral_count = 0usize;
        for lbl in &mut self.labels {
            let trimmed_id = lbl.id.trim();
            if trimmed_id.is_empty() || !seen_ids.insert(trimmed_id.to_ascii_lowercase()) {
                return Err(TtsError::InvalidModel(format!(
                    "duplicate or empty label id '{}'",
                    lbl.id
                )));
            }
            if lbl.orig_token_id >= max_id || !seen_toks.insert(lbl.orig_token_id) {
                return Err(TtsError::InvalidModel(format!(
                    "invalid or duplicate label orig_token_id {}",
                    lbl.orig_token_id
                )));
            }
            lbl.control = sanitize_control_prompt(&lbl.control).unwrap_or_default();
            if trimmed_id.eq_ignore_ascii_case("neutral") {
                if !lbl.control.is_empty() {
                    return Err(TtsError::InvalidModel(
                        "Neutral prosody label must have an empty control prompt".into(),
                    ));
                }
                neutral_count += 1;
            }
            lbl.pause_ms = lbl.pause_ms.min(MAX_PAUSE_MS);
            if !lbl.gain_db.is_finite() {
                return Err(TtsError::InvalidModel("non-finite label gain_db".into()));
            }
            lbl.gain_db = lbl.gain_db.clamp(-MAX_ABS_GAIN_DB, MAX_ABS_GAIN_DB);
            if !lbl.narration_min_conf.is_finite()
                || !(0.0..=1.0).contains(&lbl.narration_min_conf)
                || !lbl.dialogue_min_conf.is_finite()
                || !(0.0..=1.0).contains(&lbl.dialogue_min_conf)
            {
                return Err(TtsError::InvalidModel("invalid label confidence threshold".into()));
            }
        }
        if neutral_count != 1 {
            return Err(TtsError::InvalidModel(format!(
                "prosody_lm labels must include exactly one Neutral label (found {neutral_count})"
            )));
        }

        // Sanitize whisper rules
        self.rules.whisper_control =
            sanitize_control_prompt(&self.rules.whisper_control).unwrap_or_default();
        self.rules.whisper_pause_ms = self.rules.whisper_pause_ms.min(MAX_PAUSE_MS);
        if !self.rules.whisper_gain_db.is_finite() {
            self.rules.whisper_gain_db = 0.0;
        }
        self.rules.whisper_gain_db = self
            .rules
            .whisper_gain_db
            .clamp(-MAX_ABS_GAIN_DB, MAX_ABS_GAIN_DB);
        self.rules.whisper_keywords.retain(|k| !k.trim().is_empty() && k.chars().count() <= 16);
        self.rules.whisper_keywords.truncate(32);
        Ok(())
    }

    /// Strict tensor descriptor contract shared identically by streaming import validation
    /// (`validate_prosody_qtts_streaming`) and runtime loading (`Qwen3Q8Backend::load`).
    pub fn validate_qwen3_q8_tensors(&self, tensors: &[QttsTensorEntry]) -> Result<(), TtsError> {
        let mut by_name: HashMap<&str, &QttsTensorEntry> = HashMap::with_capacity(tensors.len());
        for t in tensors {
            if by_name.insert(t.name.as_str(), t).is_some() {
                return Err(TtsError::InvalidModel(format!("duplicate tensor {}", t.name)));
            }
        }

        let d = &self.dims;
        let h = d.hidden_size as u64;
        let q_dim = (d.num_attention_heads * d.head_dim) as u64;
        let kv_dim = (d.num_key_value_heads * d.head_dim) as u64;
        let inter = d.intermediate_size as u64;
        let hd = d.head_dim as u64;

        let check_q8 = |name: &str, exp_n: u64, exp_k: u64| -> Result<(), TtsError> {
            let entry = by_name
                .get(name)
                .ok_or_else(|| TtsError::InvalidModel(format!("missing required tensor: {name}")))?;
            if entry.dtype != QuantDType::Q8_0G32
                || entry.group_size != 32
                || entry.ndim != 2
                || entry.shape[0] != exp_n
                || entry.shape[1] != exp_k
            {
                return Err(TtsError::InvalidModel(format!(
                    "tensor {name} mismatch: got {:?} g{} ndim={} shape=[{}, {}], expected Q8_0G32 g32 [{exp_n}, {exp_k}]",
                    entry.dtype, entry.group_size, entry.ndim, entry.shape[0], entry.shape[1]
                )));
            }
            Ok(())
        };

        let check_float_1d = |name: &str, exp_len: u64| -> Result<(), TtsError> {
            let entry = by_name
                .get(name)
                .ok_or_else(|| TtsError::InvalidModel(format!("missing required tensor: {name}")))?;
            if !matches!(entry.dtype, QuantDType::F32 | QuantDType::F16 | QuantDType::Bf16)
                || entry.ndim != 1
                || entry.shape[0] != exp_len
            {
                return Err(TtsError::InvalidModel(format!(
                    "tensor {name} mismatch: got {:?} ndim={} shape=[{}], expected float 1D [{exp_len}]",
                    entry.dtype, entry.ndim, entry.shape[0]
                )));
            }
            Ok(())
        };

        let check_float_2d = |name: &str, exp_r: u64, exp_c: u64| -> Result<(), TtsError> {
            let entry = by_name
                .get(name)
                .ok_or_else(|| TtsError::InvalidModel(format!("missing required tensor: {name}")))?;
            if !matches!(entry.dtype, QuantDType::F32 | QuantDType::F16 | QuantDType::Bf16)
                || entry.ndim != 2
                || entry.shape[0] != exp_r
                || entry.shape[1] != exp_c
            {
                return Err(TtsError::InvalidModel(format!(
                    "tensor {name} mismatch: got {:?} ndim={} shape=[{}, {}], expected float 2D [{exp_r}, {exp_c}]",
                    entry.dtype, entry.ndim, entry.shape[0], entry.shape[1]
                )));
            }
            Ok(())
        };

        check_q8("model.embed_tokens.weight", d.vocab_size as u64, h)?;
        check_float_2d("sys1.label_head.weight", self.labels.len() as u64, h)?;
        check_float_1d("model.norm.weight", h)?;

        for l in 0..d.num_hidden_layers {
            let p = format!("model.layers.{l}");
            check_float_1d(&format!("{p}.input_layernorm.weight"), h)?;
            check_float_1d(&format!("{p}.post_attention_layernorm.weight"), h)?;
            check_float_1d(&format!("{p}.self_attn.q_norm.weight"), hd)?;
            check_float_1d(&format!("{p}.self_attn.k_norm.weight"), hd)?;
            check_q8(&format!("{p}.self_attn.q_proj.weight"), q_dim, h)?;
            check_q8(&format!("{p}.self_attn.k_proj.weight"), kv_dim, h)?;
            check_q8(&format!("{p}.self_attn.v_proj.weight"), kv_dim, h)?;
            check_q8(&format!("{p}.self_attn.o_proj.weight"), h, q_dim)?;
            check_q8(&format!("{p}.mlp.gate_proj.weight"), inter, h)?;
            check_q8(&format!("{p}.mlp.up_proj.weight"), inter, h)?;
            check_q8(&format!("{p}.mlp.down_proj.weight"), h, inter)?;
        }
        Ok(())
    }
}
