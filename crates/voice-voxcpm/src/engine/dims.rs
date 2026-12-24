//! VoxCPM2 model configuration & dimension schema parsed from `.qtts`.

use voice_contract::TtsError;
use voice_runtime::package::QttsContainer;

use crate::{
    DEFAULT_RMS_EPS, DEFAULT_ROPE_THETA, VOXCPM15_DEFAULT_FEAT_DIM, VOXCPM15_DEFAULT_PATCH_SIZE,
};

const RETIRED_V15_MSG: &str = "VoxCPM 1.5 is retired; please use VoxCPM2 or Ming 3.0";

fn is_retired_v15_arch(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "voxcpm15" | "voxcpm1.5" | "voxcpm-1.5"
    )
}

fn is_voxcpm2_arch(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "voxcpm2" | "voxcpm2.0" | "voxcpm-2"
    )
}

#[derive(Debug, Clone)]
pub struct VoxCpm15Dims {
    pub residual_lm_no_rope: bool,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub enc_hidden_size: usize,
    pub enc_intermediate_size: usize,
    pub enc_num_heads: usize,
    pub enc_head_dim: usize,
    pub dit_hidden_size: usize,
    pub dit_intermediate_size: usize,
    pub dit_num_heads: usize,
    pub dit_head_dim: usize,
    pub base_lm_layers: usize,
    pub residual_lm_layers: usize,
    pub encoder_layers: usize,
    pub dit_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    pub original_max_position_embeddings: usize,
    pub short_factor: Vec<f32>,
    pub long_factor: Vec<f32>,
    pub use_mup: bool,
    pub scale_emb: f32,
    pub scale_depth: f32,
    pub patch_size: usize,
    pub feat_dim: usize,
    pub fsq_latent_dim: usize,
    pub fsq_scale: f32,
    pub dit_mean_mode: bool,
    pub default_cfg_value: f32,
    pub sample_rate: u32,
    pub encode_sample_rate: u32,
    pub sr_bin_boundaries: Vec<u32>,
    pub encoder_dim: usize,
    pub encoder_rates: Vec<usize>,
    pub encoder_hop_length: usize,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    pub hop_length: usize,
    pub max_length: usize,
}

impl VoxCpm15Dims {
    pub fn from_qtts(container: &QttsContainer) -> Result<Self, TtsError> {
        let cfg = &container.metadata.model_config;
        let lm = &cfg["lm_config"];
        let enc = &cfg["encoder_config"];
        let dit = &cfg["dit_config"];
        let vae = &cfg["audio_vae_config"];

        if is_retired_v15_arch(&container.metadata.model_arch)
            || cfg["architecture"].as_str().is_some_and(is_retired_v15_arch)
        {
            return Err(TtsError::InvalidModel(RETIRED_V15_MSG.into()));
        }

        let has_v2_marker = cfg["architecture"].as_str().is_some_and(is_voxcpm2_arch)
            || is_voxcpm2_arch(&container.metadata.model_arch)
            || container.tensor_bytes("fusion_concat_proj.weight").is_some();
        if !has_v2_marker {
            return Err(TtsError::InvalidModel(RETIRED_V15_MSG.into()));
        }
        let residual_lm_no_rope = cfg["residual_lm_no_rope"].as_bool().unwrap_or(false);

        let hidden_size = lm["hidden_size"].as_u64().unwrap_or(2048) as usize;
        let intermediate_size = lm["intermediate_size"].as_u64().unwrap_or(6144) as usize;
        let num_heads = lm["num_attention_heads"].as_u64().unwrap_or(16) as usize;
        let num_kv_heads = lm["num_key_value_heads"].as_u64().unwrap_or(2) as usize;
        let head_dim = lm["kv_channels"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(hidden_size / num_heads.max(1));

        let enc_hidden_size = enc["hidden_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(hidden_size);
        let enc_intermediate_size = enc["ffn_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(intermediate_size);
        let enc_num_heads = enc["num_heads"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(num_heads);
        let enc_head_dim = enc["kv_channels"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(head_dim);

        let dit_hidden_size = dit["hidden_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(hidden_size);
        let dit_intermediate_size = dit["ffn_dim"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(intermediate_size);
        let dit_num_heads = dit["num_heads"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(num_heads);
        let dit_head_dim = dit["kv_channels"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(head_dim);

        let base_lm_layers = lm["num_hidden_layers"].as_u64().unwrap_or(28) as usize;
        let residual_lm_layers = cfg["residual_lm_num_layers"].as_u64().unwrap_or(8) as usize;
        let encoder_layers = enc["num_layers"].as_u64().unwrap_or(12) as usize;
        let dit_layers = dit["num_layers"].as_u64().unwrap_or(12) as usize;
        let vocab_size = lm["vocab_size"].as_u64().unwrap_or(73448) as usize;
        let rms_norm_eps = lm["rms_norm_eps"]
            .as_f64()
            .map(|v| v as f32)
            .unwrap_or(DEFAULT_RMS_EPS);
        let rope_theta = lm["rope_theta"]
            .as_f64()
            .map(|v| v as f32)
            .unwrap_or(DEFAULT_ROPE_THETA);
        let max_position_embeddings = lm["max_position_embeddings"]
            .as_u64()
            .unwrap_or(32768) as usize;
        let rope_scaling = &lm["rope_scaling"];
        let original_max_position_embeddings = rope_scaling["original_max_position_embeddings"]
            .as_u64()
            .unwrap_or(max_position_embeddings as u64)
            as usize;

        // Reject impossible metadata before allocating RoPE tables or layer vectors.
        if hidden_size < 4
            || !hidden_size.is_multiple_of(2)
            || intermediate_size == 0
            || num_heads == 0
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
            || head_dim == 0
            || !head_dim.is_multiple_of(2)
            || enc_hidden_size < 4
            || !enc_hidden_size.is_multiple_of(2)
            || enc_intermediate_size == 0
            || enc_num_heads == 0
            || !enc_num_heads.is_multiple_of(num_kv_heads)
            || enc_head_dim != head_dim
            || dit_hidden_size < 4
            || !dit_hidden_size.is_multiple_of(2)
            || dit_intermediate_size == 0
            || dit_num_heads == 0
            || !dit_num_heads.is_multiple_of(num_kv_heads)
            || dit_head_dim != head_dim
            || [
                base_lm_layers,
                residual_lm_layers,
                encoder_layers,
                dit_layers,
            ]
            .iter()
            .any(|&n| n == 0 || n > container.tensors.len())
            || container
                .tensor_bytes("base_lm.embed_tokens.weight")
                .is_none_or(|(entry, _)| {
                    entry.ndim != 2 || entry.shape[..2] != [vocab_size as u64, hidden_size as u64]
                })
        {
            return Err(TtsError::InvalidModel(
                "invalid VoxCPM embedding, layer count or GQA dimensions".into(),
            ));
        }

        let parse_factors = |v: &serde_json::Value| -> Vec<f32> {
            if let Some(arr) = v.as_array() {
                let parsed: Vec<f32> = arr
                    .iter()
                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                    .collect();
                if parsed.len() == head_dim / 2 {
                    return parsed;
                }
            }
            vec![1.0f32; head_dim / 2]
        };
        let short_factor = parse_factors(&rope_scaling["short_factor"]);
        let long_factor = parse_factors(&rope_scaling["long_factor"]);

        let use_mup = lm["use_mup"].as_bool().unwrap_or(false);
        let scale_emb = lm["scale_emb"].as_f64().unwrap_or(12.0) as f32;
        let scale_depth = lm["scale_depth"].as_f64().unwrap_or(1.4) as f32;

        let patch_size = cfg["patch_size"]
            .as_u64()
            .unwrap_or(VOXCPM15_DEFAULT_PATCH_SIZE as u64) as usize;
        let feat_dim = cfg["feat_dim"]
            .as_u64()
            .unwrap_or(VOXCPM15_DEFAULT_FEAT_DIM as u64) as usize;
        let fsq_latent_dim = cfg["scalar_quantization_latent_dim"]
            .as_u64()
            .unwrap_or(512) as usize;
        let fsq_scale = cfg["scalar_quantization_scale"].as_f64().unwrap_or(9.0) as f32;
        let dit_mean_mode = dit["mean_mode"]
            .as_bool()
            .or_else(|| cfg["dit_mean_mode"].as_bool())
            .unwrap_or(false);
        let default_cfg_value = dit["cfm_config"]["inference_cfg_rate"]
            .as_f64()
            .unwrap_or(2.0) as f32;

        let sample_rate = vae["out_sample_rate"]
            .as_u64()
            .or_else(|| vae["sample_rate"].as_u64())
            .unwrap_or(u64::from(container.metadata.sample_rate));
        if !(16_000..=192_000).contains(&sample_rate) {
            return Err(TtsError::InvalidModel(format!("invalid decoder sample rate: {sample_rate}")));
        }
        let sample_rate = sample_rate as u32;
        let encode_sample_rate = vae["sample_rate"]
            .as_u64()
            .map(|v| v as u32)
            .unwrap_or(16_000)
            .max(8_000);
        let encoder_dim = vae["encoder_dim"].as_u64().unwrap_or(128) as usize;
        let encoder_rates: Vec<usize> = vae["encoder_rates"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .filter(|v: &Vec<usize>| !v.is_empty())
            .unwrap_or_else(|| vec![2, 5, 8, 8]);
        let encoder_hop_length = encoder_rates
            .iter()
            .try_fold(1usize, |n, &stride| {
                if stride == 0 || stride.checked_mul(2).is_none() {
                    None
                } else {
                    n.checked_mul(stride)
                }
            })
            .ok_or_else(|| TtsError::InvalidModel("invalid AudioVAE encoder stride".into()))?;
        let sr_bin_boundaries: Vec<u32> = vae["sr_bin_boundaries"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as u32))
                    .collect()
            })
            .unwrap_or_default();
        let decoder_dim = vae["decoder_dim"].as_u64().unwrap_or(2048) as usize;
        let decoder_rates: Vec<usize> = vae["decoder_rates"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .filter(|v: &Vec<usize>| !v.is_empty())
            .unwrap_or_else(|| vec![8, 6, 5, 2, 2, 2]);
        let hop_length = decoder_rates
            .iter()
            .try_fold(1usize, |n, &stride| {
                if stride == 0 || stride.checked_mul(2).is_none() {
                    None
                } else {
                    n.checked_mul(stride)
                }
            })
            .ok_or_else(|| TtsError::InvalidModel("invalid AudioVAE decoder stride".into()))?;
        if feat_dim == 0
            || patch_size == 0
            || patch_size.checked_mul(hop_length).is_none()
            || patch_size.checked_mul(feat_dim).is_none()
            || patch_size > (max_position_embeddings.saturating_sub(3) / 2)
        {
            return Err(TtsError::InvalidModel(
                "invalid VoxCPM patch dimensions".into(),
            ));
        }
        let max_length = cfg["max_length"].as_u64().unwrap_or(8192) as usize;
        if patch_size > (max_length.clamp(512, 4096) - 3) / 2 {
            return Err(TtsError::InvalidModel(
                "LocDiT patch exceeds RoPE window".into(),
            ));
        }

        Ok(Self {
            residual_lm_no_rope,
            hidden_size,
            intermediate_size,
            num_heads,
            num_kv_heads,
            head_dim,
            enc_hidden_size,
            enc_intermediate_size,
            enc_num_heads,
            enc_head_dim,
            dit_hidden_size,
            dit_intermediate_size,
            dit_num_heads,
            dit_head_dim,
            base_lm_layers,
            residual_lm_layers,
            encoder_layers,
            dit_layers,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            max_position_embeddings,
            original_max_position_embeddings,
            short_factor,
            long_factor,
            use_mup,
            scale_emb,
            scale_depth,
            patch_size,
            feat_dim,
            fsq_latent_dim,
            fsq_scale,
            dit_mean_mode,
            default_cfg_value,
            sample_rate,
            encode_sample_rate,
            sr_bin_boundaries,
            encoder_dim,
            encoder_rates,
            encoder_hop_length,
            decoder_dim,
            decoder_rates,
            hop_length,
            max_length,
        })
    }

    pub fn patch_samples(&self) -> usize {
        self.patch_size * self.hop_length
    }
}
