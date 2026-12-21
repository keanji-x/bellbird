//! On-demand Causal `AudioVAE` V2 Encoder (`16 kHz mono -> 6.25 Hz [4, 64]` latent patches).
//!
//! Loaded lazily directly from the already-`mmap`'d `.qtts` container ONLY when creating/enrolling
//! a voice from reference audio, and dropped immediately afterward so steady-state TTS playback
//! incurs **0 MB** additional RAM and **0%** runtime overhead.

use voice_contract::{CancelToken, TtsError};
use voice_hal::ops::{sgemm_nt_f32_f16, sgemm_nt_f32_f32};
use voice_hal::ClusterThreadPool;
use voice_nn::{DepthwiseCausalConv1d, FloatWeightView, Snake1dParams};

use voice_runtime::package::QttsContainer;

use super::audio_vae::PointwiseConv1d;
use super::{VoxCpm15Dims, RESUNIT_DILATIONS};

/// Causal strided Conv1d (`left_pad = kernel - stride`, `T_out = T_in / stride`), matching
/// official `VoxCPM2` `WNCausalConv1d` with offline-folded `weight_norm`.
struct StridedCausalConv1d<'a> {
    weight: FloatWeightView<'a>, // [c_out, c_in, kernel]
    bias: Vec<f32>,              // [c_out]
    c_out: usize,
    c_in: usize,
    kernel: usize,
    stride: usize,
}

impl<'a> StridedCausalConv1d<'a> {
    fn load(container: &'a QttsContainer, prefix: &str, stride: usize) -> Result<Self, TtsError> {
        let weight = container.load_float_weight(&format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if weight.ndim != 3
            || weight.shape[0] == 0
            || weight.shape[1] == 0
            || weight.shape[2] == 0
            || weight.shape[0] != bias.len()
            || stride == 0
            || weight.shape[2] < stride
        {
            return Err(TtsError::InvalidModel(format!(
                "invalid encoder conv at {prefix}: shape={:?} bias={} stride={stride}",
                weight.shape,
                bias.len()
            )));
        }
        Ok(Self {
            c_out: weight.shape[0],
            c_in: weight.shape[1],
            kernel: weight.shape[2],
            stride,
            weight,
            bias,
        })
    }

    /// Forward pass in time-major `[T_in, c_in] -> [T_out, c_out]` layout (`T_in % stride == 0`).
    fn forward(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_in: usize,
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let t_out = t_in / self.stride;
        debug_assert_eq!(t_in % self.stride, 0);
        debug_assert_eq!(input.len(), t_in * self.c_in);
        debug_assert_eq!(out.len(), t_out * self.c_out);
        if t_out == 0 {
            return Ok(());
        }

        let left_pad = self.kernel - self.stride;
        // Initialize every output frame with bias.
        for frame in out.chunks_exact_mut(self.c_out) {
            frame.copy_from_slice(&self.bias);
        }

        // Fast scalar/direct path for the tiny 1-channel input stem (`c_in == 1`).
        if self.c_in == 1 {
            let mut w_ko = vec![0.0f32; self.kernel * self.c_out];
            for oc in 0..self.c_out {
                for ki in 0..self.kernel {
                    w_ko[ki * self.c_out + oc] = self.weight.get_f32(oc * self.kernel + ki);
                }
            }
            let c_out = self.c_out;
            let k_len = self.kernel;
            let stride = self.stride;
            let grain = (4096 / c_out.max(1)).clamp(16, 512);
            pool.parallel_chunks_mut(out, grain * c_out, |chunk_idx, out_chunk| {
                let t0 = chunk_idx * grain;
                for (dt, dst) in out_chunk.chunks_exact_mut(c_out).enumerate() {
                    let t = t0 + dt;
                    for ki in 0..k_len {
                        let pos = (t * stride + ki) as isize - left_pad as isize;
                        if pos >= 0 && (pos as usize) < t_in {
                            let x = input[pos as usize];
                            let w_row = &w_ko[ki * c_out..(ki + 1) * c_out];
                            for oc in 0..c_out {
                                dst[oc] += x * w_row[oc];
                            }
                        }
                    }
                }
            });
            return Ok(());
        }

        // General GEMM path: extract each kernel tap `[c_out, c_in]` and gather strided inputs
        // `[t_out, c_in]`, then accumulate `out += gathered @ w_tap^T` via NEON FP16 / FP32 GEMM.
        let mut gathered = vec![0.0f32; t_out * self.c_in];
        let mut tap_f16 = if self.weight.as_f16_slice().is_some() {
            vec![0u16; self.c_out * self.c_in]
        } else {
            Vec::new()
        };
        let mut tap_f32 = if self.weight.as_f16_slice().is_none() {
            vec![0.0f32; self.c_out * self.c_in]
        } else {
            Vec::new()
        };

        for ki in 0..self.kernel {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            // Gather `[t_out, c_in]` for this kernel tap with causal left zero-padding.
            let mut valid_start = t_out;
            for t in 0..t_out {
                let pos = (t * self.stride + ki) as isize - left_pad as isize;
                let dst = &mut gathered[t * self.c_in..(t + 1) * self.c_in];
                if pos >= 0 && (pos as usize) < t_in {
                    if valid_start == t_out {
                        valid_start = t;
                    }
                    let src_idx = pos as usize;
                    dst.copy_from_slice(&input[src_idx * self.c_in..(src_idx + 1) * self.c_in]);
                } else {
                    dst.fill(0.0);
                }
            }
            if valid_start >= t_out {
                continue;
            }
            let m = t_out - valid_start;
            let a_slice = &gathered[valid_start * self.c_in..t_out * self.c_in];
            let c_slice = &mut out[valid_start * self.c_out..t_out * self.c_out];

            if let Some(src_f16) = self.weight.as_f16_slice() {
                let stride_oc = self.c_in * self.kernel;
                for oc in 0..self.c_out {
                    let row_base = oc * stride_oc;
                    let dst_row = &mut tap_f16[oc * self.c_in..(oc + 1) * self.c_in];
                    for ic in 0..self.c_in {
                        dst_row[ic] = src_f16[row_base + ic * self.kernel + ki];
                    }
                }
                sgemm_nt_f32_f16(
                    pool,
                    m,
                    self.c_out,
                    self.c_in,
                    a_slice,
                    self.c_in,
                    &tap_f16,
                    self.c_in,
                    None,
                    c_slice,
                    self.c_out,
                    1.0,
                );
            } else {
                let stride_oc = self.c_in * self.kernel;
                for oc in 0..self.c_out {
                    let row_base = oc * stride_oc;
                    let dst_row = &mut tap_f32[oc * self.c_in..(oc + 1) * self.c_in];
                    for (ic, dst) in dst_row.iter_mut().enumerate() {
                        *dst = self.weight.get_f32(row_base + ic * self.kernel + ki);
                    }
                }
                sgemm_nt_f32_f32(
                    pool,
                    m,
                    self.c_out,
                    self.c_in,
                    a_slice,
                    self.c_in,
                    &tap_f32,
                    self.c_in,
                    None,
                    c_slice,
                    self.c_out,
                    1.0,
                );
            }
        }
        Ok(())
    }
}

/// Depthwise Causal Residual Unit for `AudioVAE V2` Encoder.
struct EncoderResUnit<'a> {
    snake1: Snake1dParams,
    conv1_dw: DepthwiseCausalConv1d,
    snake2: Snake1dParams,
    conv2_pw: PointwiseConv1d<'a>,
}

impl<'a> EncoderResUnit<'a> {
    fn load(container: &'a QttsContainer, prefix: &str, dilation: usize) -> Result<Self, TtsError> {
        let snake1 = container.load_snake1d(&format!("{prefix}.block.0.alpha"))?;
        let conv1_dw = container.load_depthwise_conv1d(&format!("{prefix}.block.1"), dilation)?;
        let snake2 = container.load_snake1d(&format!("{prefix}.block.2.alpha"))?;
        let conv2_pw = PointwiseConv1d::load(container, &format!("{prefix}.block.3"), false)?;
        Ok(Self {
            snake1,
            conv1_dw,
            snake2,
            conv2_pw,
        })
    }

    fn forward_inplace(
        &self,
        pool: &ClusterThreadPool,
        x: &mut [f32],
        t_len: usize,
        scratch_a: &mut [f32],
        scratch_b: &mut [f32],
    ) {
        let c = self.conv1_dw.channels;
        let len = t_len * c;
        let sa = &mut scratch_a[..len];
        let sb = &mut scratch_b[..len];
        self.snake1.apply_into(pool, x, sa, t_len);
        let mut hist = vec![0.0f32; self.conv1_dw.left_pad() * c];
        self.conv1_dw.forward_stateful(pool, sa, t_len, &mut hist, sb);
        self.snake2.apply_inplace(pool, sb, t_len);
        let mut w_scratch = Vec::new();
        let mut a_q8 = Vec::new();
        let mut a_sc = Vec::new();
        // `add_to_out = true` fuses the residual addition `x += conv2_pw(sb)` directly in-place.
        self.conv2_pw.forward(
            pool,
            sb,
            t_len,
            &mut crate::audio_vae::ConvScratch {
                w_f32_buf: &mut w_scratch,
                a_q8_buf: &mut a_q8,
                a_sc_buf: &mut a_sc,
            },
            x,
            true,
        );
    }
}

struct EncoderStage<'a> {
    res_units: [EncoderResUnit<'a>; 3],
    snake_down: Snake1dParams,
    down_conv: StridedCausalConv1d<'a>,
}

/// On-demand Causal `AudioVAE V2` Encoder (`16 kHz mono -> [num_patches][patch_size * latent_dim]`).
pub struct AudioVaeEncoder<'a> {
    conv_in: StridedCausalConv1d<'a>,
    stages: Vec<EncoderStage<'a>>,
    fc_mu: StridedCausalConv1d<'a>,
    pub encode_sample_rate: u32,
    pub hop_length: usize,
    pub latent_dim: usize,
}

impl<'a> AudioVaeEncoder<'a> {
    /// O(1) check whether `container` includes folded `audio_vae.encoder.*` weights.
    pub fn has_encoder_weights(container: &QttsContainer) -> bool {
        container.tensor_bytes("audio_vae.encoder.block.0.weight").is_some()
            && container.tensor_bytes("audio_vae.encoder.fc_mu.weight").is_some()
    }

    /// Lazily bind `AudioVAE V2` encoder views directly against the `mmap`'d `.qtts` container,
    /// validating every layer's channel and stride invariants before any tensor computation runs.
    pub fn load(container: &'a QttsContainer, dims: &VoxCpm15Dims) -> Result<Self, TtsError> {
        if !Self::has_encoder_weights(container) {
            return Err(TtsError::InvalidModel(
                "model .qtts was packed without AudioVAE encoder weights (re-pack with --keep-encoder)"
                    .into(),
            ));
        }
        if dims.encoder_rates.is_empty() || dims.encoder_dim == 0 || dims.feat_dim == 0 {
            return Err(TtsError::InvalidModel(
                "invalid AudioVAE encoder dimensions in model metadata".into(),
            ));
        }
        let expected_hop = dims
            .encoder_rates
            .iter()
            .try_fold(1usize, |acc, &r| (r > 0).then(|| acc.checked_mul(r)).flatten())
            .ok_or_else(|| {
                TtsError::InvalidModel("invalid or overflowing AudioVAE encoder_rates".into())
            })?;
        if expected_hop != dims.encoder_hop_length {
            return Err(TtsError::InvalidModel(format!(
                "AudioVAE encoder hop_length={} != product(encoder_rates)={expected_hop}",
                dims.encoder_hop_length
            )));
        }

        let conv_in = StridedCausalConv1d::load(container, "audio_vae.encoder.block.0", 1)?;
        if conv_in.c_in != 1 || conv_in.c_out != dims.encoder_dim {
            return Err(TtsError::InvalidModel(format!(
                "AudioVAE encoder conv_in shape mismatch: c_in={} c_out={} (expected 1 -> {})",
                conv_in.c_in, conv_in.c_out, dims.encoder_dim
            )));
        }

        let mut cur_c = conv_in.c_out;
        let mut stages = Vec::with_capacity(dims.encoder_rates.len());
        for (idx, &stride) in dims.encoder_rates.iter().enumerate() {
            let stage_prefix = format!("audio_vae.encoder.block.{}", idx + 1);
            let res0 = EncoderResUnit::load(
                container,
                &format!("{stage_prefix}.block.0"),
                RESUNIT_DILATIONS[0],
            )?;
            let res1 = EncoderResUnit::load(
                container,
                &format!("{stage_prefix}.block.1"),
                RESUNIT_DILATIONS[1],
            )?;
            let res2 = EncoderResUnit::load(
                container,
                &format!("{stage_prefix}.block.2"),
                RESUNIT_DILATIONS[2],
            )?;
            for (u_idx, unit) in [&res0, &res1, &res2].iter().enumerate() {
                if unit.snake1.alpha.len() != cur_c
                    || unit.conv1_dw.channels != cur_c
                    || unit.snake2.alpha.len() != cur_c
                    || unit.conv2_pw.c_in != cur_c
                    || unit.conv2_pw.c_out != cur_c
                {
                    return Err(TtsError::InvalidModel(format!(
                        "AudioVAE encoder stage {idx} res_unit {u_idx} channel mismatch (expected {cur_c})"
                    )));
                }
            }
            let snake_down = container.load_snake1d(&format!("{stage_prefix}.block.3.alpha"))?;
            if snake_down.alpha.len() != cur_c {
                return Err(TtsError::InvalidModel(format!(
                    "AudioVAE encoder stage {idx} snake_down channels={} != {cur_c}",
                    snake_down.alpha.len()
                )));
            }
            let down_conv = StridedCausalConv1d::load(
                container,
                &format!("{stage_prefix}.block.4"),
                stride,
            )?;
            if down_conv.c_in != cur_c {
                return Err(TtsError::InvalidModel(format!(
                    "AudioVAE encoder stage {idx} down_conv c_in={} != {cur_c}",
                    down_conv.c_in
                )));
            }
            cur_c = down_conv.c_out;
            stages.push(EncoderStage {
                res_units: [res0, res1, res2],
                snake_down,
                down_conv,
            });
        }
        let fc_mu = StridedCausalConv1d::load(container, "audio_vae.encoder.fc_mu", 1)?;
        if fc_mu.c_in != cur_c || fc_mu.c_out != dims.feat_dim {
            return Err(TtsError::InvalidModel(format!(
                "AudioVAE encoder fc_mu mismatch: {} -> {} (expected {} -> {})",
                fc_mu.c_in, fc_mu.c_out, cur_c, dims.feat_dim
            )));
        }

        Ok(Self {
            conv_in,
            stages,
            fc_mu,
            encode_sample_rate: dims.encode_sample_rate,
            hop_length: dims.encoder_hop_length,
            latent_dim: dims.feat_dim,
        })
    }

    /// Encode `encode_sample_rate` (16 kHz) mono float audio into VoxCPM2 latent patches
    /// `[num_patches][patch_size * latent_dim]`, matching official `voxcpm2.py::_encode_wav`
    /// (`padding_mode="right"`).
    pub fn encode_patches(
        &self,
        pool: &ClusterThreadPool,
        pcm_mono: &[f32],
        patch_size: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<Vec<f32>>, TtsError> {
        if pcm_mono.is_empty() || patch_size == 0 || self.hop_length == 0 {
            return Err(TtsError::InvalidArgument(
                "reference audio must be non-empty".into(),
            ));
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        let patch_samples = patch_size
            .checked_mul(self.hop_length)
            .ok_or_else(|| TtsError::InvalidArgument("patch_samples overflow".into()))?;
        let rem = pcm_mono.len() % patch_samples;
        let padded_len = if rem == 0 {
            pcm_mono.len()
        } else {
            pcm_mono
                .len()
                .checked_add(patch_samples - rem)
                .ok_or_else(|| TtsError::InvalidArgument("padded audio length overflow".into()))?
        };
        let mut padded = vec![0.0f32; padded_len];
        padded[..pcm_mono.len()].copy_from_slice(pcm_mono);

        // Stem: [padded_len, 1] -> [padded_len, encoder_dim]
        let mut cur_t = padded_len;
        let mut cur_c = self.conv_in.c_out;
        let stem_len = cur_t
            .checked_mul(cur_c)
            .ok_or_else(|| TtsError::InvalidArgument("encoder stem buffer overflow".into()))?;
        let mut cur = vec![0.0f32; stem_len];
        self.conv_in.forward(pool, &padded, cur_t, &mut cur, cancel)?;
        drop(padded);

        let mut scratch_a = Vec::new();
        let mut scratch_b = Vec::new();

        for stage in &self.stages {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let cur_len = cur_t
                .checked_mul(cur_c)
                .ok_or_else(|| TtsError::InvalidArgument("encoder stage buffer overflow".into()))?;
            if scratch_a.len() < cur_len {
                scratch_a.resize(cur_len, 0.0);
                scratch_b.resize(cur_len, 0.0);
            }
            for unit in &stage.res_units {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                unit.forward_inplace(pool, &mut cur, cur_t, &mut scratch_a, &mut scratch_b);
            }
            stage.snake_down.apply_inplace(pool, &mut cur, cur_t);
            let next_t = cur_t / stage.down_conv.stride;
            let next_c = stage.down_conv.c_out;
            let next_len = next_t
                .checked_mul(next_c)
                .ok_or_else(|| TtsError::InvalidArgument("encoder downsample buffer overflow".into()))?;
            let mut next = vec![0.0f32; next_len];
            stage.down_conv.forward(pool, &cur, cur_t, &mut next, cancel)?;
            cur = next;
            cur_t = next_t;
            cur_c = next_c;
        }

        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        // Final projection `fc_mu`: [cur_t, cur_c] -> [cur_t, latent_dim]
        let mu_len = cur_t
            .checked_mul(self.latent_dim)
            .ok_or_else(|| TtsError::InvalidArgument("encoder latent buffer overflow".into()))?;
        let mut mu = vec![0.0f32; mu_len];
        self.fc_mu.forward(pool, &cur, cur_t, &mut mu, cancel)?;

        let pd = patch_size
            .checked_mul(self.latent_dim)
            .ok_or_else(|| TtsError::InvalidArgument("encoder patch dim overflow".into()))?;
        if mu.len() % pd != 0 {
            return Err(TtsError::InvalidModel(
                "AudioVAE encoder output not divisible by patch dimension".into(),
            ));
        }
        let patches: Vec<Vec<f32>> = mu.chunks_exact(pd).map(|c| c.to_vec()).collect();
        Ok(patches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_runtime::package::crc32_ieee;
    use std::io::Write;
    use voice_contract::ModelSource;
    use voice_hal::{ClusterRole, DeviceProfile};

    fn write_test_qtts(tensors: &[(&str, Vec<u64>, Vec<f32>)]) -> std::path::PathBuf {
        let meta = br#"{"model_arch":"voxcpm15","model_id":"test","preset":"test","sample_rate":48000,"frame_rate_hz":6.25,"num_codebooks":0}"#;
        let align64 = |n: usize| (n + 63) & !63;
        let meta_off = 128usize;
        let index_off = align64(meta_off + meta.len());
        let mut index = Vec::new();
        // Pre-compute index size first to know payload start offset
        let mut payload_rel_offsets = Vec::with_capacity(tensors.len());
        let mut cur_payload = 0usize;
        for (name, _, vals) in tensors {
            payload_rel_offsets.push(cur_payload);
            cur_payload = align64(cur_payload + vals.len() * 4);
            index.extend_from_slice(&(name.len() as u32).to_le_bytes());
            index.extend_from_slice(name.as_bytes());
            index.resize(index.len() + 56, 0);
        }
        let data_base = align64(index_off + index.len());
        index.clear();
        for ((name, shape, vals), rel_off) in tensors.iter().zip(payload_rel_offsets.iter()) {
            index.extend_from_slice(&(name.len() as u32).to_le_bytes());
            index.extend_from_slice(name.as_bytes());
            index.extend_from_slice(&0u16.to_le_bytes()); // module
            index.extend_from_slice(&0u16.to_le_bytes()); // dtype F32 = 0
            index.extend_from_slice(&0u16.to_le_bytes()); // group_size
            index.extend_from_slice(&(shape.len() as u16).to_le_bytes()); // ndim
            for d in 0..4 {
                let v = shape.get(d).copied().unwrap_or(0);
                index.extend_from_slice(&v.to_le_bytes());
            }
            index.extend_from_slice(&((data_base + *rel_off) as u64).to_le_bytes());
            index.extend_from_slice(&((vals.len() * 4) as u64).to_le_bytes());
        }
        let total_len = data_base + cur_payload;
        let mut buf = vec![0u8; total_len];
        buf[0..8].copy_from_slice(b"QTTS0001");
        buf[8..12].copy_from_slice(&1u32.to_le_bytes());
        buf[32..40].copy_from_slice(&(meta_off as u64).to_le_bytes());
        buf[40..48].copy_from_slice(&(meta.len() as u64).to_le_bytes());
        buf[80..88].copy_from_slice(&(index_off as u64).to_le_bytes());
        buf[88..96].copy_from_slice(&(index.len() as u64).to_le_bytes());
        buf[96..100].copy_from_slice(&(tensors.len() as u32).to_le_bytes());
        let header_crc = crc32_ieee(&buf[0..100]);
        buf[100..104].copy_from_slice(&header_crc.to_le_bytes());
        buf[meta_off..meta_off + meta.len()].copy_from_slice(meta);
        buf[index_off..index_off + index.len()].copy_from_slice(&index);
        for ((_, _, vals), rel_off) in tensors.iter().zip(payload_rel_offsets.iter()) {
            let off = data_base + *rel_off;
            for (i, &f) in vals.iter().enumerate() {
                buf[off + i * 4..off + (i + 1) * 4].copy_from_slice(&f.to_le_bytes());
            }
        }
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "bellbird_enc_test_{}_{}.qtts",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&buf).unwrap();
        path
    }

    fn synthetic_dims() -> VoxCpm15Dims {
        VoxCpm15Dims {
            is_v2: true,
            residual_lm_no_rope: false,
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 8,
            enc_hidden_size: 16,
            enc_intermediate_size: 32,
            enc_num_heads: 2,
            enc_head_dim: 8,
            dit_hidden_size: 16,
            dit_intermediate_size: 32,
            dit_num_heads: 2,
            dit_head_dim: 8,
            base_lm_layers: 1,
            residual_lm_layers: 1,
            encoder_layers: 1,
            dit_layers: 1,
            vocab_size: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_position_embeddings: 64,
            original_max_position_embeddings: 64,
            short_factor: vec![1.0; 4],
            long_factor: vec![1.0; 4],
            use_mup: false,
            scale_emb: 1.0,
            scale_depth: 1.0,
            patch_size: 2,
            feat_dim: 2,
            fsq_latent_dim: 4,
            fsq_scale: 1.0,
            dit_mean_mode: false,
            default_cfg_value: 2.0,
            sample_rate: 48_000,
            encode_sample_rate: 16_000,
            sr_bin_boundaries: Vec::new(),
            encoder_dim: 4,
            encoder_rates: vec![2],
            encoder_hop_length: 2,
            decoder_dim: 4,
            decoder_rates: vec![2],
            hop_length: 2,
            max_length: 64,
        }
    }

    fn build_valid_encoder_tensors() -> Vec<(String, Vec<u64>, Vec<f32>)> {
        let mut t = Vec::new();
        let c0 = 4usize;
        let c1 = 8usize;
        let mut push = |name: String, shape: Vec<u64>, val: f32| {
            let n: usize = shape.iter().map(|&x| x as usize).product();
            t.push((name, shape, vec![val; n]));
        };
        push("audio_vae.encoder.block.0.weight".into(), vec![c0 as u64, 1, 3], 0.05);
        push("audio_vae.encoder.block.0.bias".into(), vec![c0 as u64], 0.0);
        for u in 0..3 {
            let p = format!("audio_vae.encoder.block.1.block.{u}");
            push(format!("{p}.block.0.alpha"), vec![1, c0 as u64, 1], 1.0);
            push(format!("{p}.block.1.weight"), vec![c0 as u64, 1, 7], 0.02);
            push(format!("{p}.block.1.bias"), vec![c0 as u64], 0.0);
            push(format!("{p}.block.2.alpha"), vec![1, c0 as u64, 1], 1.0);
            push(format!("{p}.block.3.weight"), vec![c0 as u64, c0 as u64, 1], 0.02);
            push(format!("{p}.block.3.bias"), vec![c0 as u64], 0.0);
        }
        push("audio_vae.encoder.block.1.block.3.alpha".into(), vec![1, c0 as u64, 1], 1.0);
        push("audio_vae.encoder.block.1.block.4.weight".into(), vec![c1 as u64, c0 as u64, 4], 0.03);
        push("audio_vae.encoder.block.1.block.4.bias".into(), vec![c1 as u64], 0.0);
        push("audio_vae.encoder.fc_mu.weight".into(), vec![2, c1 as u64, 3], 0.04);
        push("audio_vae.encoder.fc_mu.bias".into(), vec![2], 0.0);
        t
    }

    #[test]
    fn encoder_loads_encodes_cancels_and_rejects_malformed_shapes() {
        let dims = synthetic_dims();
        let owned = build_valid_encoder_tensors();
        let refs: Vec<(&str, Vec<u64>, Vec<f32>)> = owned
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        let path = write_test_qtts(&refs);
        let container = QttsContainer::open(&ModelSource::FilePath(path.to_string_lossy().into())).unwrap();
        let enc = AudioVaeEncoder::load(&container, &dims).expect("valid synthetic encoder should load");

        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(1));
        let pcm: Vec<f32> = (0..12).map(|i| (i as f32 * 0.3).sin() * 0.25).collect();
        let patches = enc
            .encode_patches(&pool, &pcm, dims.patch_size, &CancelToken::new())
            .expect("encode should succeed");
        assert_eq!(patches.len(), 3); // 12 samples / (patch_size=2 * hop=2) = 3 patches
        assert!(patches.iter().all(|p| p.len() == 4 && p.iter().all(|v| v.is_finite())));

        let cancelled = CancelToken::new();
        cancelled.cancel();
        assert!(matches!(
            enc.encode_patches(&pool, &pcm, dims.patch_size, &cancelled),
            Err(TtsError::Cancelled)
        ));
        let _ = std::fs::remove_file(&path);

        // Malformed shape: wrong fc_mu.c_in must fail cleanly in load() without panicking.
        let mut bad = build_valid_encoder_tensors();
        for (name, shape, vals) in &mut bad {
            if name == "audio_vae.encoder.fc_mu.weight" {
                *shape = vec![2, 6, 3];
                *vals = vec![0.04; 2 * 6 * 3];
            }
        }
        let bad_refs: Vec<(&str, Vec<u64>, Vec<f32>)> = bad
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        let bad_path = write_test_qtts(&bad_refs);
        let bad_container = QttsContainer::open(&ModelSource::FilePath(bad_path.to_string_lossy().into())).unwrap();
        assert!(matches!(
            AudioVaeEncoder::load(&bad_container, &dims),
            Err(TtsError::InvalidModel(_))
        ));
        let _ = std::fs::remove_file(&bad_path);
    }
}
