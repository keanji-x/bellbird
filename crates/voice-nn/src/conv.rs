//! Audio convolution and periodic activation primitives (`Snake1dParams`, `DepthwiseCausalConv1d`,
//! transposed-conv tap transpose, and HAL conv/snake re-exports).

use voice_contract::TtsError;
pub use voice_hal::ops::{
    causal_conv1d, snake_activation_inplace, snake_beta_inplace_time_major, snake_beta_time_major,
};
use voice_hal::ClusterThreadPool;

use crate::tensor::FloatWeightView;

/// Precomputed `Snake1d` parameters (`y = x + (1 / (alpha + eps)) * sin^2(alpha * x)`),
/// directly reusing `voice_hal::ops::snake_beta_time_major` NEON kernel.
#[derive(Debug, Clone)]
pub struct Snake1dParams {
    pub alpha: Vec<f32>,
    pub inv_alpha: Vec<f32>,
}

impl Snake1dParams {
    pub const DEFAULT_EPS: f32 = 1e-9;

    pub fn from_alpha(alpha: Vec<f32>, eps: f32) -> Self {
        let inv_alpha = alpha.iter().map(|&a| 1.0f32 / (a + eps)).collect();
        Self { alpha, inv_alpha }
    }

    pub fn from_alpha_default(alpha: Vec<f32>) -> Self {
        Self::from_alpha(alpha, Self::DEFAULT_EPS)
    }

    #[inline]
    pub fn apply_inplace(&self, pool: &ClusterThreadPool, data: &mut [f32], frames: usize) {
        snake_beta_inplace_time_major(pool, data, frames, &self.alpha, &self.inv_alpha);
    }

    #[inline]
    pub fn apply_into(
        &self,
        pool: &ClusterThreadPool,
        src: &[f32],
        dst: &mut [f32],
        frames: usize,
    ) {
        snake_beta_time_major(pool, src, dst, frames, &self.alpha, &self.inv_alpha);
    }
}

/// Depthwise Causal Conv1d (`groups == C`, unpacked `[kernel, C]` for contiguous SIMD).
#[derive(Debug, Clone)]
pub struct DepthwiseCausalConv1d {
    pub weight_kc: Vec<f32>, // [kernel, C]
    pub bias: Vec<f32>,      // [C]
    pub channels: usize,
    pub kernel: usize,
    pub dilation: usize,
}

impl DepthwiseCausalConv1d {
    /// Construct a validated depthwise causal conv1d from pre-unpacked `[kernel, channels]` weights.
    pub fn new(
        channels: usize,
        kernel: usize,
        dilation: usize,
        weight_kc: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self, TtsError> {
        if channels == 0 || kernel == 0 || dilation == 0 {
            return Err(TtsError::InvalidModel(format!(
                "invalid depthwise conv dimensions: channels={channels} kernel={kernel} dilation={dilation}"
            )));
        }
        let expected_w = kernel.checked_mul(channels).ok_or_else(|| {
            TtsError::InvalidModel("depthwise conv weight size overflow".into())
        })?;
        if weight_kc.len() != expected_w {
            return Err(TtsError::InvalidModel(format!(
                "depthwise conv weight_kc len {} != expected {expected_w}",
                weight_kc.len()
            )));
        }
        if bias.len() != channels {
            return Err(TtsError::InvalidModel(format!(
                "depthwise conv bias len {} != channels {channels}",
                bias.len()
            )));
        }
        if (kernel - 1)
            .checked_mul(dilation)
            .and_then(|pad| pad.checked_mul(channels))
            .is_none()
        {
            return Err(TtsError::InvalidModel(
                "depthwise conv causal history size overflow".into(),
            ));
        }
        Ok(Self {
            weight_kc,
            bias,
            channels,
            kernel,
            dilation,
        })
    }

    /// Construct from a PyTorch-layout `[C, 1, K]` [`FloatWeightView`] and `[C]` bias.
    pub fn from_weight_view(
        view: FloatWeightView<'_>,
        bias: Vec<f32>,
        dilation: usize,
    ) -> Result<Self, TtsError> {
        if view.ndim != 3 || view.shape[1] != 1 || view.shape[0] != bias.len() {
            return Err(TtsError::InvalidModel(format!(
                "invalid depthwise conv weight: shape={:?} ndim={} bias={}",
                view.shape,
                view.ndim,
                bias.len()
            )));
        }
        let channels = view.shape[0];
        let kernel = view.shape[2];
        if channels == 0 || kernel == 0 || dilation == 0 {
            return Err(TtsError::InvalidModel(format!(
                "invalid depthwise conv dimensions: channels={channels} kernel={kernel} dilation={dilation}"
            )));
        }
        let elems = kernel.checked_mul(channels).ok_or_else(|| {
            TtsError::InvalidModel("depthwise conv weight size overflow".into())
        })?;
        let mut weight_kc = vec![0.0f32; elems];
        for c in 0..channels {
            for k in 0..kernel {
                weight_kc[k * channels + c] = view.get_f32(c * kernel + k);
            }
        }
        Self::new(channels, kernel, dilation, weight_kc, bias)
    }

    #[inline]
    pub fn left_pad(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    /// Stateful depthwise causal conv1d in time-major `[T, C]` layout.
    /// `hist` has shape `[left_pad, C]` holding the last `left_pad` input frames (zero-initialized).
    pub fn forward_stateful(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_len: usize,
        hist: &mut [f32],
        out: &mut [f32],
    ) {
        let c = self.channels;
        let k_size = self.kernel;
        let dil = self.dilation;
        let pad = self.left_pad();
        debug_assert_eq!(input.len(), t_len * c);
        debug_assert_eq!(out.len(), t_len * c);
        debug_assert_eq!(hist.len(), pad * c);
        if t_len == 0 || c == 0 {
            return;
        }

        let hist_ref: &[f32] = hist;
        let w_kc = &self.weight_kc;
        let bias = &self.bias;
        let grain = (4096 / c.max(1)).clamp(4, 256);
        pool.parallel_chunks_mut(out, grain * c, |chunk_idx, out_chunk| {
            let t_start = chunk_idx * grain;
            let chunk_frames = out_chunk.len() / c;
            // Prefix frames (`t < pad`) may tap into `hist_ref`.
            let prefix_frames = pad.saturating_sub(t_start).min(chunk_frames);
            for (dt, dst) in out_chunk[..prefix_frames * c]
                .chunks_exact_mut(c)
                .enumerate()
            {
                let t = t_start + dt;
                dst.copy_from_slice(bias);
                for k in 0..k_size {
                    let tap = (k_size - 1 - k) * dil;
                    let src_row = if t >= tap {
                        &input[(t - tap) * c..(t - tap + 1) * c]
                    } else {
                        let h_idx = pad - (tap - t);
                        &hist_ref[h_idx * c..(h_idx + 1) * c]
                    };
                    let w_row = &w_kc[k * c..(k + 1) * c];
                    for (d, (&s, &w)) in dst.iter_mut().zip(src_row.iter().zip(w_row.iter())) {
                        *d += s * w;
                    }
                }
            }
            // Interior frames (`t >= pad`): branch-free direct indexing into `input`.
            for (dt, dst) in out_chunk[prefix_frames * c..]
                .chunks_exact_mut(c)
                .enumerate()
            {
                let t = t_start + prefix_frames + dt;
                dst.copy_from_slice(bias);
                for k in 0..k_size {
                    let tap = (k_size - 1 - k) * dil;
                    let src_row = &input[(t - tap) * c..(t - tap + 1) * c];
                    let w_row = &w_kc[k * c..(k + 1) * c];
                    for (d, (&s, &w)) in dst.iter_mut().zip(src_row.iter().zip(w_row.iter())) {
                        *d += s * w;
                    }
                }
            }
        });

        // Update causal left history with last `pad` frames of `(old_hist ++ input)`
        if pad > 0 {
            if t_len >= pad {
                hist.copy_from_slice(&input[(t_len - pad) * c..t_len * c]);
            } else {
                let keep = pad - t_len;
                hist.copy_within(t_len * c..pad * c, 0);
                hist[keep * c..pad * c].copy_from_slice(input);
            }
        }
    }
}

/// Cache-tiled parallel transpose of tap `k` from PyTorch ConvTranspose1d `[c_in, c_out, k_size]`
/// FP16 weights into `[c_out, c_in]` raw `u16` (reads `oc` sequentially inside 32x32 tiles to
/// avoid strided TLB misses and eliminates scalar `f16_to_f32` conversions).
pub fn extract_trans_conv1d_tap_f16(
    pool: &ClusterThreadPool,
    w_all: &[u16],
    c_in: usize,
    c_out: usize,
    k_size: usize,
    k: usize,
    dst: &mut [u16],
) {
    const TILE: usize = 32;
    if c_in == 0 || c_out == 0 || k_size == 0 {
        return;
    }
    debug_assert!(w_all.len() >= c_in * c_out * k_size);
    debug_assert!(dst.len() >= c_out * c_in);
    let grain = ((c_out / pool.num_threads().max(1)) / TILE * TILE).max(TILE);

    pool.parallel_chunks_mut(
        &mut dst[..c_out * c_in],
        grain * c_in,
        |chunk_idx, dst_chunk| {
            let oc_range_start = chunk_idx * grain;
            let oc_count = dst_chunk.len() / c_in;
            let mut tile_buf = [0u16; TILE * TILE];

            let mut local_oc0 = 0usize;
            while local_oc0 < oc_count {
                let oc0 = oc_range_start + local_oc0;
                let oc_len = (oc_count - local_oc0).min(TILE);
                let mut ic0 = 0usize;
                while ic0 < c_in {
                    let ic_len = (c_in - ic0).min(TILE);
                    for di in 0..ic_len {
                        let row_base = ((ic0 + di) * c_out + oc0) * k_size + k;
                        for do_ in 0..oc_len {
                            tile_buf[do_ * TILE + di] = w_all[row_base + do_ * k_size];
                        }
                    }
                    for do_ in 0..oc_len {
                        let dst_off = (local_oc0 + do_) * c_in + ic0;
                        dst_chunk[dst_off..dst_off + ic_len]
                            .copy_from_slice(&tile_buf[do_ * TILE..do_ * TILE + ic_len]);
                    }
                    ic0 += TILE;
                }
                local_oc0 += TILE;
            }
        },
    );
}
