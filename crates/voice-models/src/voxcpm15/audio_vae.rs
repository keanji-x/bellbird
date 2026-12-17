//! Causal `AudioVAE` V1/V2 decoder (44.1/48 kHz FP16 & INT8 SMMLA) and windowed-sinc resampler.

use voice_contract::{CancelToken, TtsError};
use voice_hal::ops::{
    has_arm_i8mm_w8a8, pack_b_w8_smmla, quantize_rows_i8, sgemm_nt_f32_f16, sgemm_nt_f32_f32,
    sgemm_nt_w8a8, snake_beta_inplace_time_major, snake_beta_time_major,
};
use voice_hal::quant::f16_to_f32;
use voice_hal::ClusterThreadPool;

use crate::nn::{extract_trans_conv1d_tap_f16, FloatWeightView};
use crate::qtts_format::QttsContainer;
use crate::runtime::VocoderPrecision;

use super::{VoxCpm15Dims, RESUNIT_DILATIONS, SNAKE1D_EPS};

// ============================================================================
// 6. 44.1 kHz Causal `AudioVAE` Decoder (NEON FP16 GEMM + Snake1d + Stateful)
// ============================================================================

/// Precomputed `Snake1d` parameters (`y = x + (1 / (alpha + 1e-9)) * sin^2(alpha * x)`),
/// directly reusing `voice_hal::ops::snake_beta_time_major` NEON kernel!
#[derive(Debug, Clone)]
pub struct Snake1dParams {
    pub alpha: Vec<f32>,
    pub inv_alpha: Vec<f32>,
}

impl Snake1dParams {
    pub fn from_alpha(alpha: Vec<f32>) -> Self {
        let inv_alpha = alpha.iter().map(|&a| 1.0f32 / (a + SNAKE1D_EPS)).collect();
        Self { alpha, inv_alpha }
    }

    pub(super) fn load(container: &QttsContainer, name: &str) -> Result<Self, TtsError> {
        let alpha = container.tensor_f32_vec(name)?;
        Ok(Self::from_alpha(alpha))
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

/// Grow-only high-water-mark scratch buffer helper: avoids per-chunk zero-fill `memset`
/// when activation scratch shrinks and regrows across frames.
#[inline]
fn ensure_scratch<T: Copy>(buf: &mut Vec<T>, need: usize, fill: T) -> &mut [T] {
    if buf.len() < need {
        buf.resize(need, fill);
    }
    &mut buf[..need]
}

/// Depthwise Causal Conv1d (`groups == C`, unpacked `[kernel, C]` for contiguous SIMD).
pub(super) struct DepthwiseConv1d {
    pub(super) weight_kc: Vec<f32>, // [kernel, C]
    pub(super) bias: Vec<f32>,      // [C]
    pub(super) channels: usize,
    pub(super) kernel: usize,
    pub(super) dilation: usize,
}

impl DepthwiseConv1d {
    pub(super) fn load(
        container: &QttsContainer,
        prefix: &str,
        dilation: usize,
    ) -> Result<Self, TtsError> {
        let w = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if w.ndim != 3 || w.shape[1] != 1 || w.shape[0] != bias.len() {
            return Err(TtsError::InvalidModel(format!(
                "invalid depthwise conv at {prefix}: shape={:?} bias={}",
                w.shape,
                bias.len()
            )));
        }
        let channels = w.shape[0];
        let kernel = w.shape[2];
        let mut weight_kc = vec![0.0f32; kernel * channels];
        for c in 0..channels {
            for k in 0..kernel {
                weight_kc[k * channels + c] = w.get_f32(c * kernel + k);
            }
        }
        Ok(Self {
            weight_kc,
            bias,
            channels,
            kernel,
            dilation,
        })
    }

    pub(super) fn left_pad(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    /// Stateful depthwise causal conv1d in time-major `[T, C]` layout.
    /// `hist` has shape `[left_pad, C]` holding the last `left_pad` input frames (zero-initialized).
    pub(super) fn forward_stateful(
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

fn pack_f16_matrix_to_i8_smmla(w_f16: &[u16], n: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let mut b_i8 = vec![0i8; n * k];
    let mut b_sc = vec![0.0f32; n];
    for oc in 0..n {
        let src = &w_f16[oc * k..(oc + 1) * k];
        let mut max_abs = 0.0f32;
        for &bits in src {
            let a = f16_to_f32(bits).abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let dst = &mut b_i8[oc * k..(oc + 1) * k];
        if max_abs > 1e-12 && max_abs.is_finite() {
            b_sc[oc] = max_abs / 127.0;
            let inv = 127.0 / max_abs;
            for (d, &bits) in dst.iter_mut().zip(src.iter()) {
                *d = (f16_to_f32(bits) * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    let mut packed = vec![0i8; n * k];
    pack_b_w8_smmla(n, k, &b_i8, &mut packed);
    (packed, b_sc)
}

/// Pointwise 1×1 Conv1d (`[C_out, C_in, 1]` FP16 zero-copy -> W8A8 i8mm SMMLA or FP16 NEON).
pub(super) struct PointwiseConv1d<'a> {
    pub(super) weight: FloatWeightView<'a>,
    pub(super) packed_i8: Option<(Vec<i8>, Vec<f32>)>,
    pub(super) bias: Vec<f32>,
    pub(super) c_out: usize,
    pub(super) c_in: usize,
}

impl<'a> PointwiseConv1d<'a> {
    pub(super) fn load(container: &'a QttsContainer, prefix: &str, use_int8: bool) -> Result<Self, TtsError> {
        let weight = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if weight.ndim != 3 || weight.shape[2] != 1 || weight.shape[0] != bias.len() {
            return Err(TtsError::InvalidModel(format!(
                "invalid pointwise conv at {prefix}: shape={:?} bias={}",
                weight.shape,
                bias.len()
            )));
        }
        let c_out = weight.shape[0];
        let c_in = weight.shape[1];
        let packed_i8 = if use_int8 && c_out >= 32 && c_out % 8 == 0 && c_in % 16 == 0 {
            weight
                .as_f16_slice()
                .map(|w_f16| pack_f16_matrix_to_i8_smmla(w_f16, c_out, c_in))
        } else {
            None
        };
        Ok(Self {
            c_out,
            c_in,
            weight,
            packed_i8,
            bias,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_len: usize,
        w_scratch: &mut Vec<f32>,
        a_q8_buf: &mut Vec<i8>,
        a_sc_buf: &mut Vec<f32>,
        out: &mut [f32],
        add_to_out: bool,
    ) {
        if t_len == 0 {
            return;
        }
        let beta = if add_to_out { 1.0f32 } else { 0.0f32 };
        if let Some((b_i8, b_sc)) = self.packed_i8.as_ref() {
            let a_q8 = ensure_scratch(a_q8_buf, t_len * self.c_in, 0);
            let a_sc = ensure_scratch(a_sc_buf, t_len, 0.0);
            quantize_rows_i8(pool, t_len, self.c_in, input, a_q8, a_sc);
            sgemm_nt_w8a8(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                a_q8,
                a_sc,
                b_i8,
                b_sc,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
            return;
        }
        if let Some(w_f16) = self.weight.as_f16_slice() {
            sgemm_nt_f32_f16(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                input,
                self.c_in,
                w_f16,
                self.c_in,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
        } else if let Some(w_f32) = self.weight.as_f32_slice() {
            sgemm_nt_f32_f32(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                input,
                self.c_in,
                w_f32,
                self.c_in,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
        } else {
            let w_elems = self.weight.num_elems();
            let w_f32 = ensure_scratch(w_scratch, w_elems, 0.0);
            self.weight.decode_range(0, w_f32);
            sgemm_nt_f32_f32(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                input,
                self.c_in,
                w_f32,
                self.c_in,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
        }
    }
}

/// Polyphase Causal Transposed 1D Convolution (`k = 2 * stride`, W8A8 i8mm SMMLA or FP16).
pub(super) struct CausalTransConv1d<'a> {
    pub(super) weight: Option<FloatWeightView<'a>>, // legacy [C_in, C_out, 2*stride]
    /// Zero-copy `mmap` view of offline pre-transposed `[2*stride, C_out, C_in]` FP16 taps
    /// (preferred: 0 ms bind time, 0 extra heap RAM!).
    pub(super) taps_mmap_f16: Option<&'a [u16]>,
    /// Fallback heap pre-transposed taps when loading older `.qtts` without `.weight_taps`.
    pub(super) taps_f16: Option<Vec<u16>>,
    /// Pre-packed W8A8 SMMLA INT8 taps (`[kernel, C_out * C_in]`) + per-channel scales (`[kernel, C_out]`).
    pub(super) taps_i8: Option<(Vec<i8>, Vec<f32>)>,
    pub(super) bias: Vec<f32>, // [C_out]
    pub(super) c_in: usize,
    pub(super) c_out: usize,
    pub(super) kernel: usize,
    pub(super) stride: usize,
}

impl<'a> CausalTransConv1d<'a> {
    fn pack_taps_i8_if_enabled(
        taps_f16: &[u16],
        kernel: usize,
        c_out: usize,
        c_in: usize,
        use_int8: bool,
    ) -> Option<(Vec<i8>, Vec<f32>)> {
        if !use_int8 || c_out < 32 || !c_out.is_multiple_of(8) || !c_in.is_multiple_of(16) {
            return None;
        }
        let tap_elems = c_out * c_in;
        let mut all_b = Vec::with_capacity(kernel * tap_elems);
        let mut all_sc = Vec::with_capacity(kernel * c_out);
        for k in 0..kernel {
            let (b_p, sc) = pack_f16_matrix_to_i8_smmla(
                &taps_f16[k * tap_elems..(k + 1) * tap_elems],
                c_out,
                c_in,
            );
            all_b.extend_from_slice(&b_p);
            all_sc.extend_from_slice(&sc);
        }
        Some((all_b, all_sc))
    }

    pub(super) fn load(
        container: &'a QttsContainer,
        prefix: &str,
        stride: usize,
        use_int8: bool,
    ) -> Result<Self, TtsError> {
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        let taps_name = format!("{prefix}.weight_taps");
        if container.tensor_bytes(&taps_name).is_some() {
            let taps_view = FloatWeightView::from_qtts(container, &taps_name)?;
            if taps_view.ndim != 3
                || taps_view.shape[0] != 2 * stride
                || taps_view.shape[1] != bias.len()
            {
                return Err(TtsError::InvalidModel(format!(
                    "invalid pre-transposed CausalTransConv1d at {taps_name}: shape={:?} stride={stride} bias={}",
                    taps_view.shape,
                    bias.len()
                )));
            }
            let kernel = taps_view.shape[0];
            let c_out = taps_view.shape[1];
            let c_in = taps_view.shape[2];
            let Some(mmap_f16) = taps_view.as_f16_slice() else {
                return Err(TtsError::InvalidModel(format!(
                    "expected F16 dtype for pre-transposed {taps_name}, got {:?}",
                    taps_view.dtype
                )));
            };
            let taps_i8 = Self::pack_taps_i8_if_enabled(mmap_f16, kernel, c_out, c_in, use_int8);
            return Ok(Self {
                weight: None,
                taps_mmap_f16: Some(mmap_f16),
                taps_f16: None,
                taps_i8,
                bias,
                c_in,
                c_out,
                kernel,
                stride,
            });
        }

        let weight = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        if weight.ndim != 3 || weight.shape[1] != bias.len() || weight.shape[2] != 2 * stride {
            return Err(TtsError::InvalidModel(format!(
                "invalid CausalTransConv1d at {prefix}: shape={:?} stride={stride} bias={}",
                weight.shape,
                bias.len()
            )));
        }
        let c_in = weight.shape[0];
        let c_out = weight.shape[1];
        let kernel = weight.shape[2];
        let taps_f16 = weight.as_f16_slice().map(|w_all| {
            let mut taps = vec![0u16; kernel * c_out * c_in];
            for ic in 0..c_in {
                for oc in 0..c_out {
                    let src_base = (ic * c_out + oc) * kernel;
                    for k in 0..kernel {
                        taps[(k * c_out + oc) * c_in + ic] = w_all[src_base + k];
                    }
                }
            }
            taps
        });
        let taps_i8 = taps_f16
            .as_deref()
            .and_then(|t| Self::pack_taps_i8_if_enabled(t, kernel, c_out, c_in, use_int8));
        Ok(Self {
            c_in,
            c_out,
            kernel,
            stride,
            weight: Some(weight),
            taps_mmap_f16: None,
            taps_f16,
            taps_i8,
            bias,
        })
    }

    /// Stateful polyphase causal transposed conv (`[T_in, C_in] -> [T_in * stride, C_out]`).
    /// `prev_frame` holds the single previous input frame `[C_in]` (zero-initialized on chunk 0,
    /// matching unpadded `ConvTranspose1d` trimmed by `stride` on the right).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_stateful(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_in: usize,
        prev_frame: &mut [f32],
        has_prev: &mut bool,
        w_f16_buf: &mut Vec<u16>,
        w_f32_buf: &mut Vec<f32>,
        a_q8_buf: &mut Vec<i8>,
        a_sc_buf: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        let c_in = self.c_in;
        let c_out = self.c_out;
        let k_size = self.kernel;
        let stride = self.stride;
        let ldc = stride * c_out;
        debug_assert_eq!(input.len(), t_in * c_in);
        debug_assert_eq!(out.len(), t_in * stride * c_out);
        debug_assert_eq!(prev_frame.len(), c_in);
        if t_in == 0 {
            return;
        }

        if let Some((taps_b, taps_sc)) = self.taps_i8.as_ref() {
            // Quantize `prev_frame` (if any) + `input` ONCE and reuse across all 2*stride taps!
            let total_rows = t_in + usize::from(*has_prev);
            let a_q8 = ensure_scratch(a_q8_buf, total_rows * c_in, 0);
            let a_sc = ensure_scratch(a_sc_buf, total_rows, 0.0);
            if *has_prev {
                quantize_rows_i8(
                    pool,
                    1,
                    c_in,
                    prev_frame,
                    &mut a_q8[..c_in],
                    &mut a_sc[..1],
                );
                quantize_rows_i8(
                    pool,
                    t_in,
                    c_in,
                    input,
                    &mut a_q8[c_in..],
                    &mut a_sc[1..],
                );
            } else {
                quantize_rows_i8(pool, t_in, c_in, input, a_q8, a_sc);
            }
            let in_off = usize::from(*has_prev);
            let tap_elems = c_out * c_in;
            for phase in 0..stride {
                sgemm_nt_w8a8(
                    pool,
                    t_in,
                    c_out,
                    c_in,
                    &a_q8[in_off * c_in..(in_off + t_in) * c_in],
                    &a_sc[in_off..in_off + t_in],
                    &taps_b[phase * tap_elems..(phase + 1) * tap_elems],
                    &taps_sc[phase * c_out..(phase + 1) * c_out],
                    Some(&self.bias),
                    &mut out[phase * c_out..],
                    ldc,
                    0.0,
                );
                let k_lag = stride + phase;
                if *has_prev {
                    sgemm_nt_w8a8(
                        pool,
                        t_in,
                        c_out,
                        c_in,
                        &a_q8[..t_in * c_in],
                        &a_sc[..t_in],
                        &taps_b[k_lag * tap_elems..(k_lag + 1) * tap_elems],
                        &taps_sc[k_lag * c_out..(k_lag + 1) * c_out],
                        None,
                        &mut out[phase * c_out..],
                        ldc,
                        1.0,
                    );
                } else if t_in > 1 {
                    let m = t_in - 1;
                    sgemm_nt_w8a8(
                        pool,
                        m,
                        c_out,
                        c_in,
                        &a_q8[..m * c_in],
                        &a_sc[..m],
                        &taps_b[k_lag * tap_elems..(k_lag + 1) * tap_elems],
                        &taps_sc[k_lag * c_out..(k_lag + 1) * c_out],
                        None,
                        &mut out[(stride + phase) * c_out..],
                        ldc,
                        1.0,
                    );
                }
            }
            prev_frame.copy_from_slice(&input[(t_in - 1) * c_in..t_in * c_in]);
            *has_prev = true;
            return;
        }

        if let Some(taps_f16) = self.taps_mmap_f16.or(self.taps_f16.as_deref()) {
            let tap_elems = c_out * c_in;
            for phase in 0..stride {
                // lag = 0 (tap k = phase): out[t*stride + phase] = input[t] @ W[phase]^T + bias
                let w_tap0 = &taps_f16[phase * tap_elems..(phase + 1) * tap_elems];
                sgemm_nt_f32_f16(
                    pool,
                    t_in,
                    c_out,
                    c_in,
                    input,
                    c_in,
                    w_tap0,
                    c_in,
                    Some(&self.bias),
                    &mut out[phase * c_out..],
                    ldc,
                    0.0,
                );

                // lag = 1 (tap k = stride + phase)
                let k_lag = stride + phase;
                let w_tap1 = &taps_f16[k_lag * tap_elems..(k_lag + 1) * tap_elems];
                // Contribution from previous chunk's last frame into t = 0
                if *has_prev {
                    sgemm_nt_f32_f16(
                        pool,
                        1,
                        c_out,
                        c_in,
                        prev_frame,
                        c_in,
                        w_tap1,
                        c_in,
                        None,
                        &mut out[phase * c_out..],
                        ldc,
                        1.0,
                    );
                }
                // Contribution from input[0..t_in-1] into t = 1..t_in
                if t_in > 1 {
                    let m = t_in - 1;
                    sgemm_nt_f32_f16(
                        pool,
                        m,
                        c_out,
                        c_in,
                        &input[..m * c_in],
                        c_in,
                        w_tap1,
                        c_in,
                        None,
                        &mut out[(stride + phase) * c_out..],
                        ldc,
                        1.0,
                    );
                }
            }
        } else if let Some(weight) = self.weight.as_ref() {
            if let Some(w_all_f16) = weight.as_f16_slice() {
                let w_f16 = ensure_scratch(w_f16_buf, c_out * c_in, 0);
                for phase in 0..stride {
                    extract_trans_conv1d_tap_f16(pool, w_all_f16, c_in, c_out, k_size, phase, w_f16);
                    sgemm_nt_f32_f16(
                        pool,
                        t_in,
                        c_out,
                        c_in,
                        input,
                        c_in,
                        w_f16,
                        c_in,
                        Some(&self.bias),
                        &mut out[phase * c_out..],
                        ldc,
                        0.0,
                    );

                    let k_lag = stride + phase;
                    extract_trans_conv1d_tap_f16(pool, w_all_f16, c_in, c_out, k_size, k_lag, w_f16);
                    if *has_prev {
                        sgemm_nt_f32_f16(
                            pool,
                            1,
                            c_out,
                            c_in,
                            prev_frame,
                            c_in,
                            w_f16,
                            c_in,
                            None,
                            &mut out[phase * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                    if t_in > 1 {
                        let m = t_in - 1;
                        sgemm_nt_f32_f16(
                            pool,
                            m,
                            c_out,
                            c_in,
                            &input[..m * c_in],
                            c_in,
                            w_f16,
                            c_in,
                            None,
                            &mut out[(stride + phase) * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                }
            } else {
                let w_f32 = ensure_scratch(w_f32_buf, c_out * c_in, 0.0);
                for phase in 0..stride {
                    for oc in 0..c_out {
                        let row = &mut w_f32[oc * c_in..(oc + 1) * c_in];
                        for (ic, slot) in row.iter_mut().enumerate() {
                            *slot = weight.get_f32((ic * c_out + oc) * k_size + phase);
                        }
                    }
                    sgemm_nt_f32_f32(
                        pool,
                        t_in,
                        c_out,
                        c_in,
                        input,
                        c_in,
                        w_f32,
                        c_in,
                        Some(&self.bias),
                        &mut out[phase * c_out..],
                        ldc,
                        0.0,
                    );

                    let k_lag = stride + phase;
                    for oc in 0..c_out {
                        let row = &mut w_f32[oc * c_in..(oc + 1) * c_in];
                        for (ic, slot) in row.iter_mut().enumerate() {
                            *slot = weight.get_f32((ic * c_out + oc) * k_size + k_lag);
                        }
                    }
                    if *has_prev {
                        sgemm_nt_f32_f32(
                            pool,
                            1,
                            c_out,
                            c_in,
                            prev_frame,
                            c_in,
                            w_f32,
                            c_in,
                            None,
                            &mut out[phase * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                    if t_in > 1 {
                        let m = t_in - 1;
                        sgemm_nt_f32_f32(
                            pool,
                            m,
                            c_out,
                            c_in,
                            &input[..m * c_in],
                            c_in,
                            w_f32,
                            c_in,
                            None,
                            &mut out[(stride + phase) * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                }
            }
        }

        prev_frame.copy_from_slice(&input[(t_in - 1) * c_in..t_in * c_in]);
        *has_prev = true;
    }
}

/// Final `CausalConv1d(64 -> 1, k=7, d=1)` unpacked as `[7, 64]` for direct dot product.
pub(super) struct FinalAudioConv1d {
    pub(super) weight_kc: Vec<f32>, // [7, 64]
    pub(super) bias: f32,
    pub(super) c_in: usize,
    pub(super) kernel: usize,
}

impl FinalAudioConv1d {
    pub(super) fn load(container: &QttsContainer, prefix: &str) -> Result<Self, TtsError> {
        let w = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if w.ndim != 3 || w.shape[0] != 1 || bias.len() != 1 {
            return Err(TtsError::InvalidModel(format!(
                "invalid final conv at {prefix}: shape={:?} bias={}",
                w.shape,
                bias.len()
            )));
        }
        let c_in = w.shape[1];
        let kernel = w.shape[2];
        let mut weight_kc = vec![0.0f32; kernel * c_in];
        for ic in 0..c_in {
            for k in 0..kernel {
                weight_kc[k * c_in + ic] = w.get_f32(ic * kernel + k);
            }
        }
        Ok(Self {
            weight_kc,
            bias: bias[0],
            c_in,
            kernel,
        })
    }

    pub(super) fn left_pad(&self) -> usize {
        self.kernel - 1
    }

    pub(super) fn forward_stateful_tanh(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_len: usize,
        hist: &mut [f32],
        out: &mut [f32],
    ) {
        let c = self.c_in;
        let k_size = self.kernel;
        let pad = self.left_pad();
        debug_assert_eq!(input.len(), t_len * c);
        debug_assert_eq!(out.len(), t_len);
        debug_assert_eq!(hist.len(), pad * c);
        if t_len == 0 {
            return;
        }

        let hist_ref: &[f32] = hist;
        let w_kc = &self.weight_kc;
        let bias = self.bias;

        const GRAIN: usize = 256;
        pool.parallel_chunks_mut(out, GRAIN, |chunk_idx, dst| {
            let t_start = chunk_idx * GRAIN;
            // Prefix frames (`t < pad`) may tap into `hist_ref`.
            let prefix_frames = pad.saturating_sub(t_start).min(dst.len());
            for (dt, out_sample) in dst[..prefix_frames].iter_mut().enumerate() {
                let t = t_start + dt;
                let mut acc = bias;
                for k in 0..k_size {
                    let tap = k_size - 1 - k;
                    let src_row = if t >= tap {
                        &input[(t - tap) * c..(t - tap + 1) * c]
                    } else {
                        let h_idx = pad - (tap - t);
                        &hist_ref[h_idx * c..(h_idx + 1) * c]
                    };
                    let w_row = &w_kc[k * c..(k + 1) * c];
                    for (&s, &w) in src_row.iter().zip(w_row.iter()) {
                        acc += s * w;
                    }
                }
                *out_sample = acc.tanh();
            }
            // Interior frames (`t >= pad`): branch-free direct indexing into `input`.
            for (dt, out_sample) in dst[prefix_frames..].iter_mut().enumerate() {
                let t = t_start + prefix_frames + dt;
                let mut acc = bias;
                for k in 0..k_size {
                    let tap = k_size - 1 - k;
                    let src_row = &input[(t - tap) * c..(t - tap + 1) * c];
                    let w_row = &w_kc[k * c..(k + 1) * c];
                    for (&s, &w) in src_row.iter().zip(w_row.iter()) {
                        acc += s * w;
                    }
                }
                *out_sample = acc.tanh();
            }
        });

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

struct VaeResidualUnit<'a> {
    act1: Snake1dParams,
    dw_conv: DepthwiseConv1d,
    act2: Snake1dParams,
    pw_conv: PointwiseConv1d<'a>,
}

pub(super) struct VaeDecoderBlock<'a> {
    sr_cond: Option<(Vec<f32>, Vec<f32>)>, // optional VoxCPM2 (scale[in_ch], bias[in_ch])
    act: Snake1dParams,
    transconv: CausalTransConv1d<'a>,
    res_units: Vec<VaeResidualUnit<'a>>,
}

/// Stateful causal ring-buffer state for exact, zero-overlap-waste streaming `AudioVAE` decoding.
pub struct AudioVaeStreamState {
    pub(super) init_dw_hist: Vec<f32>,
    block_prev_frames: Vec<(Vec<f32>, bool)>,
    res_dw_hists: Vec<Vec<Vec<f32>>>,
    final_conv_hist: Vec<f32>,
    // Reusable activation scratch buffers
    buf_x: Vec<f32>,
    buf_y: Vec<f32>,
    buf_tmp1: Vec<f32>,
    buf_tmp2: Vec<f32>,
    w_f16_buf: Vec<u16>,
    w_f32_buf: Vec<f32>,
    a_q8_buf: Vec<i8>,
    a_sc_buf: Vec<f32>,
}

impl AudioVaeStreamState {
    /// Reset causal convolution history for a new sentence while retaining scratch capacity.
    pub fn reset(&mut self) {
        self.init_dw_hist.fill(0.0);
        for (prev_frame, has_prev) in &mut self.block_prev_frames {
            prev_frame.fill(0.0);
            *has_prev = false;
        }
        for blk_hists in &mut self.res_dw_hists {
            for h in blk_hists {
                h.fill(0.0);
            }
        }
        self.final_conv_hist.fill(0.0);
    }
}

/// Zero-copy `VoxCPM 1.5` 44.1 kHz Causal `AudioVAE` Decoder (`[7, 7, 6, 3, 2]` = `1764×`).
pub struct AudioVaeDecoder<'a> {
    pub sample_rate: u32,
    pub latent_dim: usize,
    pub hop_length: usize,
    pub decoder_rates: Vec<usize>,
    pub(super) init_dw: DepthwiseConv1d,
    pub(super) init_pw: PointwiseConv1d<'a>,
    pub(super) blocks: Vec<VaeDecoderBlock<'a>>,
    pub(super) final_act: Snake1dParams,
    pub(super) final_conv: FinalAudioConv1d,
}

impl<'a> AudioVaeDecoder<'a> {
    pub fn load(container: &'a QttsContainer, dims: &VoxCpm15Dims) -> Result<Self, TtsError> {
        Self::load_with_precision(container, dims, VocoderPrecision::Auto)
    }

    pub fn load_with_precision(
        container: &'a QttsContainer,
        dims: &VoxCpm15Dims,
        precision: VocoderPrecision,
    ) -> Result<Self, TtsError> {
        let use_int8 = precision.use_int8(has_arm_i8mm_w8a8());
        let root = "audio_vae.decoder.model";
        let init_dw = DepthwiseConv1d::load(container, &format!("{root}.0"), 1)?;
        let init_pw = PointwiseConv1d::load(container, &format!("{root}.1"), use_int8)?;

        if init_dw.channels != dims.feat_dim
            || init_pw.c_in != init_dw.channels
            || init_pw.c_out != dims.decoder_dim
        {
            return Err(TtsError::InvalidModel(
                "AudioVAE input channel mismatch".into(),
            ));
        }
        let mut channels = init_pw.c_out;
        let sr_bucket = dims
            .sr_bin_boundaries
            .iter()
            .filter(|&&b| dims.sample_rate > b)
            .count();
        let mut blocks = Vec::with_capacity(dims.decoder_rates.len());
        for (i, &stride) in dims.decoder_rates.iter().enumerate() {
            let block_idx = 2 + i;
            let bp = format!("{root}.{block_idx}.block");
            let sr_scale_name =
                format!("audio_vae.decoder.sr_cond_model.{block_idx}.scale_embed.weight");
            let sr_bias_name =
                format!("audio_vae.decoder.sr_cond_model.{block_idx}.bias_embed.weight");
            let sr_cond = if container.tensor_bytes(&sr_scale_name).is_some()
                && container.tensor_bytes(&sr_bias_name).is_some()
            {
                let sc_all = container.tensor_f32_vec(&sr_scale_name)?;
                let bi_all = container.tensor_f32_vec(&sr_bias_name)?;
                let buckets = sc_all.len() / channels.max(1);
                if buckets == 0
                    || sc_all.len() != buckets * channels
                    || bi_all.len() != buckets * channels
                {
                    return Err(TtsError::InvalidModel(format!(
                        "invalid AudioVAE sr_cond_model.{block_idx} shape"
                    )));
                }
                let idx = sr_bucket.min(buckets - 1);
                Some((
                    sc_all[idx * channels..(idx + 1) * channels].to_vec(),
                    bi_all[idx * channels..(idx + 1) * channels].to_vec(),
                ))
            } else {
                None
            };
            let act = Snake1dParams::load(container, &format!("{bp}.0.alpha"))?;
            let transconv =
                CausalTransConv1d::load(container, &format!("{bp}.1"), stride, use_int8)?;
            let mut res_units = Vec::with_capacity(RESUNIT_DILATIONS.len());
            for (r_idx, &dil) in RESUNIT_DILATIONS.iter().enumerate() {
                let rp = format!("{bp}.{}.block", 2 + r_idx);
                res_units.push(VaeResidualUnit {
                    act1: Snake1dParams::load(container, &format!("{rp}.0.alpha"))?,
                    dw_conv: DepthwiseConv1d::load(container, &format!("{rp}.1"), dil)?,
                    act2: Snake1dParams::load(container, &format!("{rp}.2.alpha"))?,
                    pw_conv: PointwiseConv1d::load(container, &format!("{rp}.3"), use_int8)?,
                });
            }
            let out = transconv.c_out;
            if act.alpha.len() != channels
                || transconv.c_in != channels
                || res_units.iter().any(|r| {
                    r.act1.alpha.len() != out
                        || r.act2.alpha.len() != out
                        || r.dw_conv.channels != out
                        || r.pw_conv.c_in != out
                        || r.pw_conv.c_out != out
                })
            {
                return Err(TtsError::InvalidModel(format!(
                    "inconsistent AudioVAE block {bp}"
                )));
            }
            channels = out;
            blocks.push(VaeDecoderBlock {
                sr_cond,
                act,
                transconv,
                res_units,
            });
        }

        let final_idx = 2 + dims.decoder_rates.len();
        let final_act = Snake1dParams::load(container, &format!("{root}.{final_idx}.alpha"))?;
        let final_conv = FinalAudioConv1d::load(container, &format!("{root}.{}", final_idx + 1))?;

        if final_act.alpha.len() != channels || final_conv.c_in != channels {
            return Err(TtsError::InvalidModel(
                "AudioVAE output channel mismatch".into(),
            ));
        }
        Ok(Self {
            sample_rate: dims.sample_rate,
            latent_dim: init_dw.channels,
            hop_length: dims.hop_length,
            decoder_rates: dims.decoder_rates.clone(),
            init_dw,
            init_pw,
            blocks,
            final_act,
            final_conv,
        })
    }

    pub fn new_stream_state(&self) -> AudioVaeStreamState {
        let init_dw_hist = vec![0.0f32; self.init_dw.left_pad() * self.init_dw.channels];
        let mut block_prev_frames = Vec::with_capacity(self.blocks.len());
        let mut res_dw_hists = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            block_prev_frames.push((vec![0.0f32; blk.transconv.c_in], false));
            let mut u_hists = Vec::with_capacity(blk.res_units.len());
            for ru in &blk.res_units {
                u_hists.push(vec![0.0f32; ru.dw_conv.left_pad() * ru.dw_conv.channels]);
            }
            res_dw_hists.push(u_hists);
        }
        let final_conv_hist = vec![0.0f32; self.final_conv.left_pad() * self.final_conv.c_in];
        AudioVaeStreamState {
            init_dw_hist,
            block_prev_frames,
            res_dw_hists,
            final_conv_hist,
            buf_x: Vec::new(),
            buf_y: Vec::new(),
            buf_tmp1: Vec::new(),
            buf_tmp2: Vec::new(),
            w_f16_buf: Vec::new(),
            w_f32_buf: Vec::new(),
            a_q8_buf: Vec::new(),
            a_sc_buf: Vec::new(),
        }
    }

    /// Decode `t_frames` time-major latents (`[t_frames, 64]`) into `t_frames * hop_length`
    /// `44.1 kHz` mono `f32` samples using stateful causal buffers (mathematically identical
    /// to full-sequence `decode_full` when called chunk-by-chunk!).
    pub fn decode_chunk_stateful(
        &self,
        pool: &ClusterThreadPool,
        state: &mut AudioVaeStreamState,
        latents_tm: &[f32],
        t_frames: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        // Release-mode runtime bounds & state layout validation (closes P0-3):
        // Never allow mismatched slices or foreign AudioVaeStreamState to enter unsafe kernels.
        let expected_latents = t_frames
            .checked_mul(self.latent_dim)
            .ok_or_else(|| TtsError::InvalidArgument("AudioVAE latent size overflow".into()))?;
        if latents_tm.len() != expected_latents {
            return Err(TtsError::InvalidArgument(format!(
                "AudioVAE latents length mismatch: got {}, expected {} ({}x{})",
                latents_tm.len(),
                expected_latents,
                t_frames,
                self.latent_dim
            )));
        }
        let expected_init_hist = self
            .init_dw
            .left_pad()
            .checked_mul(self.init_dw.channels)
            .ok_or_else(|| TtsError::InvalidModel("AudioVAE init_dw history overflow".into()))?;
        if state.init_dw_hist.len() != expected_init_hist
            || state.block_prev_frames.len() != self.blocks.len()
            || state.res_dw_hists.len() != self.blocks.len()
            || state.final_conv_hist.len()
                != self
                    .final_conv
                    .left_pad()
                    .saturating_mul(self.final_conv.c_in)
        {
            return Err(TtsError::InvalidArgument(
                "AudioVAE stream state layout does not match decoder".into(),
            ));
        }
        for (bi, blk) in self.blocks.iter().enumerate() {
            if state.block_prev_frames[bi].0.len() != blk.transconv.c_in
                || state.res_dw_hists[bi].len() != blk.res_units.len()
            {
                return Err(TtsError::InvalidArgument(format!(
                    "AudioVAE stream state block {bi} layout mismatch"
                )));
            }
            for (ui, ru) in blk.res_units.iter().enumerate() {
                let exp_ru = ru
                    .dw_conv
                    .left_pad()
                    .saturating_mul(ru.dw_conv.channels);
                if state.res_dw_hists[bi][ui].len() != exp_ru {
                    return Err(TtsError::InvalidArgument(format!(
                        "AudioVAE stream state block {bi} res_unit {ui} history mismatch"
                    )));
                }
            }
        }
        if t_frames == 0 {
            return Ok(Vec::new());
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        // Verify total upsampled frame count won't overflow intermediate buffers
        let mut check_t = t_frames;
        for blk in &self.blocks {
            check_t = check_t
                .checked_mul(blk.transconv.stride)
                .ok_or_else(|| TtsError::InvalidArgument("AudioVAE upsampled length overflow".into()))?;
            if check_t
                .checked_mul(blk.transconv.c_out)
                .is_none_or(|elems| elems > isize::MAX as usize / std::mem::size_of::<f32>())
            {
                return Err(TtsError::InvalidArgument(
                    "AudioVAE activation buffer size overflow".into(),
                ));
            }
        }

        // model.0: depthwise CausalConv1d(64 -> 64, k=7)
        let init_tmp_len = t_frames
            .checked_mul(self.init_dw.channels)
            .ok_or_else(|| TtsError::InvalidArgument("AudioVAE init_dw buffer overflow".into()))?;
        {
            let tmp1 = ensure_scratch(&mut state.buf_tmp1, init_tmp_len, 0.0);
            self.init_dw.forward_stateful(
                pool,
                latents_tm,
                t_frames,
                &mut state.init_dw_hist,
                tmp1,
            );
        }

        // model.1: pointwise CausalConv1d(64 -> decoder_dim, k=1)
        let mut cur_t = t_frames;
        let mut cur_c = self.init_pw.c_out;
        let mut cur_len = cur_t * cur_c;
        {
            let tmp1 = &state.buf_tmp1[..init_tmp_len];
            let x = ensure_scratch(&mut state.buf_x, cur_len, 0.0);
            self.init_pw.forward(
                pool,
                tmp1,
                cur_t,
                &mut state.w_f32_buf,
                &mut state.a_q8_buf,
                &mut state.a_sc_buf,
                x,
                false,
            );
        }

        // model.2..: 5 (v1.5) or 6 (v2) CausalDecoderBlocks
        for (bi, blk) in self.blocks.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            // Optional VoxCPM2 SampleRateConditionLayer: x = x * scale + bias
            if let Some((sr_scale, sr_bias)) = blk.sr_cond.as_ref() {
                for t in 0..cur_t {
                    let row = &mut state.buf_x[t * cur_c..(t + 1) * cur_c];
                    for c in 0..cur_c {
                        row[c] = row[c] * sr_scale[c] + sr_bias[c];
                    }
                }
            }
            // block.0: Snake1d(in_ch) in-place on buf_x
            blk.act
                .apply_inplace(pool, &mut state.buf_x[..cur_len], cur_t);

            // block.1: polyphase CausalTransposeConv1d(in_ch -> out_ch, stride=s)
            let next_t = cur_t * blk.transconv.stride;
            let next_c = blk.transconv.c_out;
            let next_len = next_t * next_c;
            {
                let x = &state.buf_x[..cur_len];
                let y = ensure_scratch(&mut state.buf_y, next_len, 0.0);
                let (prev_frame, has_prev) = &mut state.block_prev_frames[bi];
                blk.transconv.forward_stateful(
                    pool,
                    x,
                    cur_t,
                    prev_frame,
                    has_prev,
                    &mut state.w_f16_buf,
                    &mut state.w_f32_buf,
                    &mut state.a_q8_buf,
                    &mut state.a_sc_buf,
                    y,
                );
            }
            std::mem::swap(&mut state.buf_x, &mut state.buf_y);
            cur_t = next_t;
            cur_c = next_c;
            cur_len = next_len;

            // block.2..4: 3 CausalResidualUnits (d = 1, 3, 9)
            ensure_scratch(&mut state.buf_tmp1, cur_len, 0.0);
            ensure_scratch(&mut state.buf_tmp2, cur_len, 0.0);
            for (ri, ru) in blk.res_units.iter().enumerate() {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                // Snake1d out-of-place: buf_x -> buf_tmp1 (preserving residual in buf_x)
                ru.act1.apply_into(
                    pool,
                    &state.buf_x[..cur_len],
                    &mut state.buf_tmp1[..cur_len],
                    cur_t,
                );
                // Depthwise CausalConv1d: buf_tmp1 -> buf_tmp2
                ru.dw_conv.forward_stateful(
                    pool,
                    &state.buf_tmp1[..cur_len],
                    cur_t,
                    &mut state.res_dw_hists[bi][ri],
                    &mut state.buf_tmp2[..cur_len],
                );
                // Snake1d in-place on buf_tmp2
                ru.act2
                    .apply_inplace(pool, &mut state.buf_tmp2[..cur_len], cur_t);
                // Pointwise 1×1 Conv1d fused with residual add directly into buf_x!
                ru.pw_conv.forward(
                    pool,
                    &state.buf_tmp2[..cur_len],
                    cur_t,
                    &mut state.w_f32_buf,
                    &mut state.a_q8_buf,
                    &mut state.a_sc_buf,
                    &mut state.buf_x[..cur_len],
                    true,
                );
            }
        }

        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        // model.7: Snake1d(64)
        self.final_act
            .apply_inplace(pool, &mut state.buf_x[..cur_len], cur_t);

        // model.8 + model.9: CausalConv1d(64 -> 1, k=7) + tanh
        let mut audio = vec![0.0f32; cur_t];
        self.final_conv.forward_stateful_tanh(
            pool,
            &state.buf_x[..cur_len],
            cur_t,
            &mut state.final_conv_hist,
            &mut audio,
        );
        Ok(audio)
    }

    /// Decode an entire sequence of time-major latents (`[t_frames, 64]`) at once.
    pub fn decode_full(
        &self,
        pool: &ClusterThreadPool,
        latents_tm: &[f32],
        t_frames: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        let mut state = self.new_stream_state();
        self.decode_chunk_stateful(pool, &mut state, latents_tm, t_frames, cancel)
    }
}

// ============================================================================
// 7. Stateful Windowed-Sinc 44.1 kHz -> 24 kHz Resampler (for frozen C-ABI)
// ============================================================================

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const RESAMPLER_HALF_TAPS: usize = 8;
const RESAMPLER_TAPS: usize = 2 * RESAMPLER_HALF_TAPS + 1;
const POLYPHASE_MAX_PHASES: usize = 256;

/// Compute raw (un-normalized) 17-tap Hann-windowed sinc weights in `f64` for fractional phase
/// `frac in [0, 1)`, returning their exact `f64` sum `w_sum`.
#[inline]
fn compute_sinc_taps(cutoff: f64, frac: f64, taps_out: &mut [f64; RESAMPLER_TAPS]) -> f64 {
    let win_radius = (RESAMPLER_HALF_TAPS as f64) + 1.0;
    let ht = RESAMPLER_HALF_TAPS as isize;
    let mut w_sum = 0.0f64;
    for (tap_idx, k) in (-ht..=ht).enumerate() {
        let dx = (k as f64) - frac;
        if dx.abs() < win_radius {
            let sinc = if dx.abs() < 1e-9 {
                2.0 * cutoff
            } else {
                let a = 2.0 * std::f64::consts::PI * cutoff * dx;
                a.sin() / (std::f64::consts::PI * dx)
            };
            let w_hann = 0.5 * (1.0 + (std::f64::consts::PI * dx / win_radius).cos());
            let w = sinc * w_hann;
            taps_out[tap_idx] = w;
            w_sum += w;
        } else {
            taps_out[tap_idx] = 0.0;
        }
    }
    w_sum
}

/// Convolve one output sample using raw `f64` taps and exact `f64` denominator `w_sum`,
/// matching the legacy `f64` filter arithmetic bit-for-bit.
#[inline(always)]
fn convolve_resampler_sample(
    history: &[f32],
    sample_idx: usize,
    w: &[f64],
    w_sum: f64,
) -> f32 {
    let len = history.len();
    let acc = if sample_idx >= RESAMPLER_HALF_TAPS && sample_idx + RESAMPLER_HALF_TAPS < len {
        let slice =
            &history[sample_idx - RESAMPLER_HALF_TAPS..sample_idx + RESAMPLER_HALF_TAPS + 1];
        let mut sum = 0.0f64;
        for (&s, &wk) in slice.iter().zip(w.iter()) {
            sum += (s as f64) * wk;
        }
        sum
    } else {
        let center = sample_idx as isize;
        let ht_i = RESAMPLER_HALF_TAPS as isize;
        let mut sum = 0.0f64;
        for (tap_idx, &wk) in w.iter().enumerate() {
            let idx = center + (tap_idx as isize - ht_i);
            if idx >= 0 && (idx as usize) < len {
                sum += (history[idx as usize] as f64) * wk;
            }
        }
        sum
    };
    let val = if w_sum.abs() > 1e-9 {
        (acc / w_sum) as f32
    } else {
        0.0
    };
    val.clamp(-1.0, 1.0)
}

struct PolyphaseTable {
    /// Raw (un-normalized) `[out_phases, RESAMPLER_TAPS]` Hann-windowed sinc filter bank in `f64`.
    weights: Vec<f64>,
    /// Exact `f64` denominator `w_sum` per phase (`[out_phases]`), preserving bit-exact
    /// `(acc / w_sum) as f32` parity with the legacy `f64` filter arithmetic.
    w_sums: Vec<f64>,
}

/// High-quality, click-free stateful streaming resampler from `44,100 Hz` / `48,000 Hz` -> `24,000 Hz`
/// (and arbitrary rational sample-rate ratios) using a 17-tap Hann-windowed low-pass sinc kernel.
///
/// Uses exact integer quotient/remainder stepping `(sample_idx, phase_rem, in_step, out_phases)`
/// in BOTH cached (`out_phases <= 256`) and on-demand fallback (`out_phases > 256`) paths.
/// Exact rational stepping intentionally eliminates legacy repeated-addition `pos += step` drift
/// (for example, `44,100 -> 24,000` on 7,056 samples emits exact 3,840 samples, and
/// `32,000 -> 44,100` on 32,000 samples emits exact 44,100 samples).
///
/// When `out_rate / gcd(in, out) <= 256`, raw `f64` taps and per-phase `f64` denominators `w_sum`
/// are precomputed once (zero per-sample `sin()`/`cos()`, bit-exact `f64` accumulation).
pub struct StreamingResampler {
    in_rate_u32: u32,
    out_rate_u32: u32,
    in_step: u64,
    out_phases: u64,
    cutoff: f64,
    half_taps: usize,
    polyphase: Option<PolyphaseTable>,
    sample_idx: usize,
    phase_rem: u64,
    history: Vec<f32>,
}

impl StreamingResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        let half_taps = RESAMPLER_HALF_TAPS;
        if in_rate == 0 || out_rate == 0 {
            return Self {
                in_rate_u32: in_rate,
                out_rate_u32: out_rate,
                in_step: 0,
                out_phases: 0,
                cutoff: 0.46,
                half_taps,
                polyphase: None,
                sample_idx: 0,
                phase_rem: 0,
                history: Vec::new(),
            };
        }

        let in_f = in_rate as f64;
        let out_f = out_rate as f64;
        // Cutoff slightly below Nyquist of output rate to suppress aliasing
        let cutoff = if out_f < in_f {
            0.46 * (out_f / in_f)
        } else {
            0.46
        };

        let g = gcd_u64(u64::from(in_rate), u64::from(out_rate));
        let in_step = u64::from(in_rate) / g;
        let out_phases = u64::from(out_rate) / g;

        let polyphase = if in_rate != out_rate && out_phases <= POLYPHASE_MAX_PHASES as u64 {
            let out_phases_usize = out_phases as usize;
            let mut weights = vec![0.0f64; out_phases_usize * RESAMPLER_TAPS];
            let mut w_sums = vec![0.0f64; out_phases_usize];
            let mut tap_buf = [0.0f64; RESAMPLER_TAPS];
            for (p, w_sum_slot) in w_sums.iter_mut().enumerate() {
                let frac = (p as f64) / (out_phases as f64);
                let w_sum = compute_sinc_taps(cutoff, frac, &mut tap_buf);
                weights[p * RESAMPLER_TAPS..(p + 1) * RESAMPLER_TAPS].copy_from_slice(&tap_buf);
                *w_sum_slot = w_sum;
            }
            Some(PolyphaseTable { weights, w_sums })
        } else {
            None
        };

        Self {
            in_rate_u32: in_rate,
            out_rate_u32: out_rate,
            in_step,
            out_phases,
            cutoff,
            half_taps,
            polyphase,
            sample_idx: 0,
            phase_rem: 0,
            history: Vec::new(),
        }
    }

    /// Reset streaming history and phase position for a new sentence without reallocating the filter table.
    pub fn reset(&mut self) {
        self.history.clear();
        self.sample_idx = 0;
        self.phase_rem = 0;
    }

    /// Push a chunk of input samples and emit resampled output samples.
    pub fn push(&mut self, input: &[f32], is_final: bool) -> Vec<f32> {
        self.convert(input, is_final).into_owned()
    }

    /// Borrow decoder samples when the consumer accepts the native rate.
    pub(super) fn convert<'a>(&mut self, input: &'a [f32], is_final: bool) -> std::borrow::Cow<'a, [f32]> {
        if self.in_rate_u32 == 0 || self.out_rate_u32 == 0 {
            if is_final {
                self.reset();
            }
            return std::borrow::Cow::Borrowed(&[]);
        }
        if self.in_rate_u32 == self.out_rate_u32 {
            return std::borrow::Cow::Borrowed(input);
        }
        self.history.extend_from_slice(input);
        let len = self.history.len();
        if len == 0 {
            if is_final {
                self.reset();
            }
            return std::borrow::Cow::Borrowed(&[]);
        }

        let safe_end_idx = if is_final {
            len
        } else {
            len.saturating_sub(self.half_taps + 2)
        };
        if safe_end_idx <= self.sample_idx {
            if is_final {
                self.reset();
            }
            return std::borrow::Cow::Borrowed(&[]);
        }

        let remaining = safe_end_idx - self.sample_idx;
        let in_step = self.in_step;
        let out_phases = self.out_phases;
        let est = ((remaining as u64).saturating_mul(out_phases) / in_step.max(1))
            .min(usize::MAX as u64) as usize
            + 2;
        let mut out = Vec::with_capacity(est);
        let history = &self.history;

        if let Some(ref poly) = self.polyphase {
            let weights = &poly.weights;
            let w_sums = &poly.w_sums;
            while self.sample_idx < safe_end_idx {
                let p = self.phase_rem as usize;
                let w = &weights[p * RESAMPLER_TAPS..(p + 1) * RESAMPLER_TAPS];
                let w_sum = w_sums[p];
                out.push(convolve_resampler_sample(history, self.sample_idx, w, w_sum));

                let next_num = self.phase_rem + in_step;
                self.sample_idx += (next_num / out_phases) as usize;
                self.phase_rem = next_num % out_phases;
            }
        } else {
            let mut tap_buf = [0.0f64; RESAMPLER_TAPS];
            while self.sample_idx < safe_end_idx {
                let frac = (self.phase_rem as f64) / (out_phases as f64);
                let w_sum = compute_sinc_taps(self.cutoff, frac, &mut tap_buf);
                out.push(convolve_resampler_sample(
                    history,
                    self.sample_idx,
                    &tap_buf,
                    w_sum,
                ));

                let next_num = self.phase_rem + in_step;
                self.sample_idx += (next_num / out_phases) as usize;
                self.phase_rem = next_num % out_phases;
            }
        }

        // Trim consumed prefix while keeping `half_taps + 1` left context
        let drop_n = self.sample_idx.saturating_sub(self.half_taps + 1);
        if drop_n > 0 && drop_n <= self.history.len() {
            self.history.drain(0..drop_n);
            self.sample_idx -= drop_n;
        }
        if is_final {
            self.reset();
        }
        out.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_hal::quant::{f16_from_f32_finite, QuantDType};
    use voice_hal::{ClusterRole, DeviceProfile};

    /// Exact f64 windowed-sinc reference matching the legacy `StreamingResampler` filter arithmetic
    /// evaluated at exact rational positions `n * in_step / out_phases`.
    ///
    /// Note: Exact rational integer stepping intentionally fixes legacy repeated-addition `pos += step`
    /// floating-point drift (for example, `44,100 -> 24,000` on 7,056 samples emits exact 3,840
    /// samples instead of drifting across long streams).
    fn reference_resample_f64(input: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
        if in_rate == 0 || out_rate == 0 {
            return Vec::new();
        }
        if in_rate == out_rate {
            return input.to_vec();
        }
        if input.is_empty() {
            return Vec::new();
        }
        let in_f = in_rate as f64;
        let out_f = out_rate as f64;
        let cutoff = if out_f < in_f {
            0.46 * (out_f / in_f)
        } else {
            0.46
        };
        let half_taps = 8isize;
        let win_radius = (half_taps as f64) + 1.0;
        let g = gcd_u64(u64::from(in_rate), u64::from(out_rate));
        let in_step = u64::from(in_rate) / g;
        let out_phases = u64::from(out_rate) / g;

        let len = input.len();
        let mut out = Vec::new();
        let mut n = 0u64;
        loop {
            let num = n * in_step;
            let sample_idx = (num / out_phases) as usize;
            if sample_idx >= len {
                break;
            }
            let frac = ((num % out_phases) as f64) / (out_phases as f64);
            let center = sample_idx as isize;
            let mut acc = 0.0f64;
            let mut w_sum = 0.0f64;
            for k in -half_taps..=half_taps {
                let idx = center + k;
                let sample = if idx >= 0 && (idx as usize) < len {
                    input[idx as usize] as f64
                } else {
                    0.0
                };
                let dx = (k as f64) - frac;
                if dx.abs() < win_radius {
                    let sinc = if dx.abs() < 1e-9 {
                        2.0 * cutoff
                    } else {
                        let a = 2.0 * std::f64::consts::PI * cutoff * dx;
                        a.sin() / (std::f64::consts::PI * dx)
                    };
                    let w_hann = 0.5 * (1.0 + (std::f64::consts::PI * dx / win_radius).cos());
                    let w = sinc * w_hann;
                    acc += sample * w;
                    w_sum += w;
                }
            }
            let val = if w_sum.abs() > 1e-9 {
                (acc / w_sum) as f32
            } else {
                0.0
            };
            out.push(val.clamp(-1.0, 1.0));
            n += 1;
        }
        out
    }

    fn f32_sample_to_pcm16(sample: f32) -> i16 {
        let mut bytes = [0u8; 2];
        voice_hal::f32_to_pcm16_le(&[sample], &mut bytes);
        i16::from_le_bytes(bytes)
    }

    #[test]
    fn native_chunks_borrow_decoder_storage_and_leave_no_tail() {
        let samples = [0.25, -0.75, 0.0, 0.5, 0.125];
        for hz in [44_100, 48_000] {
            let mut rs = StreamingResampler::new(hz, hz);
            for chunk in samples.chunks(2) {
                let output = rs.convert(chunk, false);
                assert!(std::ptr::eq(output.as_ref(), chunk));
            }
            assert!(rs.convert(&[], true).is_empty());
            assert_eq!(rs.convert(&samples, true).as_ref(), samples);
        }
    }

    #[test]
    fn streaming_resampler_polyphase_matches_f64_reference_and_reset_parity() {
        let signal: Vec<f32> = (0..4096)
            .map(|i| {
                let t = i as f32;
                0.45 * (t * 0.073).sin() + 0.30 * (t * 0.191).cos() + 0.15 * (t * 0.41).sin()
            })
            .collect();

        // Cover polyphase ratios (<= 256 phases), passthrough (1:1), and on-demand f64 fallback (> 256 phases).
        let cases = [
            (48_000u32, 24_000u32, true),
            (44_100u32, 24_000u32, true),
            (16_000u32, 24_000u32, true),
            (22_050u32, 24_000u32, true),
            (24_000u32, 24_000u32, false),
            (44_100u32, 22_051u32, false),
        ];

        for (in_sr, out_sr, expect_poly) in cases {
            let mut rs_one = StreamingResampler::new(in_sr, out_sr);
            assert_eq!(
                rs_one.polyphase.is_some(),
                expect_poly,
                "unexpected polyphase dispatch for {in_sr}->{out_sr}"
            );
            let one_shot = rs_one.push(&signal, true);
            let expected = reference_resample_f64(&signal, in_sr, out_sr);
            assert_eq!(
                one_shot.len(),
                expected.len(),
                "length mismatch for {in_sr}->{out_sr}"
            );
            assert!(
                one_shot.iter().all(|v| v.is_finite()),
                "non-finite output for {in_sr}->{out_sr}"
            );
            assert!(
                one_shot
                    .iter()
                    .zip(expected.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "one-shot did not match exact f64 reference bit-for-bit for {in_sr}->{out_sr}"
            );

            // Multi-chunk streaming parity (varying chunk sizes including smaller than half_taps).
            let mut rs_stream = StreamingResampler::new(in_sr, out_sr);
            let mut streamed = Vec::new();
            let chunk_sizes = [3usize, 17, 1, 251, 509, 97];
            let mut off = 0usize;
            let mut ci = 0usize;
            while off < signal.len() {
                let take = chunk_sizes[ci % chunk_sizes.len()].min(signal.len() - off);
                streamed.extend_from_slice(&rs_stream.push(&signal[off..off + take], false));
                off += take;
                ci += 1;
            }
            streamed.extend_from_slice(&rs_stream.push(&[], true));
            assert_eq!(
                streamed.len(),
                one_shot.len(),
                "streaming length mismatch for {in_sr}->{out_sr}"
            );
            assert!(
                streamed
                    .iter()
                    .zip(one_shot.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "streaming vs one-shot was not bit-exact for {in_sr}->{out_sr}"
            );

            // reset() parity: feed partial state, reset, then re-run and assert exact match.
            let _ = rs_stream.push(&signal[..123], false);
            rs_stream.reset();
            let after_reset = rs_stream.push(&signal, true);
            assert_eq!(
                after_reset, one_shot,
                "reset() failed to restore exact initial state for {in_sr}->{out_sr}"
            );
        }

        // Degenerate zero rates must not panic or hang.
        for (in_sr, out_sr) in [(0u32, 24_000u32), (24_000u32, 0u32), (0u32, 0u32)] {
            let mut rs = StreamingResampler::new(in_sr, out_sr);
            assert!(rs.push(&signal[..32], false).is_empty());
            assert!(rs.push(&signal[32..64], true).is_empty());
            rs.reset();
        }
    }

    #[test]
    fn streaming_resampler_exact_pcm16_parity_and_rational_period_lengths() {
        // Targeted PCM16 rounding-boundary parity check at 48,000 -> 24,000 (phase 0):
        // Pre-normalizing taps in f32 drifted 1 LSB (2892 vs legacy f64 2893) on this impulse.
        const BOUNDARY_SAMPLE: f32 = 6297.0 / 32768.0; // exact 0.192169189453125
        assert_eq!(BOUNDARY_SAMPLE as f64, 0.192169189453125f64);
        let impulse = [BOUNDARY_SAMPLE];
        let legacy_out = reference_resample_f64(&impulse, 48_000, 24_000);
        let mut rs = StreamingResampler::new(48_000, 24_000);
        let fast_out = rs.push(&impulse, true);
        assert_eq!(legacy_out.len(), 1);
        assert_eq!(fast_out.len(), 1);
        assert_eq!(fast_out[0].to_bits(), legacy_out[0].to_bits());
        assert_eq!(f32_sample_to_pcm16(legacy_out[0]), 2893);
        assert_eq!(f32_sample_to_pcm16(fast_out[0]), 2893);

        // Verify exact PCM16 parity on a longer 48,000 -> 24,000 waveform containing the boundary value.
        let mut sig48: Vec<f32> = (0..1024)
            .map(|i| ((i as f32) * 0.137).sin() * 0.65)
            .collect();
        sig48[0] = BOUNDARY_SAMPLE;
        sig48[128] = BOUNDARY_SAMPLE;
        let ref48 = reference_resample_f64(&sig48, 48_000, 24_000);
        let out48 = StreamingResampler::new(48_000, 24_000).push(&sig48, true);
        assert_eq!(out48.len(), 512);
        for (i, (&a, &b)) in out48.iter().zip(ref48.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "48k->24k sample {i} f32 bit mismatch"
            );
            assert_eq!(
                f32_sample_to_pcm16(a),
                f32_sample_to_pcm16(b),
                "48k->24k sample {i} PCM16 mismatch"
            );
        }

        // Exact rational integer stepping intentionally fixes legacy repeated-addition `pos += step`
        // floating-point drift: 44,100 -> 24,000 over 7,056 samples (48 * 147 = 0.16s) emits exact 3,840.
        let sig441: Vec<f32> = (0..7056)
            .map(|i| ((i as f32) * 0.053).sin() * 0.5)
            .collect();
        let out441 = StreamingResampler::new(44_100, 24_000).push(&sig441, true);
        assert_eq!(
            out441.len(),
            3840,
            "44.1k->24k over 7056 samples must emit exact rational period count 3840"
        );
        let ref441 = reference_resample_f64(&sig441, 44_100, 24_000);
        assert_eq!(out441.len(), ref441.len());
        assert!(
            out441
                .iter()
                .zip(ref441.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "44.1k->24k must match exact rational f64 reference bit-for-bit"
        );
    }

    #[test]
    fn streaming_resampler_fallback_large_denominator_exact_period_and_chunk_parity() {
        // 32,000 -> 44,100 reduces to in_step=320, out_phases=441 (> POLYPHASE_MAX_PHASES=256),
        // exercising the on-demand f64 fallback with unified exact integer stepping.
        let signal: Vec<f32> = (0..32_000)
            .map(|i| {
                let t = i as f32;
                0.5 * (t * 0.041).sin() + 0.25 * (t * 0.173).cos()
            })
            .collect();

        let mut rs_one = StreamingResampler::new(32_000, 44_100);
        assert!(
            rs_one.polyphase.is_none(),
            "32000->44100 has 441 phases > 256 and must use on-demand fallback"
        );
        let one_shot = rs_one.push(&signal, true);
        assert_eq!(
            one_shot.len(),
            44_100,
            "32000->44100 over 32000 samples must emit exact full-period count 44100"
        );
        assert!(one_shot.iter().all(|v| v.is_finite()));

        let mut rs_chunked = StreamingResampler::new(32_000, 44_100);
        let mut streamed = Vec::with_capacity(44_100);
        for chunk in signal.chunks(257) {
            streamed.extend_from_slice(&rs_chunked.push(chunk, false));
        }
        streamed.extend_from_slice(&rs_chunked.push(&[], true));
        assert_eq!(streamed.len(), 44_100);
        assert!(
            streamed
                .iter()
                .zip(one_shot.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "32000->44100 chunked(257) + final flush must match one-shot bit-for-bit"
        );
    }

    #[test]
    fn depthwise_and_final_conv_branch_free_interior_match_scalar_reference() {
        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));

        // 1. DepthwiseConv1d across t_len < pad, t_len == pad, and t_len > pad (including 257).
        let c = 12usize;
        let kernel = 7usize;
        let dil = 3usize;
        let dw = DepthwiseConv1d {
            weight_kc: (0..kernel * c)
                .map(|i| ((i as f32) * 0.13).sin() * 0.25)
                .collect(),
            bias: (0..c).map(|i| (i as f32) * 0.03 - 0.15).collect(),
            channels: c,
            kernel,
            dilation: dil,
        };
        let pad = dw.left_pad(); // 18
        for t_len in [5usize, pad, pad + 1, 257] {
            let init_hist: Vec<f32> = (0..pad * c)
                .map(|i| ((i as f32) * 0.07).cos() * 0.4)
                .collect();
            let input: Vec<f32> = (0..t_len * c)
                .map(|i| ((i as f32) * 0.11).sin() * 0.6)
                .collect();

            // Scalar reference
            let mut ref_out = vec![0.0f32; t_len * c];
            for t in 0..t_len {
                for ch in 0..c {
                    let mut acc = dw.bias[ch];
                    for k in 0..kernel {
                        let tap = (kernel - 1 - k) * dil;
                        let s = if t >= tap {
                            input[(t - tap) * c + ch]
                        } else {
                            init_hist[(pad - (tap - t)) * c + ch]
                        };
                        acc += s * dw.weight_kc[k * c + ch];
                    }
                    ref_out[t * c + ch] = acc;
                }
            }

            let mut hist = init_hist.clone();
            let mut out = vec![0.0f32; t_len * c];
            dw.forward_stateful(&pool, &input, t_len, &mut hist, &mut out);
            assert!(out.iter().all(|v| v.is_finite()));
            let max_err = out
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-6, "DepthwiseConv1d t_len={t_len} err={max_err}");
        }

        // 2. FinalAudioConv1d across t_len < pad, t_len == pad, and t_len > pad (including 257).
        let fc = FinalAudioConv1d {
            weight_kc: (0..kernel * c)
                .map(|i| ((i as f32) * 0.17).cos() * 0.15)
                .collect(),
            bias: -0.04,
            c_in: c,
            kernel,
        };
        let fpad = fc.left_pad(); // 6
        for t_len in [3usize, fpad, fpad + 1, 257] {
            let init_hist: Vec<f32> = (0..fpad * c)
                .map(|i| ((i as f32) * 0.05).sin() * 0.3)
                .collect();
            let input: Vec<f32> = (0..t_len * c)
                .map(|i| ((i as f32) * 0.09).cos() * 0.5)
                .collect();

            let mut ref_out = vec![0.0f32; t_len];
            for t in 0..t_len {
                let mut acc = fc.bias;
                for k in 0..kernel {
                    let tap = kernel - 1 - k;
                    for ic in 0..c {
                        let s = if t >= tap {
                            input[(t - tap) * c + ic]
                        } else {
                            init_hist[(fpad - (tap - t)) * c + ic]
                        };
                        acc += s * fc.weight_kc[k * c + ic];
                    }
                }
                ref_out[t] = acc.tanh();
            }

            let mut hist = init_hist.clone();
            let mut out = vec![0.0f32; t_len];
            fc.forward_stateful_tanh(&pool, &input, t_len, &mut hist, &mut out);
            assert!(out.iter().all(|v| v.is_finite()));
            let max_err = out
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-6,
                "FinalAudioConv1d t_len={t_len} err={max_err}"
            );
        }
    }

    #[test]
    fn audio_vae_grow_only_scratch_varying_chunks_and_reset_match_decode_full() {
        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));
        let cancel = CancelToken::new();

        // Build a complete miniature AudioVaeDecoder with 1 upsampling block (stride=2),
        // sr_cond, Snake1d, CausalTransConv1d, and a VaeResidualUnit across all 4 weight/scratch
        // paths (`PretransposedF16`, `Int8Smmla`, `RawF16TapFallback`, `Bf16Fallback`) so EVERY
        // grow-only scratch buffer (`buf_x`, `buf_y`, `buf_tmp1`, `buf_tmp2`, `a_q8_buf`,
        // `a_sc_buf`, `w_f16_buf`, `w_f32_buf`) is exercised and proven resilient to NaN/poison.
        let latent_dim = 16usize;
        let hid_dim = 32usize;
        let out_dim = 32usize;
        let stride = 2usize;
        let tc_k = 2 * stride;

        let init_pw_f32: Vec<f32> = (0..hid_dim * latent_dim)
            .map(|i| ((i as f32) * 0.09).sin() * 0.15)
            .collect();
        let init_pw_f16: Vec<u16> = init_pw_f32
            .iter()
            .map(|&v| f16_from_f32_finite(v))
            .collect();
        let init_pw_f16_bytes: Vec<u8> = init_pw_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let init_pw_bf16_bytes: Vec<u8> = init_pw_f32
            .iter()
            .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();

        // Pre-transposed `[tc_k, out_dim, hid_dim]` taps + raw `[hid_dim, out_dim, tc_k]` layout.
        let tc_taps_f16: Vec<u16> = (0..tc_k * out_dim * hid_dim)
            .map(|i| f16_from_f32_finite(((i as f32) * 0.07).cos() * 0.12))
            .collect();
        let mut tc_raw_f16 = vec![0u16; hid_dim * out_dim * tc_k];
        let mut tc_raw_bf16 = vec![0u16; hid_dim * out_dim * tc_k];
        for ic in 0..hid_dim {
            for oc in 0..out_dim {
                for k in 0..tc_k {
                    let f16_bits = tc_taps_f16[(k * out_dim + oc) * hid_dim + ic];
                    let raw_idx = (ic * out_dim + oc) * tc_k + k;
                    tc_raw_f16[raw_idx] = f16_bits;
                    tc_raw_bf16[raw_idx] = (f16_to_f32(f16_bits).to_bits() >> 16) as u16;
                }
            }
        }
        let tc_raw_f16_bytes: Vec<u8> = tc_raw_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tc_raw_bf16_bytes: Vec<u8> = tc_raw_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();

        let ru_pw_f32: Vec<f32> = (0..out_dim * out_dim)
            .map(|i| ((i as f32) * 0.11).sin() * 0.1)
            .collect();
        let ru_pw_f16: Vec<u16> = ru_pw_f32.iter().map(|&v| f16_from_f32_finite(v)).collect();
        let ru_pw_f16_bytes: Vec<u8> = ru_pw_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ru_pw_bf16_bytes: Vec<u8> = ru_pw_f32
            .iter()
            .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();

        #[derive(Clone, Copy, Debug)]
        enum ScratchPathMode {
            PretransposedF16,
            Int8Smmla,
            RawF16TapFallback,
            Bf16Fallback,
        }

        let poison_scratch = |st: &mut AudioVaeStreamState| {
            for b in [
                &mut st.buf_x,
                &mut st.buf_y,
                &mut st.buf_tmp1,
                &mut st.buf_tmp2,
                &mut st.w_f32_buf,
                &mut st.a_sc_buf,
            ] {
                if b.is_empty() {
                    b.resize(64, f32::NAN);
                } else {
                    b.fill(f32::NAN);
                }
            }
            if st.a_q8_buf.is_empty() {
                st.a_q8_buf.resize(64, 0x7f);
            } else {
                st.a_q8_buf.fill(0x7f);
            }
            if st.w_f16_buf.is_empty() {
                st.w_f16_buf.resize(64, 0x7e00);
            } else {
                st.w_f16_buf.fill(0x7e00);
            }
        };

        // Varying chunk sizes `[3, 1, 5, 2]` (total 11 frames) forces grow -> shrink -> grow -> shrink.
        let chunks = [3usize, 1, 5, 2];
        let total_frames: usize = chunks.iter().sum();
        let expected_samples = total_frames * stride;
        let latents: Vec<f32> = (0..total_frames * latent_dim)
            .map(|i| ((i as f32) * 0.17).sin() * 0.4)
            .collect();

        let mut pretransposed_ref: Option<Vec<f32>> = None;

        for mode in [
            ScratchPathMode::PretransposedF16,
            ScratchPathMode::Int8Smmla,
            ScratchPathMode::RawF16TapFallback,
            ScratchPathMode::Bf16Fallback,
        ] {
            let use_int8 = matches!(mode, ScratchPathMode::Int8Smmla);
            let use_bf16 = matches!(mode, ScratchPathMode::Bf16Fallback);

            let init_pw_i8 =
                use_int8.then(|| pack_f16_matrix_to_i8_smmla(&init_pw_f16, hid_dim, latent_dim));
            let tc_i8 = CausalTransConv1d::pack_taps_i8_if_enabled(
                &tc_taps_f16,
                tc_k,
                out_dim,
                hid_dim,
                use_int8,
            );
            let ru_pw_i8 =
                use_int8.then(|| pack_f16_matrix_to_i8_smmla(&ru_pw_f16, out_dim, out_dim));

            let (tc_weight, tc_taps) = match mode {
                ScratchPathMode::PretransposedF16 | ScratchPathMode::Int8Smmla => {
                    (None, Some(tc_taps_f16.clone()))
                }
                ScratchPathMode::RawF16TapFallback => {
                    let view = FloatWeightView {
                        dtype: QuantDType::F16,
                        bytes: &tc_raw_f16_bytes,
                        shape: [hid_dim, out_dim, tc_k, 0],
                        ndim: 3,
                    };
                    assert!(
                        view.as_f16_slice().is_some(),
                        "raw F16 fallback weight view must be 2-byte aligned"
                    );
                    (Some(view), None)
                }
                ScratchPathMode::Bf16Fallback => (
                    Some(FloatWeightView {
                        dtype: QuantDType::Bf16,
                        bytes: &tc_raw_bf16_bytes,
                        shape: [hid_dim, out_dim, tc_k, 0],
                        ndim: 3,
                    }),
                    None,
                ),
            };

            let decoder = AudioVaeDecoder {
                sample_rate: 48_000,
                latent_dim,
                hop_length: stride,
                decoder_rates: vec![stride],
                init_dw: DepthwiseConv1d {
                    weight_kc: (0..3 * latent_dim)
                        .map(|i| ((i as f32) * 0.13).sin() * 0.2)
                        .collect(),
                    bias: vec![0.02; latent_dim],
                    channels: latent_dim,
                    kernel: 3,
                    dilation: 1,
                },
                init_pw: PointwiseConv1d {
                    weight: FloatWeightView {
                        dtype: if use_bf16 {
                            QuantDType::Bf16
                        } else {
                            QuantDType::F16
                        },
                        bytes: if use_bf16 {
                            &init_pw_bf16_bytes
                        } else {
                            &init_pw_f16_bytes
                        },
                        shape: [hid_dim, latent_dim, 1, 0],
                        ndim: 3,
                    },
                    packed_i8: init_pw_i8,
                    bias: vec![-0.01; hid_dim],
                    c_in: latent_dim,
                    c_out: hid_dim,
                },
                blocks: vec![VaeDecoderBlock {
                    sr_cond: Some((vec![1.05; hid_dim], vec![0.02; hid_dim])),
                    act: Snake1dParams::from_alpha(vec![0.8; hid_dim]),
                    transconv: CausalTransConv1d {
                        weight: tc_weight,
                        taps_mmap_f16: None,
                        taps_f16: tc_taps,
                        taps_i8: tc_i8,
                        bias: vec![0.01; out_dim],
                        c_in: hid_dim,
                        c_out: out_dim,
                        kernel: tc_k,
                        stride,
                    },
                    res_units: vec![VaeResidualUnit {
                        act1: Snake1dParams::from_alpha(vec![1.1; out_dim]),
                        dw_conv: DepthwiseConv1d {
                            weight_kc: (0..5 * out_dim)
                                .map(|i| ((i as f32) * 0.19).cos() * 0.15)
                                .collect(),
                            bias: vec![0.0; out_dim],
                            channels: out_dim,
                            kernel: 5,
                            dilation: 2,
                        },
                        act2: Snake1dParams::from_alpha(vec![0.9; out_dim]),
                        pw_conv: PointwiseConv1d {
                            weight: FloatWeightView {
                                dtype: if use_bf16 {
                                    QuantDType::Bf16
                                } else {
                                    QuantDType::F16
                                },
                                bytes: if use_bf16 {
                                    &ru_pw_bf16_bytes
                                } else {
                                    &ru_pw_f16_bytes
                                },
                                shape: [out_dim, out_dim, 1, 0],
                                ndim: 3,
                            },
                            packed_i8: ru_pw_i8,
                            bias: vec![0.0; out_dim],
                            c_in: out_dim,
                            c_out: out_dim,
                        },
                    }],
                }],
                final_act: Snake1dParams::from_alpha(vec![1.0; out_dim]),
                final_conv: FinalAudioConv1d {
                    weight_kc: (0..7 * out_dim)
                        .map(|i| ((i as f32) * 0.23).sin() * 0.08)
                        .collect(),
                    bias: 0.01,
                    c_in: out_dim,
                    kernel: 7,
                },
            };

            let full = decoder
                .decode_full(&pool, &latents, total_frames, &cancel)
                .expect("decode_full ok");
            assert_eq!(full.len(), expected_samples, "{mode:?} decode_full len");
            assert!(
                full.iter().all(|v| v.is_finite()),
                "{mode:?} decode_full produced non-finite output"
            );

            // Poison all scratch buffers BEFORE the first decode_chunk_stateful call.
            let mut state = decoder.new_stream_state();
            poison_scratch(&mut state);
            let mut streamed = Vec::with_capacity(expected_samples);
            let mut off = 0usize;
            for &ch in &chunks {
                let slice = &latents[off * latent_dim..(off + ch) * latent_dim];
                let part = decoder
                    .decode_chunk_stateful(&pool, &mut state, slice, ch, &cancel)
                    .expect("chunk ok");
                assert_eq!(part.len(), ch * stride, "{mode:?} chunk len for ch={ch}");
                assert!(
                    part.iter().all(|v| v.is_finite()),
                    "{mode:?} chunk ch={ch} produced non-finite output from poisoned scratch"
                );
                streamed.extend_from_slice(&part);
                off += ch;
            }
            assert_eq!(streamed.len(), expected_samples, "{mode:?} streamed len");
            assert!(streamed.iter().all(|v| v.is_finite()));
            for (idx, (&a, &b)) in streamed.iter().zip(full.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "{mode:?} varying-chunk sample {idx} diverged: {a} vs {b}"
                );
            }

            // Confirm each fallback path actually populated its dedicated scratch buffer.
            match mode {
                ScratchPathMode::PretransposedF16 => {
                    pretransposed_ref = Some(full.clone());
                }
                ScratchPathMode::Int8Smmla => {
                    assert!(state.a_q8_buf.len() >= 5 * out_dim);
                    assert!(state.a_sc_buf.len() >= 5);
                }
                ScratchPathMode::RawF16TapFallback => {
                    assert!(state.w_f16_buf.len() >= out_dim * hid_dim);
                    let f16_ref = pretransposed_ref.as_ref().expect("pretransposed ref");
                    for (idx, (&a, &b)) in streamed.iter().zip(f16_ref.iter()).enumerate() {
                        assert!(
                            (a - b).abs() < 1e-5,
                            "RawF16TapFallback sample {idx} diverged from PretransposedF16: {a} vs {b}"
                        );
                    }
                }
                ScratchPathMode::Bf16Fallback => {
                    assert!(state.w_f32_buf.len() >= out_dim * hid_dim);
                }
            }

            // Reset retains scratch capacity; re-poison all grown scratch buffers and verify
            // fresh utterance reproduces finite, exact decode_full output.
            let cap_x = state.buf_x.capacity();
            let cap_tmp1 = state.buf_tmp1.capacity();
            state.reset();
            assert!(state.buf_x.capacity() >= cap_x);
            assert!(state.buf_tmp1.capacity() >= cap_tmp1);
            poison_scratch(&mut state);

            let mut after_reset = Vec::with_capacity(expected_samples);
            let mut off2 = 0usize;
            for &ch in &[2usize, 5, 1, 3] {
                let slice = &latents[off2 * latent_dim..(off2 + ch) * latent_dim];
                let part = decoder
                    .decode_chunk_stateful(&pool, &mut state, slice, ch, &cancel)
                    .expect("chunk after reset ok");
                assert_eq!(part.len(), ch * stride, "{mode:?} post-reset chunk len");
                assert!(
                    part.iter().all(|v| v.is_finite()),
                    "{mode:?} post-reset chunk ch={ch} produced non-finite output from poisoned scratch"
                );
                after_reset.extend_from_slice(&part);
                off2 += ch;
            }
            assert_eq!(
                after_reset.len(),
                expected_samples,
                "{mode:?} post-reset len"
            );
            assert!(after_reset.iter().all(|v| v.is_finite()));
            for (idx, (&a, &b)) in after_reset.iter().zip(full.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "{mode:?} post-reset sample {idx} diverged: {a} vs {b}"
                );
            }
        }
    }
}

