//! Halo-tiled V79 NPU FP16 vocoder (`dec_pre` -> `dec_front` -> `dec_tail`) with continuous
//! streaming 48 kHz stereo iSTFT. Zero GPU / Vulkan dependencies.

use voice_contract::{CancelToken, TtsError};
use crate::{
    audio::{StreamingStereoIstft, ACE_CHANNELS},
    config::{NpuDecoderMeta, LATENT_DIM},
    invalid, Flash,
};

/// Minimal subgraph execution interface implemented by [`Flash`] and synthetic unit-test mocks.
pub(crate) trait NpuVocoderRunner {
    fn run_multi(
        &self,
        id: &str,
        inputs: &[(&str, &[f32])],
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError>;
}

impl NpuVocoderRunner for Flash {
    fn run_multi(
        &self,
        id: &str,
        inputs: &[(&str, &[f32])],
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        Flash::run_multi(self, id, inputs, cancel)
    }
}

/// Time-major `[T, C, W]` sliding ring buffer holding contiguous unconsumed frames starting at
/// global frame index `base_t`.
struct RingTCW {
    channels: usize,
    width: usize,
    base_t: usize,
    len_t: usize,
    data: Vec<f32>,
}

impl RingTCW {
    fn new(channels: usize, width: usize) -> Self {
        Self {
            channels,
            width,
            base_t: 0,
            len_t: 0,
            data: Vec::new(),
        }
    }

    #[inline]
    fn frame_stride(&self) -> usize {
        self.channels * self.width
    }

    /// Append `[local_lo .. local_hi)` time frames extracted from an NCHW `[C, total_t, W]` tensor.
    fn append_from_nchw(&mut self, src: &[f32], total_t: usize, local_lo: usize, local_hi: usize) {
        if local_hi <= local_lo {
            return;
        }
        let add_t = local_hi - local_lo;
        let stride = self.frame_stride();
        let old_len = self.data.len();
        self.data.resize(old_len + add_t * stride, 0.0);
        let c_dim = self.channels;
        let w = self.width;
        for dt in 0..add_t {
            let src_t = local_lo + dt;
            let dst_frame = &mut self.data[old_len + dt * stride..old_len + (dt + 1) * stride];
            for c in 0..c_dim {
                let src_off = (c * total_t + src_t) * w;
                let dst_off = c * w;
                dst_frame[dst_off..dst_off + w].copy_from_slice(&src[src_off..src_off + w]);
            }
        }
        self.len_t += add_t;
    }

    /// Extract `[start_t .. start_t + tile_t)` into NCHW `[1, C, tile_t, W]`, zero-padding on right.
    fn slice_to_nchw(&self, start_t: usize, tile_t: usize, dst: &mut [f32]) -> Result<(), TtsError> {
        let end_avail = self.base_t + self.len_t;
        if start_t < self.base_t || start_t > end_avail {
            return Err(invalid(format!(
                "RingTCW slice start {start_t} out of bounds [{}..={end_avail}]",
                self.base_t
            )));
        }
        dst.fill(0.0);
        let valid_t = (end_avail - start_t).min(tile_t);
        let c_dim = self.channels;
        let w = self.width;
        let stride = self.frame_stride();
        let local_base = start_t - self.base_t;
        for dt in 0..valid_t {
            let src_frame = &self.data[(local_base + dt) * stride..(local_base + dt + 1) * stride];
            for c in 0..c_dim {
                let dst_off = (c * tile_t + dt) * w;
                let src_off = c * w;
                dst[dst_off..dst_off + w].copy_from_slice(&src_frame[src_off..src_off + w]);
            }
        }
        Ok(())
    }

    /// Extract one frequency strip `[b4_lo .. b4_hi)` over `[start_t .. start_t + tile_t)` into
    /// NCHW `[1, C, tile_t, b4_hi - b4_lo]`, zero-padding on right.
    fn slice_strip_to_nchw(
        &self,
        start_t: usize,
        tile_t: usize,
        b4_lo: usize,
        b4_hi: usize,
        dst: &mut [f32],
    ) -> Result<(), TtsError> {
        let end_avail = self.base_t + self.len_t;
        if start_t < self.base_t || start_t > end_avail {
            return Err(invalid(format!(
                "RingTCW strip slice start {start_t} out of bounds [{}..={end_avail}]",
                self.base_t
            )));
        }
        dst.fill(0.0);
        let valid_t = (end_avail - start_t).min(tile_t);
        let strip_w = b4_hi - b4_lo;
        let c_dim = self.channels;
        let w = self.width;
        let stride = self.frame_stride();
        let local_base = start_t - self.base_t;
        for dt in 0..valid_t {
            let src_frame = &self.data[(local_base + dt) * stride..(local_base + dt + 1) * stride];
            for c in 0..c_dim {
                let dst_off = (c * tile_t + dt) * strip_w;
                let src_off = c * w + b4_lo;
                dst[dst_off..dst_off + strip_w].copy_from_slice(&src_frame[src_off..src_off + strip_w]);
            }
        }
        Ok(())
    }

    /// Drop frames strictly before `keep_from_t`.
    fn trim_before(&mut self, keep_from_t: usize) {
        if keep_from_t <= self.base_t {
            return;
        }
        let drop_t = (keep_from_t - self.base_t).min(self.len_t);
        if drop_t == 0 {
            return;
        }
        let drop_elems = drop_t * self.frame_stride();
        self.data.drain(0..drop_elems);
        self.base_t += drop_t;
        self.len_t -= drop_t;
    }

    fn clear(&mut self) {
        self.data.clear();
        self.len_t = 0;
    }
}

/// Streaming, zero-seam halo-tiled V79 NPU FP16 vocoder (`dec_pre` -> `dec_front` -> `dec_tail`)
/// coupled directly to [`StreamingStereoIstft`].
///
/// Advances each stage strictly once per global tile position (zero duplicate NPU calls across
/// DiT windows) while keeping all inter-stage halo buffers tightly bounded and streaming out
/// 48 kHz interleaved stereo PCM as soon as each `dec_tail` tile completes.
pub(crate) struct NpuAceDecoder {
    meta: NpuDecoderMeta,
    istft: StreamingStereoIstft,
    pre_in: Vec<f32>,
    front_in: Vec<f32>,
    strip_bufs: Vec<Vec<f32>>,
    pre_ring: [RingTCW; ACE_CHANNELS],
    b4_ring: [RingTCW; ACE_CHANNELS],
    last_seen_frames: usize,
    pre_next_start: usize,
    pre_valid_end: usize,
    pre_done: bool,
    front_next_start: usize,
    front_valid_end: usize,
    front_done: bool,
    tail_next_start: usize,
    tail_done: bool,
    remaining_skip_samples: usize,
    emitted_samples: usize,
    finished: bool,
}

/// Hard aggregate scratch-buffer byte budget for [`NpuAceDecoder`] (~29.3 MiB on ace-v5).
pub(crate) const MAX_NPU_DECODER_SCRATCH_BYTES: usize = 64 * 1024 * 1024;

impl NpuAceDecoder {
    pub(crate) fn new(meta: NpuDecoderMeta, initial_skip_samples: usize) -> Result<Self, TtsError> {
        meta.validate()?;
        Self::new_inner(meta, initial_skip_samples)
    }

    #[cfg(test)]
    pub(crate) fn new_with_structural_validation(
        meta: NpuDecoderMeta,
        initial_skip_samples: usize,
    ) -> Result<Self, TtsError> {
        meta.validate_structural()?;
        Self::new_inner(meta, initial_skip_samples)
    }

    fn checked_scratch_elems(dims: &[usize], label: &str) -> Result<usize, TtsError> {
        dims.iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| invalid(format!("NPU vocoder {label} buffer element count overflow")))
    }

    fn new_inner(meta: NpuDecoderMeta, initial_skip_samples: usize) -> Result<Self, TtsError> {
        let pre_c = meta.pre.output_shape[1];
        let pre_w = meta.pre.output_shape[3];
        let b4_c = meta.front.output_shape[1];
        let b4_w = meta.front.output_shape[3];

        let pre_elems = Self::checked_scratch_elems(&[meta.pre.frames, LATENT_DIM], "pre_in")?;
        let front_elems = Self::checked_scratch_elems(&[pre_c, meta.front.frames, pre_w], "front_in")?;
        let mut strip_elems_list = Vec::with_capacity(meta.tail.strips.len());
        let mut total_elems = pre_elems
            .checked_add(front_elems)
            .ok_or_else(|| invalid("NPU vocoder scratch buffer element count overflow"))?;
        for (idx, s) in meta.tail.strips.iter().enumerate() {
            let strip_w = s
                .b4_hi
                .checked_sub(s.b4_lo)
                .ok_or_else(|| invalid(format!("NPU vocoder strip[{idx}] width underflow")))?;
            let se = Self::checked_scratch_elems(
                &[b4_c, meta.tail.stft_frames, strip_w],
                "tail_strip",
            )?;
            total_elems = total_elems
                .checked_add(se)
                .ok_or_else(|| invalid("NPU vocoder scratch buffer element count overflow"))?;
            strip_elems_list.push(se);
        }
        let total_bytes = total_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| invalid("NPU vocoder scratch buffer byte size overflow"))?;
        if total_bytes > MAX_NPU_DECODER_SCRATCH_BYTES {
            return Err(invalid(format!(
                "NPU vocoder scratch buffers ({total_bytes} bytes) exceed cap ({MAX_NPU_DECODER_SCRATCH_BYTES} bytes)"
            )));
        }

        let pre_in = vec![0.0f32; pre_elems];
        let front_in = vec![0.0f32; front_elems];
        let strip_bufs = strip_elems_list
            .into_iter()
            .map(|n| vec![0.0f32; n])
            .collect();
        Ok(Self {
            meta,
            istft: StreamingStereoIstft::new(),
            pre_in,
            front_in,
            strip_bufs,
            pre_ring: [RingTCW::new(pre_c, pre_w), RingTCW::new(pre_c, pre_w)],
            b4_ring: [RingTCW::new(b4_c, b4_w), RingTCW::new(b4_c, b4_w)],
            last_seen_frames: 0,
            pre_next_start: 0,
            pre_valid_end: 0,
            pre_done: false,
            front_next_start: 0,
            front_valid_end: 0,
            front_done: false,
            tail_next_start: 0,
            tail_done: false,
            remaining_skip_samples: initial_skip_samples,
            emitted_samples: 0,
            finished: false,
        })
    }

    pub(crate) fn set_initial_skip_samples(&mut self, skip_samples: usize) {
        self.remaining_skip_samples = skip_samples;
    }

    #[cfg(test)]
    pub(crate) fn emitted_samples(&self) -> usize {
        self.emitted_samples
    }

    fn verify_output(name: &str, out: &[f32], expected_len: usize) -> Result<(), TtsError> {
        if out.len() != expected_len {
            return Err(invalid(format!(
                "NPU vocoder {name} output len {} != expected {expected_len}",
                out.len()
            )));
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(invalid(format!("NPU vocoder {name} produced non-finite output")));
        }
        Ok(())
    }

    fn drain_tail(
        &mut self,
        runner: &dyn NpuVocoderRunner,
        cancel: &CancelToken,
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        let tail_t = self.meta.tail.stft_frames;
        let tail_halo = self.meta.tail.halo_stft;
        let tail_stride = self.meta.tail.stride_stft;
        let freq_bins = self.meta.freq_bins;
        let expected_tail_out = ACE_CHANNELS * tail_t * freq_bins;

        while !self.tail_done && self.tail_next_start < self.front_valid_end {
            if !self.front_done && self.tail_next_start + tail_t > self.front_valid_end {
                break;
            }
            let is_tail_last = self.front_done && self.tail_next_start + tail_t >= self.front_valid_end;
            let local_t_lo = if self.tail_next_start == 0 { 0 } else { tail_halo };
            let local_t_hi = if is_tail_last {
                self.front_valid_end - self.tail_next_start
            } else {
                tail_t - tail_halo
            };
            if local_t_hi <= local_t_lo {
                return Err(invalid("NPU vocoder dec_tail produced empty valid span"));
            }
            let valid_t = local_t_hi - local_t_lo;
            let chunk_plane = valid_t * freq_bins;
            let mut spec_chunk = vec![0.0f32; ACE_CHANNELS * 2 * chunk_plane];
            let src_plane = tail_t * freq_bins;

            for side in 0..ACE_CHANNELS {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                for (k, strip) in self.meta.tail.strips.iter().enumerate() {
                    self.b4_ring[side].slice_strip_to_nchw(
                        self.tail_next_start,
                        tail_t,
                        strip.b4_lo,
                        strip.b4_hi,
                        &mut self.strip_bufs[k],
                    )?;
                }
                let inputs: Vec<(&str, &[f32])> = self
                    .meta
                    .tail
                    .strips
                    .iter()
                    .zip(&self.strip_bufs)
                    .map(|(s, buf)| (s.input.as_str(), buf.as_slice()))
                    .collect();
                let side_spec = runner.run_multi(&self.meta.tail.subgraph, &inputs, cancel)?;
                Self::verify_output(&self.meta.tail.subgraph, &side_spec, expected_tail_out)?;

                for part in 0..2 {
                    let src_off = part * src_plane + local_t_lo * freq_bins;
                    let dst_off = (side * 2 + part) * chunk_plane;
                    spec_chunk[dst_off..dst_off + chunk_plane]
                        .copy_from_slice(&side_spec[src_off..src_off + chunk_plane]);
                }
            }

            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let skip_ref = &mut self.remaining_skip_samples;
            let emitted_ref = &mut self.emitted_samples;
            self.istft.push_stft_frames(&spec_chunk, valid_t, is_tail_last, &mut |pcm| {
                let slice = if *skip_ref >= pcm.len() {
                    *skip_ref -= pcm.len();
                    return;
                } else if *skip_ref > 0 {
                    let s = &pcm[*skip_ref..];
                    *skip_ref = 0;
                    s
                } else {
                    pcm
                };
                if !slice.is_empty() {
                    *emitted_ref += slice.len();
                    on_pcm_chunk(slice);
                }
            })?;
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }

            if is_tail_last {
                self.tail_done = true;
                for ring in &mut self.b4_ring {
                    ring.clear();
                }
            } else {
                self.tail_next_start += tail_stride;
                for ring in &mut self.b4_ring {
                    ring.trim_before(self.tail_next_start);
                }
            }
        }
        Ok(())
    }

    fn drain_front(
        &mut self,
        runner: &dyn NpuVocoderRunner,
        cancel: &CancelToken,
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        let front_f = self.meta.front.frames;
        let front_halo = self.meta.front.halo_frames;
        let front_stride = self.meta.front.stride_frames;
        let scale = self.meta.stft_scale;
        let b4_c = self.meta.front.output_shape[1];
        let b4_t = self.meta.front.output_shape[2];
        let b4_w = self.meta.front.output_shape[3];
        let expected_front_out = b4_c * b4_t * b4_w;

        while !self.front_done && self.front_next_start < self.pre_valid_end {
            if !self.pre_done && self.front_next_start + front_f > self.pre_valid_end {
                break;
            }
            let is_front_last = self.pre_done && self.front_next_start + front_f >= self.pre_valid_end;
            let local_lat_lo = if self.front_next_start == 0 { 0 } else { front_halo };
            let local_lat_hi = if is_front_last {
                self.pre_valid_end - self.front_next_start
            } else {
                front_f - front_halo
            };
            if local_lat_hi <= local_lat_lo {
                return Err(invalid("NPU vocoder dec_front produced empty valid span"));
            }

            for side in 0..ACE_CHANNELS {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                self.pre_ring[side].slice_to_nchw(
                    self.front_next_start,
                    front_f,
                    &mut self.front_in,
                )?;
                let b4_out = runner.run_multi(
                    &self.meta.front.subgraph,
                    &[(self.meta.front.input.as_str(), &self.front_in)],
                    cancel,
                )?;
                Self::verify_output(&self.meta.front.subgraph, &b4_out, expected_front_out)?;
                self.b4_ring[side].append_from_nchw(
                    &b4_out,
                    b4_t,
                    local_lat_lo * scale,
                    local_lat_hi * scale,
                );
            }
            self.front_valid_end = (self.front_next_start + local_lat_hi) * scale;
            if is_front_last {
                self.front_done = true;
                for ring in &mut self.pre_ring {
                    ring.clear();
                }
            } else {
                self.front_next_start += front_stride;
                for ring in &mut self.pre_ring {
                    ring.trim_before(self.front_next_start);
                }
            }
            self.drain_tail(runner, cancel, on_pcm_chunk)?;
        }
        Ok(())
    }

    /// Push the monotonically growing finalized latent prefix `[0 .. avail)` and decode every
    /// newly ready tile across `dec_pre` -> `dec_front` -> `dec_tail` -> `StreamingStereoIstft`.
    pub(crate) fn push_finalized_latents(
        &mut self,
        runner: &dyn NpuVocoderRunner,
        all_finalized_latents: &[f32],
        is_final: bool,
        cancel: &CancelToken,
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        if self.finished {
            return Ok(());
        }
        if !all_finalized_latents.len().is_multiple_of(LATENT_DIM)
            || all_finalized_latents.iter().any(|v| !v.is_finite())
        {
            return Err(invalid("finalized latents must be finite and aligned to LATENT_DIM"));
        }
        let avail = all_finalized_latents.len() / LATENT_DIM;
        if avail < self.last_seen_frames {
            return Err(invalid(format!(
                "non-monotonic finalized latents: {avail} < seen {}",
                self.last_seen_frames
            )));
        }
        if is_final && avail == 0 {
            return Err(invalid("cannot finalize NPU audio decode with 0 latent frames"));
        }
        self.last_seen_frames = avail;

        let pre_f = self.meta.pre.frames;
        let pre_halo = self.meta.pre.halo_frames;
        let pre_stride = self.meta.pre.stride_frames;
        let pre_c = self.meta.pre.output_shape[1];
        let pre_w = self.meta.pre.output_shape[3];
        let side_elems = pre_c * pre_f * pre_w;
        let expected_pre_out = ACE_CHANNELS * side_elems;

        while !self.pre_done && self.pre_next_start < avail {
            if !is_final && self.pre_next_start + pre_f > avail {
                break;
            }
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let valid_in = (avail - self.pre_next_start).min(pre_f);
            self.pre_in.fill(0.0);
            let src_off = self.pre_next_start * LATENT_DIM;
            self.pre_in[..valid_in * LATENT_DIM]
                .copy_from_slice(&all_finalized_latents[src_off..src_off + valid_in * LATENT_DIM]);
            let pre_out = runner.run_multi(
                &self.meta.pre.subgraph,
                &[(self.meta.pre.input.as_str(), &self.pre_in)],
                cancel,
            )?;
            Self::verify_output(&self.meta.pre.subgraph, &pre_out, expected_pre_out)?;

            let is_pre_last = is_final && self.pre_next_start + pre_f >= avail;
            let local_lo = if self.pre_next_start == 0 { 0 } else { pre_halo };
            let local_hi = if is_pre_last {
                avail - self.pre_next_start
            } else {
                pre_f - pre_halo
            };
            if local_hi <= local_lo {
                return Err(invalid("NPU vocoder dec_pre produced empty valid span"));
            }
            for (side, ring) in self.pre_ring.iter_mut().enumerate().take(ACE_CHANNELS) {
                let s_off = side * side_elems;
                ring.append_from_nchw(
                    &pre_out[s_off..s_off + side_elems],
                    pre_f,
                    local_lo,
                    local_hi,
                );
            }
            self.pre_valid_end = self.pre_next_start + local_hi;
            if is_pre_last {
                self.pre_done = true;
            } else {
                self.pre_next_start += pre_stride;
            }
            self.drain_front(runner, cancel, on_pcm_chunk)?;
        }

        // Flush any remaining front/tail stages if pre completed without entering the loop.
        if !self.front_done {
            self.drain_front(runner, cancel, on_pcm_chunk)?;
        }
        if !self.tail_done {
            self.drain_tail(runner, cancel, on_pcm_chunk)?;
        }
        if is_final {
            if !self.pre_done || !self.front_done || !self.tail_done {
                return Err(invalid("NPU vocoder failed to complete all tiled stages on final push"));
            }
            self.finished = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{ACE_SAMPLES_PER_LATENT, StereoIstft};
    use crate::config::{NpuDecoderFrontMeta, NpuDecoderPreMeta, NpuDecoderStripMeta, NpuDecoderTailMeta};

    /// Compact synthetic metadata exercising exact halo tiling, strip slicing, and stft_scale=4
    /// with fast unit-test tensors:
    ///   pre:   frames=16, halo=2, stride=12, C=2, W=4
    ///   front: frames=8,  halo=1, stride=6,  C_b4=2, b4_W=8, stft_scale=4 -> b4_t=32
    ///   tail:  stft=16,   halo=2, stride=12, 2 strips covering freq_bins=2048
    fn synth_meta() -> NpuDecoderMeta {
        NpuDecoderMeta {
            schema_version: 1,
            sample_rate: 48_000,
            stft_scale: 4,
            freq_bins: 2048,
            pre: NpuDecoderPreMeta {
                subgraph: "dec_pre".into(),
                input: "latent".into(),
                output: "pre_out".into(),
                input_shape: [16, LATENT_DIM],
                output_shape: [2, 2, 16, 4],
                frames: 16,
                halo_frames: 2,
                stride_frames: 12,
            },
            front: NpuDecoderFrontMeta {
                subgraph: "dec_front".into(),
                input: "side_in".into(),
                output: "b4_out".into(),
                input_shape: [1, 2, 8, 4],
                output_shape: [1, 2, 32, 8],
                frames: 8,
                halo_frames: 1,
                stride_frames: 6,
            },
            tail: NpuDecoderTailMeta {
                subgraph: "dec_tail".into(),
                output: "spectrum".into(),
                output_shape: [1, 2, 16, 2048],
                stft_frames: 16,
                halo_stft: 2,
                stride_stft: 12,
                num_strips: 2,
                b4_freq_bins: 8,
                strips: vec![
                    NpuDecoderStripMeta { input: "x_0".into(), b4_lo: 0, b4_hi: 5, out_lo: 0, out_hi: 1024 },
                    NpuDecoderStripMeta { input: "x_1".into(), b4_lo: 3, b4_hi: 8, out_lo: 1024, out_hi: 2048 },
                ],
            },
        }
    }

    /// Synthetic 3-stage convolutional runner whose exact impulse response fits inside the
    /// declared halos:
    /// - `dec_pre`:   depthwise 3-tap time conv (radius 1 <= halo 2) -> stereo side features
    /// - `dec_front`: 4x nearest upsample + 3-tap time conv (radius 1 <= halo 1) -> `b4`
    /// - `dec_tail`:  3-tap time conv (radius 1 <= halo 2) + freq strip projection -> complex STFT
    struct SynthConvRunner {
        meta: NpuDecoderMeta,
        pre_calls: std::sync::atomic::AtomicUsize,
        front_calls: std::sync::atomic::AtomicUsize,
        tail_calls: std::sync::atomic::AtomicUsize,
        nan_on_tail: bool,
        cancel_after_pre: Option<CancelToken>,
    }

    impl SynthConvRunner {
        fn new(meta: NpuDecoderMeta) -> Self {
            Self {
                meta,
                pre_calls: 0.into(),
                front_calls: 0.into(),
                tail_calls: 0.into(),
                nan_on_tail: false,
                cancel_after_pre: None,
            }
        }

        fn monolithic_spectrum(&self, latents: &[f32]) -> Vec<f32> {
            let n_lat = latents.len() / LATENT_DIM;
            let pre_c = self.meta.pre.output_shape[1];
            let pre_w = self.meta.pre.output_shape[3];
            let b4_c = self.meta.front.output_shape[1];
            let b4_w = self.meta.front.output_shape[3];
            let scale = self.meta.stft_scale;
            let total_stft = n_lat * scale;
            let freq = self.meta.freq_bins;

            // 1. Monolithic pre.
            let mut pre = vec![0.0f32; 2 * pre_c * n_lat * pre_w];
            for side in 0..2 {
                let s_sign = if side == 0 { 1.0f32 } else { -0.7f32 };
                for c in 0..pre_c {
                    for t in 0..n_lat {
                        for w in 0..pre_w {
                            let mut acc = 0.0f32;
                            for (dt, wt) in [(-1isize, 0.25f32), (0, 0.5), (1, 0.25)] {
                                let tt = t as isize + dt;
                                if tt >= 0 && (tt as usize) < n_lat {
                                    let col = (c * pre_w + w) % LATENT_DIM;
                                    acc += wt * latents[tt as usize * LATENT_DIM + col];
                                }
                            }
                            pre[((side * pre_c + c) * n_lat + t) * pre_w + w] = acc * s_sign;
                        }
                    }
                }
            }
            // 2. Monolithic front (per side).
            let mut spec = vec![0.0f32; 2 * 2 * total_stft * freq];
            for side in 0..2 {
                let mut b4 = vec![0.0f32; b4_c * total_stft * b4_w];
                for c in 0..b4_c {
                    for t in 0..n_lat {
                        for w in 0..b4_w {
                            let mut acc = 0.0f32;
                            for (dt, wt) in [(-1isize, 0.2f32), (0, 0.6), (1, 0.2)] {
                                let tt = t as isize + dt;
                                if tt >= 0 && (tt as usize) < n_lat {
                                    acc += wt * pre[((side * pre_c + c % pre_c) * n_lat + tt as usize) * pre_w + (w % pre_w)];
                                }
                            }
                            for s in 0..scale {
                                b4[(c * total_stft + t * scale + s) * b4_w + w] = acc * (1.0 + 0.05 * s as f32);
                            }
                        }
                    }
                }
                // 3. Monolithic tail.
                for part in 0..2 {
                    for ts in 0..total_stft {
                        for f in 0..16 {
                            let b4_bin = f % b4_w;
                            let mut acc = 0.0f32;
                            for (dt, wt) in [(-1isize, 0.15f32), (0, 0.7), (1, 0.15)] {
                                let tt = ts as isize + dt;
                                if tt >= 0 && (tt as usize) < total_stft {
                                    let c = (part + f) % b4_c;
                                    acc += wt * b4[(c * total_stft + tt as usize) * b4_w + b4_bin];
                                }
                            }
                            spec[((side * 2 + part) * total_stft + ts) * freq + f] = acc;
                            spec[((side * 2 + part) * total_stft + ts) * freq + (1024 + f)] = acc * 0.5;
                        }
                    }
                }
            }
            spec
        }
    }

    impl NpuVocoderRunner for SynthConvRunner {
        fn run_multi(&self, id: &str, inputs: &[(&str, &[f32])], _cancel: &CancelToken) -> Result<Vec<f32>, TtsError> {
            use std::sync::atomic::Ordering;
            if id == "dec_pre" {
                self.pre_calls.fetch_add(1, Ordering::Relaxed);
                if let Some(tok) = &self.cancel_after_pre {
                    tok.cancel();
                }
                let lat = inputs[0].1;
                let n = self.meta.pre.frames;
                let pre_c = self.meta.pre.output_shape[1];
                let pre_w = self.meta.pre.output_shape[3];
                let mut out = vec![0.0f32; 2 * pre_c * n * pre_w];
                for side in 0..2 {
                    let s_sign = if side == 0 { 1.0f32 } else { -0.7f32 };
                    for c in 0..pre_c {
                        for t in 0..n {
                            for w in 0..pre_w {
                                let mut acc = 0.0f32;
                                for (dt, wt) in [(-1isize, 0.25f32), (0, 0.5), (1, 0.25)] {
                                    let tt = t as isize + dt;
                                    if tt >= 0 && (tt as usize) < n {
                                        let col = (c * pre_w + w) % LATENT_DIM;
                                        acc += wt * lat[tt as usize * LATENT_DIM + col];
                                    }
                                }
                                out[((side * pre_c + c) * n + t) * pre_w + w] = acc * s_sign;
                            }
                        }
                    }
                }
                Ok(out)
            } else if id == "dec_front" {
                self.front_calls.fetch_add(1, Ordering::Relaxed);
                let side_in = inputs[0].1;
                let n = self.meta.front.frames;
                let pre_c = self.meta.pre.output_shape[1];
                let pre_w = self.meta.pre.output_shape[3];
                let b4_c = self.meta.front.output_shape[1];
                let b4_w = self.meta.front.output_shape[3];
                let scale = self.meta.stft_scale;
                let b4_t = n * scale;
                let mut out = vec![0.0f32; b4_c * b4_t * b4_w];
                for c in 0..b4_c {
                    for t in 0..n {
                        for w in 0..b4_w {
                            let mut acc = 0.0f32;
                            for (dt, wt) in [(-1isize, 0.2f32), (0, 0.6), (1, 0.2)] {
                                let tt = t as isize + dt;
                                if tt >= 0 && (tt as usize) < n {
                                    acc += wt * side_in[((c % pre_c) * n + tt as usize) * pre_w + (w % pre_w)];
                                }
                            }
                            for s in 0..scale {
                                out[(c * b4_t + t * scale + s) * b4_w + w] = acc * (1.0 + 0.05 * s as f32);
                            }
                        }
                    }
                }
                Ok(out)
            } else if id == "dec_tail" {
                self.tail_calls.fetch_add(1, Ordering::Relaxed);
                if self.nan_on_tail {
                    return Ok(vec![f32::NAN; 2 * self.meta.tail.stft_frames * self.meta.freq_bins]);
                }
                assert_eq!(inputs.len(), self.meta.tail.strips.len());
                let x0 = inputs.iter().find(|(n, _)| *n == "x_0").unwrap().1;
                let x1 = inputs.iter().find(|(n, _)| *n == "x_1").unwrap().1;
                let ts_len = self.meta.tail.stft_frames;
                let b4_c = self.meta.front.output_shape[1];
                let freq = self.meta.freq_bins;
                let mut out = vec![0.0f32; 2 * ts_len * freq];
                for part in 0..2 {
                    for ts in 0..ts_len {
                        for f in 0..16 {
                            let b4_bin = f % 8;
                            let mut acc = 0.0f32;
                            for (dt, wt) in [(-1isize, 0.15f32), (0, 0.7), (1, 0.15)] {
                                let tt = ts as isize + dt;
                                if tt >= 0 && (tt as usize) < ts_len {
                                    let c = (part + f) % b4_c;
                                    // Strip 0 covers b4 [0..5), strip 1 covers b4 [3..8).
                                    let v = if b4_bin < 5 {
                                        x0[(c * ts_len + tt as usize) * 5 + b4_bin]
                                    } else {
                                        x1[(c * ts_len + tt as usize) * 5 + (b4_bin - 3)]
                                    };
                                    acc += wt * v;
                                }
                            }
                            out[(part * ts_len + ts) * freq + f] = acc;
                            out[(part * ts_len + ts) * freq + (1024 + f)] = acc * 0.5;
                        }
                    }
                }
                Ok(out)
            } else {
                Err(invalid(format!("unexpected subgraph {id}")))
            }
        }
    }

    #[test]
    fn tiled_npu_vocoder_matches_monolithic_conv_and_batch_istft_across_lengths_and_streaming() {
        let meta = synth_meta();
        let runner = SynthConvRunner::new(meta.clone());
        let istft = StereoIstft::new();

        for total_lat in [1usize, 7, 8, 9, 15, 16, 17, 31, 45, 128] {
            let latents: Vec<f32> = (0..total_lat * LATENT_DIM)
                .map(|i| ((i as f32 * 0.13).sin()) * 0.5)
                .collect();
            let mono_spec = runner.monolithic_spectrum(&latents);
            let mut mono_istft = StreamingStereoIstft::new();
            let mut mono_pcm = Vec::new();
            mono_istft
                .push_stft_frames(&mono_spec, total_lat * 4, true, &mut |c| mono_pcm.extend_from_slice(c))
                .unwrap();

            // Feed incrementally in small windows to verify exact streaming continuity.
            let mut dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
            let mut tiled_pcm = Vec::new();
            let cancel = CancelToken::new();
            let step = (total_lat / 3).max(5);
            let mut end = step.min(total_lat);
            while end <= total_lat {
                let is_final = end == total_lat;
                dec.push_finalized_latents(
                    &runner,
                    &latents[..end * LATENT_DIM],
                    is_final,
                    &cancel,
                    &mut |c| tiled_pcm.extend_from_slice(c),
                )
                .unwrap();
                if is_final {
                    break;
                }
                end = (end + step).min(total_lat);
            }
            let expected_samples = total_lat * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS;
            assert_eq!(tiled_pcm.len(), expected_samples, "total_lat={total_lat}");
            assert_eq!(dec.emitted_samples(), expected_samples, "total_lat={total_lat}");
            let max_err = tiled_pcm
                .iter()
                .zip(&mono_pcm)
                .map(|(a, b)| (*a - *b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "total_lat={total_lat} max_err={max_err}");

            if total_lat == 128 {
                let batch_pcm = istft.decode(&mono_spec).unwrap();
                let b_err = tiled_pcm
                    .iter()
                    .zip(&batch_pcm)
                    .map(|(a, b)| (*a - *b).abs())
                    .fold(0.0f32, f32::max);
                assert!(b_err < 1e-5, "vs batch StereoIstft max_err={b_err}");
            }
        }
    }

    #[test]
    fn real_ace_v5_geometry_exact_tile_counts_and_rolling_trim() {
        // Real ace-v5 geometry (704f = 28.16 s): pre=6, front=26 (13x2), tail=122 (61x2).
        let json = r#"{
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
        let meta: NpuDecoderMeta = serde_json::from_str(json).unwrap();
        meta.validate().unwrap();

        // Check tile counts purely from boundary math for 704f and 736f.
        let count_tiles = |total: usize, tile: usize, stride: usize| -> usize {
            let mut pos = 0usize;
            let mut c = 0usize;
            while pos < total {
                c += 1;
                if pos + tile >= total {
                    break;
                }
                pos += stride;
            }
            c
        };
        assert_eq!(count_tiles(704, meta.pre.frames, meta.pre.stride_frames), 6);
        assert_eq!(count_tiles(704, meta.front.frames, meta.front.stride_frames) * 2, 26);
        assert_eq!(count_tiles(704 * 4, meta.tail.stft_frames, meta.tail.stride_stft) * 2, 122);
        assert_eq!(count_tiles(736, meta.pre.frames, meta.pre.stride_frames), 6);

        // Rolling prefix trim keeps full acoustic context while emitting exact suffix samples.
        let sm = synth_meta();
        let runner = SynthConvRunner::new(sm.clone());
        let latents: Vec<f32> = (0..40 * LATENT_DIM).map(|i| (i as f32 * 0.09).cos() * 0.4).collect();
        let mut full_dec = NpuAceDecoder::new_with_structural_validation(sm.clone(), 0).unwrap();
        let mut full_pcm = Vec::new();
        full_dec
            .push_finalized_latents(&runner, &latents, true, &CancelToken::new(), &mut |c| full_pcm.extend_from_slice(c))
            .unwrap();
        let skip_frames = 11usize;
        let skip_samples = skip_frames * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS;
        let mut trim_dec = NpuAceDecoder::new_with_structural_validation(sm, skip_samples).unwrap();
        let mut trim_pcm = Vec::new();
        trim_dec
            .push_finalized_latents(&runner, &latents, true, &CancelToken::new(), &mut |c| trim_pcm.extend_from_slice(c))
            .unwrap();
        assert_eq!(trim_pcm.len(), full_pcm.len() - skip_samples);
        assert_eq!(trim_dec.emitted_samples(), full_pcm.len() - skip_samples);
        assert_eq!(trim_pcm, full_pcm[skip_samples..]);
    }

    #[test]
    fn npu_vocoder_handles_cancel_nonfinite_and_empty_finalization() {
        let meta = synth_meta();
        let latents = vec![0.1f32; 20 * LATENT_DIM];

        // Non-finite tail output rejected.
        let mut nan_runner = SynthConvRunner::new(meta.clone());
        nan_runner.nan_on_tail = true;
        let mut dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
        assert!(dec
            .push_finalized_latents(&nan_runner, &latents, true, &CancelToken::new(), &mut |_| {})
            .is_err());

        // Mid-flight cancel after dec_pre stops cleanly with zero PCM.
        let tok = CancelToken::new();
        let mut c_runner = SynthConvRunner::new(meta.clone());
        c_runner.cancel_after_pre = Some(tok.clone());
        let mut dec_c = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
        let mut got = 0usize;
        let err = dec_c
            .push_finalized_latents(&c_runner, &latents, true, &tok, &mut |c| got += c.len())
            .unwrap_err();
        assert!(matches!(err, TtsError::Cancelled));
        assert_eq!(got, 0);

        // Empty finalization rejected.
        let runner = SynthConvRunner::new(meta.clone());
        let mut dec_e = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
        assert!(dec_e
            .push_finalized_latents(&runner, &[], true, &CancelToken::new(), &mut |_| {})
            .is_err());

        // Aggregate scratch-buffer cap fails closed before allocating.
        let mut huge = meta;
        huge.front.output_shape[1] = 2048;
        huge.tail.strips[0].b4_hi = 1024;
        huge.tail.b4_freq_bins = 1024;
        huge.tail.strips[1].b4_lo = 0;
        huge.tail.strips[1].b4_hi = 1024;
        huge.tail.stft_frames = 1024;
        let err = match NpuAceDecoder::new_with_structural_validation(huge, 0) {
            Ok(_) => panic!("expected InvalidModel for oversized scratch buffers"),
            Err(e) => e,
        };
        assert!(matches!(err, TtsError::InvalidModel(_)));
        // Exact production validation also rejects shifted strip and zero halo.
        let mut bad_v5 = synth_meta();
        bad_v5.tail.halo_stft = 0;
        bad_v5.tail.stride_stft = bad_v5.tail.stft_frames;
        assert!(matches!(NpuAceDecoder::new(bad_v5, 0), Err(TtsError::InvalidModel(_))));
    }
}
