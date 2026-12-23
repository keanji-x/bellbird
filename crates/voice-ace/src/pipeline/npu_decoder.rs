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

    /// Execute a multi-input subgraph into a caller-owned pre-sized output slice.
    /// Returns the number of floats written.
    fn run_multi_into(
        &self,
        id: &str,
        inputs: &[(&str, &[f32])],
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<usize, TtsError> {
        let produced = self.run_multi(id, inputs, cancel)?;
        if out.len() < produced.len() {
            return Err(invalid(format!(
                "NPU vocoder {id} output buffer len {} < produced {}",
                out.len(),
                produced.len()
            )));
        }
        out[..produced.len()].copy_from_slice(&produced);
        Ok(produced.len())
    }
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

    fn run_multi_into(
        &self,
        id: &str,
        inputs: &[(&str, &[f32])],
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<usize, TtsError> {
        Flash::run_multi_into(self, id, inputs, out, cancel)
    }
}

/// Circular time-major `[cap_t, C, W]` sliding ring buffer holding contiguous unconsumed frames
/// starting at global frame index `base_t` and physical slot `head_slot`.
struct RingTCW {
    channels: usize,
    width: usize,
    base_t: usize,
    head_slot: usize,
    cap_t: usize,
    len_t: usize,
    max_cap_t: Option<usize>,
    data: Vec<f32>,
}

impl RingTCW {
    #[cfg(test)]
    fn new(channels: usize, width: usize) -> Self {
        Self {
            channels,
            width,
            base_t: 0,
            head_slot: 0,
            cap_t: 0,
            len_t: 0,
            max_cap_t: None,
            data: Vec::new(),
        }
    }

    /// Construct a lazily allocated circular buffer bounded strictly to `max_cap_t` frames.
    /// Fails closed instead of doubling if a caller ever attempts to exceed `max_cap_t`.
    fn new_bounded(channels: usize, width: usize, max_cap_t: usize) -> Self {
        Self {
            channels,
            width,
            base_t: 0,
            head_slot: 0,
            cap_t: 0,
            len_t: 0,
            max_cap_t: Some(max_cap_t),
            data: Vec::new(),
        }
    }

    #[inline]
    fn frame_stride(&self) -> usize {
        self.channels * self.width
    }

    #[cfg(test)]
    fn cap_frames(&self) -> usize {
        self.cap_t
    }

    fn grow_to(&mut self, new_cap_t: usize) -> Result<(), TtsError> {
        let stride = self.frame_stride();
        if new_cap_t <= self.cap_t || stride == 0 {
            return Ok(());
        }
        let alloc_elems = new_cap_t
            .checked_mul(stride)
            .ok_or_else(|| invalid("RingTCW buffer element count overflow"))?;
        let mut next = vec![0.0f32; alloc_elems];
        if self.len_t > 0 {
            let first = self.len_t.min(self.cap_t - self.head_slot);
            next[..first * stride].copy_from_slice(
                &self.data[self.head_slot * stride..(self.head_slot + first) * stride],
            );
            let rem = self.len_t - first;
            if rem > 0 {
                next[first * stride..(first + rem) * stride]
                    .copy_from_slice(&self.data[..rem * stride]);
            }
        }
        self.data = next;
        self.head_slot = 0;
        self.cap_t = new_cap_t;
        Ok(())
    }

    /// Append `[local_lo .. local_hi)` time frames extracted from an NCHW `[C, total_t, W]` tensor.
    fn append_from_nchw(
        &mut self,
        src: &[f32],
        total_t: usize,
        local_lo: usize,
        local_hi: usize,
    ) -> Result<(), TtsError> {
        if local_hi <= local_lo {
            return Ok(());
        }
        let add_t = local_hi - local_lo;
        let need_t = self
            .len_t
            .checked_add(add_t)
            .ok_or_else(|| invalid("RingTCW frame count overflow"))?;
        if need_t > self.cap_t {
            let new_cap = if let Some(max_cap) = self.max_cap_t {
                if need_t > max_cap {
                    return Err(invalid(format!(
                        "RingTCW required frames {need_t} exceed bounded cap {max_cap}"
                    )));
                }
                max_cap
            } else if self.cap_t == 0 {
                need_t
            } else {
                need_t.max(self.cap_t.saturating_mul(2))
            };
            self.grow_to(new_cap)?;
        }
        let stride = self.frame_stride();
        let c_dim = self.channels;
        let w = self.width;
        for dt in 0..add_t {
            let slot = (self.head_slot + self.len_t + dt) % self.cap_t;
            let dst_frame = &mut self.data[slot * stride..(slot + 1) * stride];
            let src_t = local_lo + dt;
            for c in 0..c_dim {
                let src_off = (c * total_t + src_t) * w;
                let dst_off = c * w;
                dst_frame[dst_off..dst_off + w].copy_from_slice(&src[src_off..src_off + w]);
            }
        }
        self.len_t = need_t;
        Ok(())
    }

    /// Extract `[start_t .. start_t + tile_t)` into NCHW `[1, C, tile_t, W]`, zero-padding only
    /// the right tail `[valid_t .. tile_t)` when `valid_t < tile_t`.
    fn slice_to_nchw(&self, start_t: usize, tile_t: usize, dst: &mut [f32]) -> Result<(), TtsError> {
        let end_avail = self.base_t + self.len_t;
        if start_t < self.base_t || start_t > end_avail {
            return Err(invalid(format!(
                "RingTCW slice start {start_t} out of bounds [{}..={end_avail}]",
                self.base_t
            )));
        }
        let valid_t = (end_avail - start_t).min(tile_t);
        let c_dim = self.channels;
        let w = self.width;
        let stride = self.frame_stride();
        let local_base = start_t - self.base_t;
        for dt in 0..valid_t {
            let slot = (self.head_slot + local_base + dt) % self.cap_t;
            let src_frame = &self.data[slot * stride..(slot + 1) * stride];
            for c in 0..c_dim {
                let dst_off = (c * tile_t + dt) * w;
                let src_off = c * w;
                dst[dst_off..dst_off + w].copy_from_slice(&src_frame[src_off..src_off + w]);
            }
        }
        if valid_t < tile_t {
            let pad_len = (tile_t - valid_t) * w;
            for c in 0..c_dim {
                let pad_off = (c * tile_t + valid_t) * w;
                dst[pad_off..pad_off + pad_len].fill(0.0);
            }
        }
        Ok(())
    }

    /// Extract one frequency strip `[b4_lo .. b4_hi)` over `[start_t .. start_t + tile_t)` into
    /// NCHW `[1, C, tile_t, b4_hi - b4_lo]`, zero-padding only `[valid_t .. tile_t)` when short.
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
        let valid_t = (end_avail - start_t).min(tile_t);
        let strip_w = b4_hi - b4_lo;
        let c_dim = self.channels;
        let w = self.width;
        let stride = self.frame_stride();
        let local_base = start_t - self.base_t;
        for dt in 0..valid_t {
            let slot = (self.head_slot + local_base + dt) % self.cap_t;
            let src_frame = &self.data[slot * stride..(slot + 1) * stride];
            for c in 0..c_dim {
                let dst_off = (c * tile_t + dt) * strip_w;
                let src_off = c * w + b4_lo;
                dst[dst_off..dst_off + strip_w].copy_from_slice(&src_frame[src_off..src_off + strip_w]);
            }
        }
        if valid_t < tile_t {
            let pad_len = (tile_t - valid_t) * strip_w;
            for c in 0..c_dim {
                let pad_off = (c * tile_t + valid_t) * strip_w;
                dst[pad_off..pad_off + pad_len].fill(0.0);
            }
        }
        Ok(())
    }

    /// Drop frames strictly before `keep_from_t` in O(1) without shifting buffer memory.
    fn trim_before(&mut self, keep_from_t: usize) {
        if keep_from_t <= self.base_t {
            return;
        }
        let drop_t = (keep_from_t - self.base_t).min(self.len_t);
        if drop_t == 0 {
            return;
        }
        self.base_t += drop_t;
        self.len_t -= drop_t;
        if self.len_t == 0 {
            self.head_slot = 0;
        } else {
            self.head_slot = (self.head_slot + drop_t) % self.cap_t;
        }
    }

    fn clear(&mut self) {
        self.head_slot = 0;
        self.len_t = 0;
        self.cap_t = 0;
        self.data = Vec::new();
    }
}

/// Streaming, zero-seam halo-tiled V79 NPU FP16 vocoder (`dec_pre` -> `dec_front` -> `dec_tail`)
/// coupled directly to [`StreamingStereoIstft`].
///
/// Advances each stage strictly once per global tile position (zero duplicate NPU calls across
/// DiT windows) while reusing persistent output/spec buffers and circular inter-stage halo rings
/// to keep steady-state per-tile heap allocations at 0 and streaming out 48 kHz interleaved stereo
/// PCM as soon as each `dec_tail` tile completes.
pub(crate) struct NpuAceDecoder {
    meta: NpuDecoderMeta,
    istft: StreamingStereoIstft,
    pre_in: Vec<f32>,
    front_in: Vec<f32>,
    strip_bufs: Vec<Vec<f32>>,
    out_buf: Vec<f32>,
    spec_chunk: Vec<f32>,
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

/// Hard aggregate worst-case byte budget for [`NpuAceDecoder`] covering input scratch
/// (~29.3 MiB), shared `out_buf` (64 MiB), `spec_chunk` (2 MiB), and bounded stereo circular
/// halo rings (`pre`: 191f = ~11.9 MiB, `b4`: 319f = ~159.5 MiB) -> ~266.8 MiB total on ace-v5.
pub(crate) const MAX_NPU_DECODER_SCRATCH_BYTES: usize = 320 * 1024 * 1024;

/// Compute the conservative steady-state byte footprint of an [`NpuAceDecoder`] instance for
/// `meta` (input scratch + shared output buffer + `spec_chunk` + stereo circular halo rings).
pub(crate) fn estimate_npu_decoder_rss_bytes(meta: &NpuDecoderMeta) -> Option<u64> {
    let pre_c = meta.pre.output_shape[1];
    let pre_w = meta.pre.output_shape[3];
    let b4_c = meta.front.output_shape[1];
    let b4_t = meta.front.output_shape[2];
    let b4_w = meta.front.output_shape[3];

    let pre_elems = meta.pre.frames.checked_mul(LATENT_DIM)?;
    let front_elems = pre_c.checked_mul(meta.front.frames)?.checked_mul(pre_w)?;
    let mut scratch_elems = pre_elems.checked_add(front_elems)?;
    for s in &meta.tail.strips {
        let strip_w = s.b4_hi.checked_sub(s.b4_lo)?;
        let se = b4_c.checked_mul(meta.tail.stft_frames)?.checked_mul(strip_w)?;
        scratch_elems = scratch_elems.checked_add(se)?;
    }
    let pre_out_elems = ACE_CHANNELS.checked_mul(pre_c)?.checked_mul(meta.pre.frames)?.checked_mul(pre_w)?;
    let front_out_elems = b4_c.checked_mul(b4_t)?.checked_mul(b4_w)?;
    let tail_out_elems = ACE_CHANNELS.checked_mul(meta.tail.stft_frames)?.checked_mul(meta.freq_bins)?;
    let out_elems = pre_out_elems.max(front_out_elems).max(tail_out_elems);
    let spec_elems = ACE_CHANNELS.checked_mul(2)?.checked_mul(meta.tail.stft_frames)?.checked_mul(meta.freq_bins)?;

    let (pre_ring_cap, b4_ring_cap) = ring_caps_for_meta(meta)?;
    let pre_ring_elems = ACE_CHANNELS.checked_mul(pre_ring_cap)?.checked_mul(pre_c)?.checked_mul(pre_w)?;
    let b4_ring_elems = ACE_CHANNELS.checked_mul(b4_ring_cap)?.checked_mul(b4_c)?.checked_mul(b4_w)?;

    let total_elems = (scratch_elems as u64)
        .checked_add(out_elems as u64)?
        .checked_add(spec_elems as u64)?
        .checked_add(pre_ring_elems as u64)?
        .checked_add(b4_ring_elems as u64)?;
    total_elems.checked_mul(std::mem::size_of::<f32>() as u64)
}

fn ring_caps_for_meta(meta: &NpuDecoderMeta) -> Option<(usize, usize)> {
    // Worst-case unconsumed tail frames + full final tile (which retains both halos).
    // On ace-v5: pre_cap = 63 + 128 = 191, b4_cap = 63 + 64 * 4 = 319 (covers 52 + 236 = 288
    // on 118-frame songs with zero reallocation/doubling).
    let pre_ring_cap = meta
        .front
        .frames
        .saturating_sub(1)
        .checked_add(meta.pre.frames)?;
    let b4_ring_cap = meta
        .tail
        .stft_frames
        .saturating_sub(1)
        .checked_add(meta.front.frames.checked_mul(meta.stft_scale)?)?;
    Some((pre_ring_cap, b4_ring_cap))
}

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
        let b4_t = meta.front.output_shape[2];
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
        let pre_out_elems = Self::checked_scratch_elems(&[ACE_CHANNELS, pre_c, meta.pre.frames, pre_w], "pre_out")?;
        let front_out_elems = Self::checked_scratch_elems(&[b4_c, b4_t, b4_w], "front_out")?;
        let tail_out_elems = Self::checked_scratch_elems(&[ACE_CHANNELS, meta.tail.stft_frames, meta.freq_bins], "tail_out")?;
        let max_out_elems = pre_out_elems.max(front_out_elems).max(tail_out_elems);
        let max_spec_elems = Self::checked_scratch_elems(
            &[ACE_CHANNELS, 2, meta.tail.stft_frames, meta.freq_bins],
            "spec_chunk",
        )?;
        let (pre_ring_cap, b4_ring_cap) = ring_caps_for_meta(&meta)
            .ok_or_else(|| invalid("NPU vocoder halo ring capacity overflow"))?;
        let _ = Self::checked_scratch_elems(&[ACE_CHANNELS, pre_ring_cap, pre_c, pre_w], "pre_ring")?;
        let _ = Self::checked_scratch_elems(&[ACE_CHANNELS, b4_ring_cap, b4_c, b4_w], "b4_ring")?;
        let estimated_peak_bytes = estimate_npu_decoder_rss_bytes(&meta)
            .ok_or_else(|| invalid("NPU vocoder estimated RSS overflow"))?;
        if estimated_peak_bytes > MAX_NPU_DECODER_SCRATCH_BYTES as u64 {
            return Err(invalid(format!(
                "NPU vocoder worst-case RSS ({estimated_peak_bytes} bytes) exceeds cap ({MAX_NPU_DECODER_SCRATCH_BYTES} bytes)"
            )));
        }

        let pre_in = vec![0.0f32; pre_elems];
        let front_in = vec![0.0f32; front_elems];
        let strip_bufs = strip_elems_list
            .into_iter()
            .map(|n| vec![0.0f32; n])
            .collect();
        let out_buf = vec![0.0f32; max_out_elems];
        let spec_chunk = Vec::with_capacity(max_spec_elems);
        Ok(Self {
            meta,
            istft: StreamingStereoIstft::new(),
            pre_in,
            front_in,
            strip_bufs,
            out_buf,
            spec_chunk,
            pre_ring: [
                RingTCW::new_bounded(pre_c, pre_w, pre_ring_cap),
                RingTCW::new_bounded(pre_c, pre_w, pre_ring_cap),
            ],
            b4_ring: [
                RingTCW::new_bounded(b4_c, b4_w, b4_ring_cap),
                RingTCW::new_bounded(b4_c, b4_w, b4_ring_cap),
            ],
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

    pub(crate) fn estimated_rss_bytes(&self) -> u64 {
        estimate_npu_decoder_rss_bytes(&self.meta).unwrap_or(0)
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
            let spec_len = ACE_CHANNELS * 2 * chunk_plane;
            self.spec_chunk.resize(spec_len, 0.0);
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
                let written = runner.run_multi_into(
                    &self.meta.tail.subgraph,
                    &inputs,
                    &mut self.out_buf[..expected_tail_out],
                    cancel,
                )?;
                let side_spec = &self.out_buf[..written];
                Self::verify_output(&self.meta.tail.subgraph, side_spec, expected_tail_out)?;

                for part in 0..2 {
                    let src_off = part * src_plane + local_t_lo * freq_bins;
                    let dst_off = (side * 2 + part) * chunk_plane;
                    self.spec_chunk[dst_off..dst_off + chunk_plane]
                        .copy_from_slice(&side_spec[src_off..src_off + chunk_plane]);
                }
            }

            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let skip_ref = &mut self.remaining_skip_samples;
            let emitted_ref = &mut self.emitted_samples;
            self.istft.push_stft_frames(&self.spec_chunk[..spec_len], valid_t, is_tail_last, &mut |pcm| {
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
                let written = runner.run_multi_into(
                    &self.meta.front.subgraph,
                    &[(self.meta.front.input.as_str(), &self.front_in)],
                    &mut self.out_buf[..expected_front_out],
                    cancel,
                )?;
                let b4_out = &self.out_buf[..written];
                Self::verify_output(&self.meta.front.subgraph, b4_out, expected_front_out)?;
                self.b4_ring[side].append_from_nchw(
                    b4_out,
                    b4_t,
                    local_lat_lo * scale,
                    local_lat_hi * scale,
                )?;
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
        if !all_finalized_latents.len().is_multiple_of(LATENT_DIM) {
            return Err(invalid("finalized latents must be finite and aligned to LATENT_DIM"));
        }
        let avail = all_finalized_latents.len() / LATENT_DIM;
        if avail < self.last_seen_frames {
            return Err(invalid(format!(
                "non-monotonic finalized latents: {avail} < seen {}",
                self.last_seen_frames
            )));
        }
        if all_finalized_latents[self.last_seen_frames * LATENT_DIM..]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(invalid("finalized latents must be finite and aligned to LATENT_DIM"));
        }
        if is_final && avail == 0 {
            return Err(invalid("cannot finalize NPU audio decode with 0 latent frames"));
        }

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
            let written = runner.run_multi_into(
                &self.meta.pre.subgraph,
                &[(self.meta.pre.input.as_str(), &self.pre_in)],
                &mut self.out_buf[..expected_pre_out],
                cancel,
            )?;
            let pre_out = &self.out_buf[..written];
            Self::verify_output(&self.meta.pre.subgraph, pre_out, expected_pre_out)?;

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
                )?;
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
        self.last_seen_frames = avail;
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

    #[test]
    fn ring_tcw_circular_wrap_grow_trim_and_partial_padding() {
        let (c_dim, w) = (2usize, 4usize);
        let mk_nchw = |start_t: usize, n_t: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; c_dim * n_t * w];
            for c in 0..c_dim {
                for t in 0..n_t {
                    for x in 0..w {
                        v[(c * n_t + t) * w + x] = ((start_t + t) * 100 + c * 10 + x) as f32;
                    }
                }
            }
            v
        };
        let mut ring = RingTCW::new(c_dim, w);
        let src_0 = mk_nchw(0, 6);
        ring.append_from_nchw(&src_0, 6, 0, 6).unwrap();
        assert_eq!(ring.cap_frames(), 6);
        assert_eq!(ring.head_slot, 0);

        // Trim 4 frames in O(1) -> head_slot advances without shifting buffer.
        ring.trim_before(4);
        assert_eq!((ring.base_t, ring.len_t, ring.head_slot), (4, 2, 4));

        // Append 4 frames -> wraps around physical slots [0..4) without reallocating.
        let src_1 = mk_nchw(6, 4);
        ring.append_from_nchw(&src_1, 4, 0, 4).unwrap();
        assert_eq!((ring.cap_frames(), ring.len_t, ring.head_slot), (6, 6, 4));

        // Full slice across wrap boundary into NaN-poisoned destination proves zero stale entries.
        let mut full_dst = vec![f32::NAN; c_dim * 6 * w];
        ring.slice_to_nchw(4, 6, &mut full_dst).unwrap();
        assert_eq!(full_dst, mk_nchw(4, 6));

        // Partial slice with right padding only zeros [valid_t..tile_t).
        let mut part_dst = vec![f32::NAN; c_dim * 5 * w];
        ring.slice_to_nchw(7, 5, &mut part_dst).unwrap();
        let expected_part = mk_nchw(7, 3);
        for c in 0..c_dim {
            for t in 0..5 {
                let row = &part_dst[(c * 5 + t) * w..(c * 5 + t + 1) * w];
                if t < 3 {
                    let exp = &expected_part[(c * 3 + t) * w..(c * 3 + t + 1) * w];
                    assert_eq!(row, exp);
                } else {
                    assert!(row.iter().all(|&v| v == 0.0));
                }
            }
        }

        // Strip slice across wrap boundary with partial right padding.
        let mut strip_dst = vec![f32::NAN; c_dim * 4 * 2];
        ring.slice_strip_to_nchw(8, 4, 1, 3, &mut strip_dst).unwrap();
        for c in 0..c_dim {
            for t in 0..4 {
                let row = &strip_dst[(c * 4 + t) * 2..(c * 4 + t + 1) * 2];
                if t < 2 {
                    assert_eq!(row[0], ((8 + t) * 100 + c * 10 + 1) as f32);
                    assert_eq!(row[1], ((8 + t) * 100 + c * 10 + 2) as f32);
                } else {
                    assert_eq!(row, &[0.0, 0.0]);
                }
            }
        }

        // Grow while wrapped re-linearizes existing frames into [0..len_t) with head_slot == 0.
        let src_2 = mk_nchw(10, 3);
        ring.append_from_nchw(&src_2, 3, 0, 3).unwrap();
        assert!(ring.cap_frames() >= 9);
        assert_eq!((ring.head_slot, ring.base_t, ring.len_t), (0, 4, 9));
        let mut grown_dst = vec![f32::NAN; c_dim * 9 * w];
        ring.slice_to_nchw(4, 9, &mut grown_dst).unwrap();
        assert_eq!(grown_dst, mk_nchw(4, 9));

        // Trim to empty resets head_slot = 0 cleanly; empty slice still zero-fills dst.
        ring.trim_before(13);
        assert_eq!((ring.base_t, ring.len_t, ring.head_slot), (13, 0, 0));
        ring.clear();
        let mut empty_dst = vec![f32::NAN; c_dim * 2 * w];
        ring.slice_to_nchw(13, 2, &mut empty_dst).unwrap();
        assert!(empty_dst.iter().all(|&v| v == 0.0));

        // Bounded ring fails closed instead of doubling past max_cap_t.
        let mut bounded = RingTCW::new_bounded(c_dim, w, 2);
        let src_3 = mk_nchw(0, 3);
        assert!(bounded.append_from_nchw(&src_3, 3, 0, 3).is_err());

        // Incremental finiteness check rejects NaN in newly appended frames and accepts clean prefix.
        let meta = synth_meta();
        let runner = SynthConvRunner::new(meta.clone());
        let mut dec = NpuAceDecoder::new_with_structural_validation(meta, 0).unwrap();
        assert!(dec.estimated_rss_bytes() > 0);
        assert!(dec.estimated_rss_bytes() <= MAX_NPU_DECODER_SCRATCH_BYTES as u64);
        let mut lat = vec![0.1f32; 8 * LATENT_DIM];
        dec.push_finalized_latents(&runner, &lat, false, &CancelToken::new(), &mut |_| {}).unwrap();
        lat.extend(std::iter::repeat_n(0.2f32, 4 * LATENT_DIM));
        lat[10 * LATENT_DIM + 3] = f32::NAN;
        assert!(dec.push_finalized_latents(&runner, &lat, false, &CancelToken::new(), &mut |_| {}).is_err());
    }

    #[test]
    fn npu_vocoder_118f_ace_v5_geometry_never_doubles_b4_ring() {
        // Exact ace-v5 tile/halo/stride geometry (pre=128/2/124, front=64/5/54, tail=64/9/46,
        // stft_scale=4) with compact channel/width dimensions so the test runs in milliseconds.
        // At 118 latent frames, front tile 0 emits 236 STFT frames (4 tails leave 52), then final
        // front tile 1 emits 236 STFT frames (total peak 288 <= bounded cap 319, zero doubling).
        let meta = NpuDecoderMeta {
            schema_version: 1,
            sample_rate: 48_000,
            stft_scale: 4,
            freq_bins: 2048,
            pre: NpuDecoderPreMeta {
                subgraph: "dec_pre".into(),
                input: "latent".into(),
                output: "pre_out".into(),
                input_shape: [128, LATENT_DIM],
                output_shape: [2, 2, 128, 2],
                frames: 128,
                halo_frames: 2,
                stride_frames: 124,
            },
            front: NpuDecoderFrontMeta {
                subgraph: "dec_front".into(),
                input: "side_in".into(),
                output: "b4_out".into(),
                input_shape: [1, 2, 64, 2],
                output_shape: [1, 2, 256, 4],
                frames: 64,
                halo_frames: 5,
                stride_frames: 54,
            },
            tail: NpuDecoderTailMeta {
                subgraph: "dec_tail".into(),
                output: "spectrum".into(),
                output_shape: [1, 2, 64, 2048],
                stft_frames: 64,
                halo_stft: 9,
                stride_stft: 46,
                num_strips: 2,
                b4_freq_bins: 4,
                strips: vec![
                    NpuDecoderStripMeta { input: "x_0".into(), b4_lo: 0, b4_hi: 2, out_lo: 0, out_hi: 1024 },
                    NpuDecoderStripMeta { input: "x_1".into(), b4_lo: 2, b4_hi: 4, out_lo: 1024, out_hi: 2048 },
                ],
            },
        };
        struct ZeroRunner {
            pre_len: usize,
            front_len: usize,
            tail_len: usize,
        }
        impl NpuVocoderRunner for ZeroRunner {
            fn run_multi(&self, _: &str, _: &[(&str, &[f32])], _: &CancelToken) -> Result<Vec<f32>, TtsError> {
                panic!("NpuAceDecoder must use run_multi_into slice fast path");
            }
            fn run_multi_into(
                &self,
                id: &str,
                _: &[(&str, &[f32])],
                out: &mut [f32],
                _: &CancelToken,
            ) -> Result<usize, TtsError> {
                let n = match id {
                    "dec_pre" => self.pre_len,
                    "dec_front" => self.front_len,
                    "dec_tail" => self.tail_len,
                    _ => return Err(invalid(format!("unexpected subgraph {id}"))),
                };
                assert_eq!(out.len(), n, "out slice must match exact output size for {id}");
                out.fill(0.0);
                Ok(n)
            }
        }
        let runner = ZeroRunner {
            pre_len: 2 * 2 * 128 * 2,
            front_len: 2 * 256 * 4,
            tail_len: 2 * 64 * 2048,
        };
        let mut dec = NpuAceDecoder::new_with_structural_validation(meta, 0).unwrap();
        let out_ptr = dec.out_buf.as_ptr();
        let out_cap = dec.out_buf.capacity();
        let latents = vec![0.05f32; 118 * LATENT_DIM];
        let mut pcm_len = 0usize;
        dec.push_finalized_latents(&runner, &latents, true, &CancelToken::new(), &mut |c| pcm_len += c.len())
            .unwrap();
        assert_eq!(pcm_len, 118 * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS);
        assert_eq!(dec.out_buf.as_ptr(), out_ptr, "out_buf must never reallocate");
        assert_eq!(dec.out_buf.capacity(), out_cap, "out_buf capacity must stay fixed");
        // Verify clear() released b4_ring after final tail, and verify exact bounded cap math.
        assert_eq!(dec.b4_ring[0].cap_frames(), 0);
        // Check mid-stream ring cap on 118f with non-final push? Re-run check on ring_caps_for_meta:
        let (pre_cap, b4_cap) = ring_caps_for_meta(&dec.meta).unwrap();
        assert_eq!((pre_cap, b4_cap), (191, 319));
        // Real ace-v5 worst-case RSS fits cleanly inside MAX_NPU_DECODER_SCRATCH_BYTES (320 MiB).
        let ace_v5_meta = NpuDecoderMeta {
            pre: NpuDecoderPreMeta { output_shape: [2, 1024, 128, 8], ..dec.meta.pre.clone() },
            front: NpuDecoderFrontMeta { input_shape: [1, 1024, 64, 8], output_shape: [1, 512, 256, 128], ..dec.meta.front.clone() },
            tail: NpuDecoderTailMeta {
                b4_freq_bins: 128,
                num_strips: 16,
                strips: (0..16)
                    .map(|i| {
                        let out_lo = i * 128;
                        let b4_lo = if i == 0 { 0 } else { i * 8 - 3 };
                        let b4_hi = if i == 15 { 128 } else { (i + 1) * 8 + 3 };
                        NpuDecoderStripMeta { input: format!("x_{i}"), b4_lo, b4_hi, out_lo, out_hi: out_lo + 128 }
                    })
                    .collect(),
                ..dec.meta.tail.clone()
            },
            ..dec.meta
        };
        let ace_v5_rss = estimate_npu_decoder_rss_bytes(&ace_v5_meta).unwrap();
        assert!(ace_v5_rss <= MAX_NPU_DECODER_SCRATCH_BYTES as u64, "ace-v5 rss={ace_v5_rss}");
        assert!(ace_v5_rss > 260 * 1024 * 1024 && ace_v5_rss < 275 * 1024 * 1024, "ace-v5 rss={ace_v5_rss}");
    }
}
