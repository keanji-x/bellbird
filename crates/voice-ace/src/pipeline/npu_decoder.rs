//! Halo-tiled V79 NPU FP16 vocoder (`dec_pre` -> `dec_front` -> `dec_tail`) with continuous
//! streaming 48 kHz stereo iSTFT. Zero GPU / Vulkan dependencies.

use std::{
    sync::mpsc,
    time::Duration,
};
use voice_contract::{CancelToken, TtsError};
use crate::{
    audio::{StreamingStereoIstft, ACE_CHANNELS, ACE_SAMPLES_PER_LATENT},
    config::{NpuDecoderMeta, NpuDecoderStripMeta, LATENT_DIM},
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

    /// Returns `true` when outputs written by `run_multi` / `run_multi_into` are already
    /// guaranteed finite (e.g. checked by `CompiledSubgraph::run_guarded` via ARM64 NEON).
    fn outputs_preverified_finite(&self) -> bool {
        false
    }

    /// Optional per-stage `PerfHint` override hook (e.g., `Burst` for `ace-v6` micro-kernel tail
    /// and `Balanced` for `dec_pre`/`dec_front`).
    fn set_perf_hint(&self, _hint: voice_runtime::PerfHint) {}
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

    fn outputs_preverified_finite(&self) -> bool {
        true
    }

    fn set_perf_hint(&self, hint: voice_runtime::PerfHint) {
        Flash::set_perf_hint(self, hint);
    }
}

/// Circular channel-major `[C, cap_t, W]` sliding ring buffer holding contiguous unconsumed
/// frames starting at global frame index `base_t` and physical slot `head_slot`.
///
/// Channel-major storage matches NCHW layout directly, turning `append_from_nchw` and
/// `slice_to_nchw` into large contiguous per-channel copies (no double transpose, no `drain`).
struct RingCTW {
    channels: usize,
    width: usize,
    base_t: usize,
    head_slot: usize,
    cap_t: usize,
    len_t: usize,
    max_cap_t: Option<usize>,
    data: Vec<f32>,
}

const RING_PAR_MIN_CHANNELS: usize = 64;
const RING_PAR_MAX_THREADS: usize = 4;

impl RingCTW {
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
    fn ch_stride(&self) -> usize {
        self.cap_t * self.width
    }

    #[cfg(test)]
    fn cap_frames(&self) -> usize {
        self.cap_t
    }

    fn grow_to(&mut self, new_cap_t: usize) -> Result<(), TtsError> {
        let c_dim = self.channels;
        let w = self.width;
        if new_cap_t <= self.cap_t || c_dim == 0 || w == 0 {
            return Ok(());
        }
        let alloc_elems = c_dim
            .checked_mul(new_cap_t)
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| invalid("RingCTW buffer element count overflow"))?;
        let mut next = vec![0.0f32; alloc_elems];
        if self.len_t > 0 {
            let old_cap = self.cap_t;
            let first = self.len_t.min(old_cap - self.head_slot);
            let rem = self.len_t - first;
            let first_elems = first * w;
            let rem_elems = rem * w;
            for c in 0..c_dim {
                let src_base = c * old_cap * w;
                let dst_base = c * new_cap_t * w;
                let s0 = src_base + self.head_slot * w;
                next[dst_base..dst_base + first_elems]
                    .copy_from_slice(&self.data[s0..s0 + first_elems]);
                if rem_elems > 0 {
                    next[dst_base + first_elems..dst_base + first_elems + rem_elems]
                        .copy_from_slice(&self.data[src_base..src_base + rem_elems]);
                }
            }
        }
        self.data = next;
        self.head_slot = 0;
        self.cap_t = new_cap_t;
        Ok(())
    }

    /// Append `[local_lo .. local_hi)` time frames from an NCHW `[C, total_t, W]` tensor
    /// using at most two contiguous copies per channel.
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
            .ok_or_else(|| invalid("RingCTW frame count overflow"))?;
        if need_t > self.cap_t {
            let new_cap = if let Some(max_cap) = self.max_cap_t {
                if need_t > max_cap {
                    return Err(invalid(format!(
                        "RingCTW required frames {need_t} exceed bounded cap {max_cap}"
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
        let c_dim = self.channels;
        let w = self.width;
        let cap_t = self.cap_t;
        let dst_ch_stride = cap_t * w;
        let src_ch_stride = total_t * w;
        let tail_slot = (self.head_slot + self.len_t) % cap_t;
        let first = add_t.min(cap_t - tail_slot);
        let rem = add_t - first;
        let first_elems = first * w;
        let rem_elems = rem * w;
        let tail_off = tail_slot * w;
        let lo_off = local_lo * w;

        let copy_chunk = |c_lo: usize, dst_chunk: &mut [f32]| {
            let n_ch = dst_chunk.len() / dst_ch_stride;
            for dc in 0..n_ch {
                let c = c_lo + dc;
                let s0 = c * src_ch_stride + lo_off;
                let d0 = dc * dst_ch_stride + tail_off;
                dst_chunk[d0..d0 + first_elems].copy_from_slice(&src[s0..s0 + first_elems]);
                if rem_elems > 0 {
                    let d1 = dc * dst_ch_stride;
                    dst_chunk[d1..d1 + rem_elems]
                        .copy_from_slice(&src[s0 + first_elems..s0 + first_elems + rem_elems]);
                }
            }
        };

        if c_dim >= RING_PAR_MIN_CHANNELS && add_t * w >= 1024 {
            let ch_per_thread = c_dim.div_ceil(RING_PAR_MAX_THREADS);
            let chunk_elems = ch_per_thread * dst_ch_stride;
            let work: Vec<(usize, &mut [f32])> = self
                .data
                .chunks_mut(chunk_elems)
                .enumerate()
                .map(|(t_idx, dst_chunk)| (t_idx * ch_per_thread, dst_chunk))
                .collect();
            let n_spawn = work.len().saturating_sub(1);
            let queue = std::sync::Mutex::new(work);
            let run_worker = || loop {
                let item = queue.lock().unwrap_or_else(|e| e.into_inner()).pop();
                let Some((c_lo, dst_chunk)) = item else { break };
                copy_chunk(c_lo, dst_chunk);
            };
            std::thread::scope(|scope| {
                for _ in 0..n_spawn {
                    if std::thread::Builder::new()
                        .spawn_scoped(scope, run_worker)
                        .is_err()
                    {
                        break;
                    }
                }
                // Caller thread always drains work (and runs everything inline if spawning fails).
                run_worker();
            });
        } else {
            copy_chunk(0, &mut self.data);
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
                "RingCTW slice start {start_t} out of bounds [{}..={end_avail}]",
                self.base_t
            )));
        }
        let valid_t = (end_avail - start_t).min(tile_t);
        let c_dim = self.channels;
        let w = self.width;
        let cap_t = self.cap_t;
        let src_ch_stride = self.ch_stride();
        let dst_ch_stride = tile_t * w;
        if valid_t == 0 {
            dst[..c_dim * dst_ch_stride].fill(0.0);
            return Ok(());
        }
        let local_base = start_t - self.base_t;
        let src_slot = (self.head_slot + local_base) % cap_t;
        let first = valid_t.min(cap_t - src_slot);
        let rem = valid_t - first;
        let first_elems = first * w;
        let rem_elems = rem * w;
        let slot_off = src_slot * w;
        let pad_elems = (tile_t - valid_t) * w;
        let valid_elems = valid_t * w;

        for c in 0..c_dim {
            let s_base = c * src_ch_stride;
            let d_base = c * dst_ch_stride;
            dst[d_base..d_base + first_elems]
                .copy_from_slice(&self.data[s_base + slot_off..s_base + slot_off + first_elems]);
            if rem_elems > 0 {
                dst[d_base + first_elems..d_base + first_elems + rem_elems]
                    .copy_from_slice(&self.data[s_base..s_base + rem_elems]);
            }
            if pad_elems > 0 {
                dst[d_base + valid_elems..d_base + dst_ch_stride].fill(0.0);
            }
        }
        Ok(())
    }

    /// Extract all frequency strips for `[start_t .. start_t + tile_t)` in a single channel-major
    /// pass (reading each source row once while hot in L1), parallelized across up to 4 threads.
    fn slice_all_strips_to_nchw(
        &self,
        start_t: usize,
        tile_t: usize,
        strips: &[NpuDecoderStripMeta],
        strip_bufs: &mut [Vec<f32>],
    ) -> Result<(), TtsError> {
        let end_avail = self.base_t + self.len_t;
        if start_t < self.base_t || start_t > end_avail {
            return Err(invalid(format!(
                "RingCTW strip slice start {start_t} out of bounds [{}..={end_avail}]",
                self.base_t
            )));
        }
        if strips.len() != strip_bufs.len() {
            return Err(invalid("RingCTW strip count mismatch"));
        }
        let valid_t = (end_avail - start_t).min(tile_t);
        let c_dim = self.channels;
        let w = self.width;
        if valid_t == 0 {
            for (strip, buf) in strips.iter().zip(strip_bufs.iter_mut()) {
                let sw = strip.b4_hi - strip.b4_lo;
                buf[..c_dim * tile_t * sw].fill(0.0);
            }
            return Ok(());
        }
        let cap_t = self.cap_t;
        let src_ch_stride = self.ch_stride();
        let local_base = start_t - self.base_t;
        let src_slot = (self.head_slot + local_base) % cap_t;
        let first = valid_t.min(cap_t - src_slot);
        let data = self.data.as_slice();

        let extract_range = |c_lo: usize, c_hi: usize, dsts: &mut [&mut [f32]]| {
            let pad_t = tile_t - valid_t;
            for c in c_lo..c_hi {
                let dc = c - c_lo;
                let ch_base = c * src_ch_stride;
                for dt in 0..valid_t {
                    let row_slot = if dt < first {
                        src_slot + dt
                    } else {
                        dt - first
                    };
                    let row_off = ch_base + row_slot * w;
                    let src_row = &data[row_off..row_off + w];
                    for (strip, dst) in strips.iter().zip(dsts.iter_mut()) {
                        let sw = strip.b4_hi - strip.b4_lo;
                        let dst_off = (dc * tile_t + dt) * sw;
                        dst[dst_off..dst_off + sw]
                            .copy_from_slice(&src_row[strip.b4_lo..strip.b4_hi]);
                    }
                }
                if pad_t > 0 {
                    for (strip, dst) in strips.iter().zip(dsts.iter_mut()) {
                        let sw = strip.b4_hi - strip.b4_lo;
                        let pad_off = (dc * tile_t + valid_t) * sw;
                        let pad_len = pad_t * sw;
                        dst[pad_off..pad_off + pad_len].fill(0.0);
                    }
                }
            }
        };

        if c_dim >= RING_PAR_MIN_CHANNELS && strips.len() > 1 {
            let n_threads = RING_PAR_MAX_THREADS.min(c_dim / 16).max(1);
            let ch_per_thread = c_dim.div_ceil(n_threads);
            let mut tails: Vec<&mut [f32]> = strip_bufs.iter_mut().map(Vec::as_mut_slice).collect();
            let mut work: Vec<(usize, usize, Vec<&mut [f32]>)> = Vec::with_capacity(n_threads);
            let mut c_lo = 0usize;
            while c_lo < c_dim {
                let c_hi = (c_lo + ch_per_thread).min(c_dim);
                let n_ch = c_hi - c_lo;
                let mut part_dsts: Vec<&mut [f32]> = Vec::with_capacity(strips.len());
                let mut next_tails: Vec<&mut [f32]> = Vec::with_capacity(strips.len());
                for (strip, tail) in strips.iter().zip(tails) {
                    let sw = strip.b4_hi - strip.b4_lo;
                    let (head, rest) = tail.split_at_mut(n_ch * tile_t * sw);
                    part_dsts.push(head);
                    next_tails.push(rest);
                }
                tails = next_tails;
                work.push((c_lo, c_hi, part_dsts));
                c_lo = c_hi;
            }
            let n_spawn = work.len().saturating_sub(1);
            let queue = std::sync::Mutex::new(work);
            let run_worker = || loop {
                let item = queue.lock().unwrap_or_else(|e| e.into_inner()).pop();
                let Some((lo, hi, mut part_dsts)) = item else {
                    break;
                };
                extract_range(lo, hi, &mut part_dsts);
            };
            std::thread::scope(|scope| {
                for _ in 0..n_spawn {
                    if std::thread::Builder::new()
                        .spawn_scoped(scope, run_worker)
                        .is_err()
                    {
                        break;
                    }
                }
                // Caller thread always drains work (and runs everything inline if spawning fails).
                run_worker();
            });
        } else {
            let mut all_dsts: Vec<&mut [f32]> =
                strip_bufs.iter_mut().map(Vec::as_mut_slice).collect();
            extract_range(0, c_dim, &mut all_dsts);
        }
        Ok(())
    }

    /// Extract one frequency strip `[b4_lo .. b4_hi)` over `[start_t .. start_t + tile_t)` into
    /// NCHW `[1, C, tile_t, b4_hi - b4_lo]`, zero-padding only `[valid_t .. tile_t)` when short.
    #[cfg(test)]
    fn slice_strip_to_nchw(
        &self,
        start_t: usize,
        tile_t: usize,
        b4_lo: usize,
        b4_hi: usize,
        dst: &mut [f32],
    ) -> Result<(), TtsError> {
        let strip = NpuDecoderStripMeta {
            input: String::new(),
            b4_lo,
            b4_hi,
            out_lo: 0,
            out_hi: 0,
        };
        let mut tmp = vec![dst.to_vec()];
        self.slice_all_strips_to_nchw(start_t, tile_t, &[strip], &mut tmp)?;
        dst.copy_from_slice(&tmp[0]);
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

struct IstftJob {
    spec: Vec<f32>,
    valid_t: usize,
    is_final: bool,
}

/// Bounded queue depth between `dec_tail` and the async iSTFT worker.
const ISTFT_JOB_QUEUE_CAP: usize = 2;

/// Exact peak live `spec_chunk` buffers in the async pipeline:
/// 1 active in the iSTFT worker + `ISTFT_JOB_QUEUE_CAP` (2) queued + 1 active/recycling in producer = 4.
const SPEC_POOL_SLOTS: usize = ISTFT_JOB_QUEUE_CAP + 2;

/// Streaming, zero-seam halo-tiled V79 NPU FP16 vocoder (`dec_pre` -> `dec_front` -> `dec_tail`)
/// coupled to [`StreamingStereoIstft`] running concurrently on a scoped worker thread.
///
/// Advances each stage strictly once per global tile position (zero duplicate NPU calls across
/// DiT windows) while reusing persistent output/spec buffers and channel-major circular halo rings
/// to keep steady-state per-tile heap allocations at 0 and streaming out 48 kHz interleaved stereo
/// PCM as soon as each `dec_tail` tile completes.
pub(crate) struct NpuAceDecoder {
    meta: NpuDecoderMeta,
    istft: StreamingStereoIstft,
    pre_in: Vec<f32>,
    front_in: Vec<f32>,
    strip_bufs: Vec<Vec<f32>>,
    mid_snake_table: Vec<f32>,
    out_buf: Vec<f32>,
    spec_pool: Vec<Vec<f32>>,
    max_spec_elems: usize,
    pre_ring: [RingCTW; ACE_CHANNELS],
    b4_ring: [RingCTW; ACE_CHANNELS],
    base_lat: usize,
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
    front_perf: Option<voice_runtime::PerfHint>,
    tail_perf: Option<voice_runtime::PerfHint>,
    seg_id: u64,
    push_count: usize,
    cum_perf: crate::perf::NpuDecPushPerf,
}

/// Hard aggregate worst-case byte budget for [`NpuAceDecoder`] covering input scratch
/// (~29.3-34.1 MiB), shared `out_buf` (64 MiB), pipelined `spec_pool` (4 x 2-2.5 MiB), and bounded
/// stereo circular halo rings (`pre`: 191f = ~11.9 MiB, `b4`: 319-335f = ~159.5-167.5 MiB).
pub(crate) const MAX_NPU_DECODER_SCRATCH_BYTES: usize = 320 * 1024 * 1024;

/// Compute the conservative steady-state byte footprint of an [`NpuAceDecoder`] instance for
/// `meta` (input scratch + shared output buffer + `spec_pool` + stereo circular halo rings +
/// pre-decoded micro-kernel Snake table).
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
    let snake_elems = match &meta.tail.micro_kernel {
        Some(mk) => {
            let [r, p, c] = mk.snake_table_shape;
            r.checked_mul(p)?.checked_mul(c)?
        }
        None => 0,
    };
    let tail_out_w = if meta.tail.micro_kernel.is_some() {
        meta.tail.output_shape[3]
    } else {
        meta.freq_bins
    };
    let pre_out_elems = ACE_CHANNELS.checked_mul(pre_c)?.checked_mul(meta.pre.frames)?.checked_mul(pre_w)?;
    let front_out_elems = b4_c.checked_mul(b4_t)?.checked_mul(b4_w)?;
    let tail_out_elems = ACE_CHANNELS.checked_mul(meta.tail.stft_frames)?.checked_mul(tail_out_w)?;
    let out_elems = pre_out_elems.max(front_out_elems).max(tail_out_elems);
    let spec_elems = ACE_CHANNELS
        .checked_mul(2)?
        .checked_mul(meta.tail.stft_frames)?
        .checked_mul(meta.freq_bins)?
        .checked_mul(SPEC_POOL_SLOTS)?;

    let (pre_ring_cap, b4_ring_cap) = ring_caps_for_meta(meta)?;
    let pre_ring_elems = ACE_CHANNELS.checked_mul(pre_ring_cap)?.checked_mul(pre_c)?.checked_mul(pre_w)?;
    let b4_ring_elems = ACE_CHANNELS.checked_mul(b4_ring_cap)?.checked_mul(b4_c)?.checked_mul(b4_w)?;

    let total_elems = (scratch_elems as u64)
        .checked_add(snake_elems as u64)?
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
        let mid_snake_table = match &meta.tail.micro_kernel {
            Some(mk) => mk.decode_snake_table()?,
            None => Vec::new(),
        };
        let tail_out_w = if meta.tail.micro_kernel.is_some() {
            meta.tail.output_shape[3]
        } else {
            meta.freq_bins
        };
        let pre_out_elems = Self::checked_scratch_elems(&[ACE_CHANNELS, pre_c, meta.pre.frames, pre_w], "pre_out")?;
        let front_out_elems = Self::checked_scratch_elems(&[b4_c, b4_t, b4_w], "front_out")?;
        let tail_out_elems = Self::checked_scratch_elems(&[ACE_CHANNELS, meta.tail.stft_frames, tail_out_w], "tail_out")?;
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
        let spec_pool = (0..SPEC_POOL_SLOTS)
            .map(|_| Vec::with_capacity(max_spec_elems))
            .collect();
        let mut dec = Self {
            meta,
            istft: StreamingStereoIstft::new(),
            pre_in,
            front_in,
            strip_bufs,
            mid_snake_table,
            out_buf,
            spec_pool,
            max_spec_elems,
            pre_ring: [
                RingCTW::new_bounded(pre_c, pre_w, pre_ring_cap),
                RingCTW::new_bounded(pre_c, pre_w, pre_ring_cap),
            ],
            b4_ring: [
                RingCTW::new_bounded(b4_c, b4_w, b4_ring_cap),
                RingCTW::new_bounded(b4_c, b4_w, b4_ring_cap),
            ],
            base_lat: 0,
            last_seen_frames: 0,
            pre_next_start: 0,
            pre_valid_end: 0,
            pre_done: false,
            front_next_start: 0,
            front_valid_end: 0,
            front_done: false,
            tail_next_start: 0,
            tail_done: false,
            remaining_skip_samples: 0,
            emitted_samples: 0,
            finished: false,
            front_perf: None,
            tail_perf: None,
            seg_id: 0,
            push_count: 0,
            cum_perf: crate::perf::NpuDecPushPerf::default(),
        };
        dec.apply_skip_decode_base(initial_skip_samples);
        Ok(dec)
    }

    pub(crate) fn estimated_rss_bytes(&self) -> u64 {
        estimate_npu_decoder_rss_bytes(&self.meta).unwrap_or(0)
    }

    /// Configure leading PCM samples to skip; when called before any decoding starts, shifts all
    /// stage cursors forward to `skip_frames - halo_latents` so discarded rolling prefix frames are
    /// never passed through `dec_pre` / `dec_front` / `dec_tail`.
    fn apply_skip_decode_base(&mut self, skip_samples: usize) {
        let can_rebase = self.last_seen_frames == 0
            && !self.pre_done
            && !self.front_done
            && !self.tail_done
            && self.pre_next_start == self.base_lat
            && self.front_next_start == self.base_lat
            && self.tail_next_start == self.base_lat.saturating_mul(self.meta.stft_scale);
        if !can_rebase {
            self.remaining_skip_samples = skip_samples;
            return;
        }
        let samples_per_latent = ACE_SAMPLES_PER_LATENT * ACE_CHANNELS;
        let skip_frames = skip_samples / samples_per_latent;
        let halo_latents = self
            .meta
            .pre
            .halo_frames
            .saturating_add(self.meta.front.halo_frames)
            .saturating_add(self.meta.tail.halo_stft.div_ceil(self.meta.stft_scale))
            .saturating_add(4);
        let base_lat = skip_frames.saturating_sub(halo_latents);
        let scale = self.meta.stft_scale;
        let base_stft = base_lat.saturating_mul(scale);
        self.base_lat = base_lat;
        self.pre_next_start = base_lat;
        self.pre_valid_end = base_lat;
        self.front_next_start = base_lat;
        self.front_valid_end = base_stft;
        self.tail_next_start = base_stft;
        for ring in &mut self.pre_ring {
            ring.base_t = base_lat;
        }
        for ring in &mut self.b4_ring {
            ring.base_t = base_stft;
        }
        self.remaining_skip_samples =
            skip_samples.saturating_sub(base_lat.saturating_mul(samples_per_latent));
    }

    pub(crate) fn set_seg_id(&mut self, seg_id: u64) {
        self.seg_id = seg_id;
    }

    pub(crate) fn set_stage_perf_hints(
        &mut self,
        front_perf: voice_runtime::PerfHint,
        tail_perf: voice_runtime::PerfHint,
    ) {
        self.front_perf = Some(front_perf);
        self.tail_perf = Some(tail_perf);
    }

    pub(crate) fn set_initial_skip_samples(&mut self, skip_samples: usize) {
        self.apply_skip_decode_base(skip_samples);
    }

    #[cfg(test)]
    pub(crate) fn emitted_samples(&self) -> usize {
        self.emitted_samples
    }

    fn verify_output(
        name: &str,
        out: &[f32],
        expected_len: usize,
        preverified_finite: bool,
    ) -> Result<(), TtsError> {
        if out.len() != expected_len {
            return Err(invalid(format!(
                "NPU vocoder {name} output len {} != expected {expected_len}",
                out.len()
            )));
        }
        if !preverified_finite && out.iter().any(|v| !v.is_finite()) {
            return Err(invalid(format!("NPU vocoder {name} produced non-finite output")));
        }
        Ok(())
    }

    fn emit_pcm_chunk(
        skip_ref: &mut usize,
        emitted_ref: &mut usize,
        cancel: &CancelToken,
        item: Result<Vec<f32>, TtsError>,
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        let pcm = item?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let slice = if *skip_ref >= pcm.len() {
            *skip_ref -= pcm.len();
            return Ok(());
        } else if *skip_ref > 0 {
            let s = &pcm[*skip_ref..];
            *skip_ref = 0;
            s
        } else {
            pcm.as_slice()
        };
        if !slice.is_empty() {
            *emitted_ref += slice.len();
            on_pcm_chunk(slice);
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
        }
        Ok(())
    }

    fn drain_ready_istft(
        pcm_rx: &mpsc::Receiver<Result<Vec<f32>, TtsError>>,
        skip_ref: &mut usize,
        emitted_ref: &mut usize,
        cancel: &CancelToken,
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        while let Ok(item) = pcm_rx.try_recv() {
            Self::emit_pcm_chunk(skip_ref, emitted_ref, cancel, item, on_pcm_chunk)?;
        }
        Ok(())
    }

    fn drain_recycled_specs(
        recycle_rx: &mpsc::Receiver<Vec<f32>>,
        spec_pool: &mut Vec<Vec<f32>>,
    ) {
        while let Ok(buf) = recycle_rx.try_recv() {
            if spec_pool.len() < SPEC_POOL_SLOTS {
                spec_pool.push(buf);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_istft_job(
        mut pending: Option<IstftJob>,
        job_tx: Option<&mpsc::SyncSender<IstftJob>>,
        pcm_rx: Option<&mpsc::Receiver<Result<Vec<f32>, TtsError>>>,
        recycle_rx: Option<&mpsc::Receiver<Vec<f32>>>,
        inline_istft: Option<&mut StreamingStereoIstft>,
        spec_pool: &mut Vec<Vec<f32>>,
        skip_ref: &mut usize,
        emitted_ref: &mut usize,
        cancel: &CancelToken,
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        if let Some(istft) = inline_istft {
            let Some(job) = pending.take() else {
                return Ok(());
            };
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let mut cb_err: Option<TtsError> = None;
            let res = istft.push_stft_frames(&job.spec, job.valid_t, job.is_final, &mut |pcm| {
                if cb_err.is_some() {
                    return;
                }
                if cancel.is_cancelled() {
                    cb_err = Some(TtsError::Cancelled);
                    return;
                }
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
                    if cancel.is_cancelled() {
                        cb_err = Some(TtsError::Cancelled);
                    }
                }
            });
            if spec_pool.len() < SPEC_POOL_SLOTS {
                spec_pool.push(job.spec);
            }
            if let Some(err) = cb_err {
                return Err(err);
            }
            res?;
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            return Ok(());
        }

        let job_tx = job_tx.expect("async job_tx present");
        let pcm_rx = pcm_rx.expect("async pcm_rx present");
        let recycle_rx = recycle_rx.expect("async recycle_rx present");
        while let Some(job) = pending.take() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            Self::drain_recycled_specs(recycle_rx, spec_pool);
            Self::drain_ready_istft(pcm_rx, skip_ref, emitted_ref, cancel, on_pcm_chunk)?;
            match job_tx.try_send(job) {
                Ok(()) => break,
                Err(mpsc::TrySendError::Full(returned)) => {
                    pending = Some(returned);
                    match pcm_rx.recv_timeout(Duration::from_millis(2)) {
                        Ok(item) => {
                            Self::emit_pcm_chunk(skip_ref, emitted_ref, cancel, item, on_pcm_chunk)?
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            return Err(if cancel.is_cancelled() {
                                TtsError::Cancelled
                            } else {
                                TtsError::Internal("iSTFT worker thread disconnected".into())
                            });
                        }
                    }
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    Self::drain_ready_istft(pcm_rx, skip_ref, emitted_ref, cancel, on_pcm_chunk)?;
                    return Err(if cancel.is_cancelled() {
                        TtsError::Cancelled
                    } else {
                        TtsError::Internal("iSTFT worker thread disconnected".into())
                    });
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn drain_tail(
        &mut self,
        runner: &dyn NpuVocoderRunner,
        job_tx: Option<&mpsc::SyncSender<IstftJob>>,
        pcm_rx: Option<&mpsc::Receiver<Result<Vec<f32>, TtsError>>>,
        recycle_rx: Option<&mpsc::Receiver<Vec<f32>>>,
        mut inline_istft: Option<&mut StreamingStereoIstft>,
        cancel: &CancelToken,
        mut perf: Option<&mut crate::perf::NpuDecPushPerf>,
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        let tail_t = self.meta.tail.stft_frames;
        let tail_halo = self.meta.tail.halo_stft;
        let tail_stride = self.meta.tail.stride_stft;
        let freq_bins = self.meta.freq_bins;
        let base_stft = self.base_lat * self.meta.stft_scale;
        let is_micro = self.meta.tail.micro_kernel.is_some();
        let strip_out_w = if is_micro { self.meta.tail.output_shape[3] } else { freq_bins };
        let expected_tail_out = ACE_CHANNELS * tail_t * strip_out_w;
        let preverified = runner.outputs_preverified_finite();

        // Switch to `tail_perf` for the tail drain and always restore `front_perf` on exit
        // (including error, cancel, or unwind).
        struct TailPerfGuard<'a> {
            runner: &'a dyn NpuVocoderRunner,
            restore: Option<voice_runtime::PerfHint>,
        }
        impl Drop for TailPerfGuard<'_> {
            fn drop(&mut self) {
                if let Some(hint) = self.restore {
                    self.runner.set_perf_hint(hint);
                }
            }
        }
        let _perf_guard = match (self.front_perf, self.tail_perf) {
            (Some(fp), Some(tp)) if fp != tp => {
                runner.set_perf_hint(tp);
                Some(TailPerfGuard { runner, restore: Some(fp) })
            }
            (_, Some(tp)) => {
                runner.set_perf_hint(tp);
                None
            }
            _ => None,
        };

        const STACK_IN_CAP: usize = 32;
        while !self.tail_done && self.tail_next_start < self.front_valid_end {
            if !self.front_done && self.tail_next_start + tail_t > self.front_valid_end {
                break;
            }
            let is_tail_last = self.front_done && self.tail_next_start + tail_t >= self.front_valid_end;
            let local_t_lo = if self.tail_next_start == base_stft { 0 } else { tail_halo };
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
            let t_alloc = perf.as_ref().map(|_| std::time::Instant::now());
            if let Some(rrx) = recycle_rx {
                Self::drain_recycled_specs(rrx, &mut self.spec_pool);
            }
            let mut spec_buf = self
                .spec_pool
                .pop()
                .unwrap_or_else(|| Vec::with_capacity(self.max_spec_elems));
            spec_buf.resize(spec_len, 0.0);
            if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_alloc) {
                p.tail_alloc_us += crate::perf::elapsed_us(t0);
            }
            let src_plane = tail_t * strip_out_w;

            for side in 0..ACE_CHANNELS {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                let t_sl = perf.as_ref().map(|_| std::time::Instant::now());
                self.b4_ring[side].slice_all_strips_to_nchw(
                    self.tail_next_start,
                    tail_t,
                    &self.meta.tail.strips,
                    &mut self.strip_bufs,
                )?;
                if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_sl) {
                    p.tail_slice_us += crate::perf::elapsed_us(t0);
                }
                let mut stack_inputs: [(&str, &[f32]); STACK_IN_CAP] = [("", &[]); STACK_IN_CAP];
                let mut heap_inputs: Vec<(&str, &[f32])> = Vec::new();
                if let Some(ref mk) = self.meta.tail.micro_kernel {
                    let num_strips = self.meta.tail.strips.len();
                    let snake_cols = mk.snake_table_shape[2];
                    let snake_table = self.mid_snake_table.as_slice();
                    let need_heap = 1 + mk.snake_inputs.len() > STACK_IN_CAP;
                    if need_heap {
                        heap_inputs.reserve(1 + mk.snake_inputs.len());
                    }
                    for k in 0..num_strips {
                        if cancel.is_cancelled() {
                            return Err(TtsError::Cancelled);
                        }
                        let strip = &self.meta.tail.strips[k];
                        let x_pair = (mk.x_input.as_str(), self.strip_bufs[k].as_slice());
                        let (sg_id, inputs_slice): (&str, &[(&str, &[f32])]) = if k == 0 {
                            stack_inputs[0] = x_pair;
                            (mk.lo_subgraph.as_str(), &stack_inputs[..1])
                        } else if k == num_strips - 1 {
                            stack_inputs[0] = x_pair;
                            (mk.hi_subgraph.as_str(), &stack_inputs[..1])
                        } else {
                            let r_idx = k - 1;
                            let slice = if !need_heap {
                                stack_inputs[0] = x_pair;
                                for (i, si) in mk.snake_inputs.iter().enumerate() {
                                    let base = (r_idx * 2 + si.row) * snake_cols + si.offset;
                                    stack_inputs[1 + i] = (
                                        si.name.as_str(),
                                        &snake_table[base..base + si.len],
                                    );
                                }
                                &stack_inputs[..1 + mk.snake_inputs.len()]
                            } else {
                                heap_inputs.clear();
                                heap_inputs.push(x_pair);
                                for si in &mk.snake_inputs {
                                    let base = (r_idx * 2 + si.row) * snake_cols + si.offset;
                                    heap_inputs.push((
                                        si.name.as_str(),
                                        &snake_table[base..base + si.len],
                                    ));
                                }
                                heap_inputs.as_slice()
                            };
                            (mk.mid_subgraph.as_str(), slice)
                        };
                        let t_npu = perf.as_ref().map(|_| std::time::Instant::now());
                        let written = runner.run_multi_into(
                            sg_id,
                            inputs_slice,
                            &mut self.out_buf[..expected_tail_out],
                            cancel,
                        )?;
                        if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_npu) {
                            p.tail_n += 1;
                            p.tail_npu_us += crate::perf::elapsed_us(t0);
                        }
                        let side_spec = &self.out_buf[..written];
                        let t_ver = perf.as_ref().map(|_| std::time::Instant::now());
                        Self::verify_output(sg_id, side_spec, expected_tail_out, preverified)?;
                        if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_ver) {
                            p.tail_ver_us += crate::perf::elapsed_us(t0);
                        }
                        let t_dr = perf.as_ref().map(|_| std::time::Instant::now());
                        for part in 0..2 {
                            let src_part_off = part * src_plane;
                            let dst_part_off = (side * 2 + part) * chunk_plane;
                            for dt in 0..valid_t {
                                let s0 = src_part_off + (local_t_lo + dt) * strip_out_w;
                                let d0 = dst_part_off + dt * freq_bins + strip.out_lo;
                                spec_buf[d0..d0 + strip_out_w]
                                    .copy_from_slice(&side_spec[s0..s0 + strip_out_w]);
                            }
                        }
                        if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_dr) {
                            p.tail_drain_us += crate::perf::elapsed_us(t0);
                        }
                    }
                } else {
                    let n_strips = self.meta.tail.strips.len();
                    let inputs_slice: &[(&str, &[f32])] = if n_strips <= STACK_IN_CAP {
                        for (i, (s, buf)) in self.meta.tail.strips.iter().zip(&self.strip_bufs).enumerate() {
                            stack_inputs[i] = (s.input.as_str(), buf.as_slice());
                        }
                        &stack_inputs[..n_strips]
                    } else {
                        heap_inputs.clear();
                        for (s, buf) in self.meta.tail.strips.iter().zip(&self.strip_bufs) {
                            heap_inputs.push((s.input.as_str(), buf.as_slice()));
                        }
                        heap_inputs.as_slice()
                    };
                    let t_npu = perf.as_ref().map(|_| std::time::Instant::now());
                    let written = runner.run_multi_into(
                        &self.meta.tail.subgraph,
                        inputs_slice,
                        &mut self.out_buf[..expected_tail_out],
                        cancel,
                    )?;
                    if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_npu) {
                        p.tail_n += 1;
                        p.tail_npu_us += crate::perf::elapsed_us(t0);
                    }
                    let side_spec = &self.out_buf[..written];
                    let t_ver = perf.as_ref().map(|_| std::time::Instant::now());
                    Self::verify_output(
                        &self.meta.tail.subgraph,
                        side_spec,
                        expected_tail_out,
                        preverified,
                    )?;
                    if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_ver) {
                        p.tail_ver_us += crate::perf::elapsed_us(t0);
                    }

                    let t_dr = perf.as_ref().map(|_| std::time::Instant::now());
                    for part in 0..2 {
                        let src_off = part * src_plane + local_t_lo * freq_bins;
                        let dst_off = (side * 2 + part) * chunk_plane;
                        spec_buf[dst_off..dst_off + chunk_plane]
                            .copy_from_slice(&side_spec[src_off..src_off + chunk_plane]);
                    }
                    if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_dr) {
                        p.tail_drain_us += crate::perf::elapsed_us(t0);
                    }
                }
            }

            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let prof_istft = perf.is_some();
            let mut cb_us = 0u64;
            let t_istft = prof_istft.then(std::time::Instant::now);
            let mut wrapped_cb = |pcm: &[f32]| {
                let t_cb = prof_istft.then(std::time::Instant::now);
                on_pcm_chunk(pcm);
                if let Some(t0) = t_cb {
                    cb_us += crate::perf::elapsed_us(t0);
                }
            };
            Self::submit_istft_job(
                Some(IstftJob {
                    spec: spec_buf,
                    valid_t,
                    is_final: is_tail_last,
                }),
                job_tx,
                pcm_rx,
                recycle_rx,
                inline_istft.as_deref_mut(),
                &mut self.spec_pool,
                &mut self.remaining_skip_samples,
                &mut self.emitted_samples,
                cancel,
                &mut wrapped_cb,
            )?;
            if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_istft) {
                let total_istft = crate::perf::elapsed_us(t0);
                p.cb_us += cb_us;
                p.istft_us += total_istft.saturating_sub(cb_us);
            }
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

    #[allow(clippy::too_many_arguments)]
    fn drain_front(
        &mut self,
        runner: &dyn NpuVocoderRunner,
        job_tx: Option<&mpsc::SyncSender<IstftJob>>,
        pcm_rx: Option<&mpsc::Receiver<Result<Vec<f32>, TtsError>>>,
        recycle_rx: Option<&mpsc::Receiver<Vec<f32>>>,
        mut inline_istft: Option<&mut StreamingStereoIstft>,
        cancel: &CancelToken,
        mut perf: Option<&mut crate::perf::NpuDecPushPerf>,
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
        let preverified = runner.outputs_preverified_finite();

        while !self.front_done && self.front_next_start < self.pre_valid_end {
            if !self.pre_done && self.front_next_start + front_f > self.pre_valid_end {
                break;
            }
            let is_front_last = self.pre_done && self.front_next_start + front_f >= self.pre_valid_end;
            let local_lat_lo = if self.front_next_start == self.base_lat { 0 } else { front_halo };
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
                let t_sl = perf.as_ref().map(|_| std::time::Instant::now());
                self.pre_ring[side].slice_to_nchw(
                    self.front_next_start,
                    front_f,
                    &mut self.front_in,
                )?;
                if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_sl) {
                    p.front_slice_us += crate::perf::elapsed_us(t0);
                }
                let t_npu = perf.as_ref().map(|_| std::time::Instant::now());
                let written = runner.run_multi_into(
                    &self.meta.front.subgraph,
                    &[(self.meta.front.input.as_str(), &self.front_in)],
                    &mut self.out_buf[..expected_front_out],
                    cancel,
                )?;
                if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_npu) {
                    p.front_n += 1;
                    p.front_npu_us += crate::perf::elapsed_us(t0);
                }
                let b4_out = &self.out_buf[..written];
                let t_ver = perf.as_ref().map(|_| std::time::Instant::now());
                Self::verify_output(
                    &self.meta.front.subgraph,
                    b4_out,
                    expected_front_out,
                    preverified,
                )?;
                if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_ver) {
                    p.front_ver_us += crate::perf::elapsed_us(t0);
                }
                let t_rg = perf.as_ref().map(|_| std::time::Instant::now());
                self.b4_ring[side].append_from_nchw(
                    b4_out,
                    b4_t,
                    local_lat_lo * scale,
                    local_lat_hi * scale,
                )?;
                if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_rg) {
                    p.front_ring_us += crate::perf::elapsed_us(t0);
                }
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
            self.drain_tail(
                runner,
                job_tx,
                pcm_rx,
                recycle_rx,
                inline_istft.as_deref_mut(),
                cancel,
                perf.as_deref_mut(),
                on_pcm_chunk,
            )?;
        }
        Ok(())
    }

    /// Push the monotonically growing finalized latent prefix `[0 .. avail)` and decode every
    /// newly ready tile across `dec_pre` -> `dec_front` -> `dec_tail` -> pipelined `StreamingStereoIstft`.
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
        if is_final && avail <= self.base_lat {
            return Err(invalid(
                "cannot finalize NPU audio decode: initial_skip_samples exceeds total audio",
            ));
        }
        let prof = crate::perf::enabled();
        let t_wall = prof.then(std::time::Instant::now);
        let mut push_perf = crate::perf::NpuDecPushPerf::default();
        self.push_count += 1;

        let pre_f = self.meta.pre.frames;
        let pre_halo = self.meta.pre.halo_frames;
        let pre_stride = self.meta.pre.stride_frames;
        let pre_c = self.meta.pre.output_shape[1];
        let pre_w = self.meta.pre.output_shape[3];
        let side_elems = pre_c * pre_f * pre_w;
        let expected_pre_out = ACE_CHANNELS * side_elems;
        let preverified = runner.outputs_preverified_finite();

        // Borrow `self.istft` inside a scoped consumer thread so `StreamingStereoIstft` runs in
        // parallel with V79 NPU while `on_pcm_chunk` executes strictly on the caller thread.
        // If OS thread spawning fails, run `StreamingStereoIstft` synchronously inline without panicking.
        let istft_cell = std::sync::Mutex::new(Some(std::mem::take(&mut self.istft)));
        let run_res = std::thread::scope(|scope| -> Result<(), TtsError> {
            let (job_tx, job_rx) = mpsc::sync_channel::<IstftJob>(ISTFT_JOB_QUEUE_CAP);
            let (pcm_tx, pcm_rx) = mpsc::sync_channel::<Result<Vec<f32>, TtsError>>(4);
            let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Vec<f32>>(SPEC_POOL_SLOTS);
            let worker_cancel = cancel.clone();
            let istft_cell_ref = &istft_cell;
            let worker_opt = std::thread::Builder::new().spawn_scoped(scope, move || {
                let Some(mut istft) = istft_cell_ref
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                else {
                    return;
                };
                while let Ok(job) = job_rx.recv() {
                    if worker_cancel.is_cancelled() {
                        let _ = pcm_tx.send(Err(TtsError::Cancelled));
                        break;
                    }
                    let mut send_failed = false;
                    let res = istft.push_stft_frames(
                        &job.spec,
                        job.valid_t,
                        job.is_final,
                        &mut |pcm| {
                            if send_failed {
                                return;
                            }
                            if worker_cancel.is_cancelled() {
                                send_failed = true;
                                return;
                            }
                            if pcm_tx.send(Ok(pcm.to_vec())).is_err() {
                                send_failed = true;
                            }
                        },
                    );
                    let _ = recycle_tx.try_send(job.spec);
                    if let Err(err) = res {
                        let _ = pcm_tx.send(Err(err));
                        break;
                    }
                    if send_failed {
                        break;
                    }
                }
                *istft_cell_ref.lock().unwrap_or_else(|e| e.into_inner()) = Some(istft);
            }).ok();

            let mut inline_istft = if worker_opt.is_none() {
                istft_cell.lock().unwrap_or_else(|e| e.into_inner()).take()
            } else {
                None
            };
            let mut job_tx = worker_opt.as_ref().map(|_| job_tx);
            let mut pcm_rx = worker_opt.as_ref().map(|_| pcm_rx);
            let recycle_rx_opt = worker_opt.as_ref().map(|_| &recycle_rx);
            let mut stage_res: Result<(), TtsError> = Ok(());

            while stage_res.is_ok() && !self.pre_done && self.pre_next_start < avail {
                if !is_final && self.pre_next_start + pre_f > avail {
                    break;
                }
                if cancel.is_cancelled() {
                    stage_res = Err(TtsError::Cancelled);
                    break;
                }
                let valid_in = (avail - self.pre_next_start).min(pre_f);
                let src_off = self.pre_next_start * LATENT_DIM;
                self.pre_in[..valid_in * LATENT_DIM].copy_from_slice(
                    &all_finalized_latents[src_off..src_off + valid_in * LATENT_DIM],
                );
                if valid_in < pre_f {
                    self.pre_in[valid_in * LATENT_DIM..].fill(0.0);
                }
                let t_npu = prof.then(std::time::Instant::now);
                let run_r = runner.run_multi_into(
                    &self.meta.pre.subgraph,
                    &[(self.meta.pre.input.as_str(), &self.pre_in)],
                    &mut self.out_buf[..expected_pre_out],
                    cancel,
                );
                if let Some(t0) = t_npu {
                    push_perf.pre_n += 1;
                    push_perf.pre_npu_us += crate::perf::elapsed_us(t0);
                }
                let written = match run_r {
                    Ok(n) => n,
                    Err(e) => {
                        stage_res = Err(e);
                        break;
                    }
                };
                let pre_out = &self.out_buf[..written];
                let t_ver = prof.then(std::time::Instant::now);
                let ver_r = Self::verify_output(
                    &self.meta.pre.subgraph,
                    pre_out,
                    expected_pre_out,
                    preverified,
                );
                if let Some(t0) = t_ver {
                    push_perf.pre_ver_us += crate::perf::elapsed_us(t0);
                }
                if let Err(e) = ver_r {
                    stage_res = Err(e);
                    break;
                }

                let is_pre_last = is_final && self.pre_next_start + pre_f >= avail;
                let local_lo = if self.pre_next_start == self.base_lat { 0 } else { pre_halo };
                let local_hi = if is_pre_last {
                    avail - self.pre_next_start
                } else {
                    pre_f - pre_halo
                };
                if local_hi <= local_lo {
                    stage_res = Err(invalid("NPU vocoder dec_pre produced empty valid span"));
                    break;
                }
                let t_rg = prof.then(std::time::Instant::now);
                for (side, ring) in self.pre_ring.iter_mut().enumerate().take(ACE_CHANNELS) {
                    let s_off = side * side_elems;
                    if let Err(e) = ring.append_from_nchw(
                        &pre_out[s_off..s_off + side_elems],
                        pre_f,
                        local_lo,
                        local_hi,
                    ) {
                        stage_res = Err(e);
                        break;
                    }
                }
                if let Some(t0) = t_rg {
                    push_perf.pre_ring_us += crate::perf::elapsed_us(t0);
                }
                if stage_res.is_err() {
                    break;
                }
                self.pre_valid_end = self.pre_next_start + local_hi;
                if is_pre_last {
                    self.pre_done = true;
                } else {
                    self.pre_next_start += pre_stride;
                }
                stage_res = self.drain_front(
                    runner,
                    job_tx.as_ref(),
                    pcm_rx.as_ref(),
                    recycle_rx_opt,
                    inline_istft.as_mut(),
                    cancel,
                    prof.then_some(&mut push_perf),
                    on_pcm_chunk,
                );
            }

            if stage_res.is_ok() && !self.front_done {
                stage_res = self.drain_front(
                    runner,
                    job_tx.as_ref(),
                    pcm_rx.as_ref(),
                    recycle_rx_opt,
                    inline_istft.as_mut(),
                    cancel,
                    prof.then_some(&mut push_perf),
                    on_pcm_chunk,
                );
            }
            if stage_res.is_ok() && !self.tail_done {
                stage_res = self.drain_tail(
                    runner,
                    job_tx.as_ref(),
                    pcm_rx.as_ref(),
                    recycle_rx_opt,
                    inline_istft.as_mut(),
                    cancel,
                    prof.then_some(&mut push_perf),
                    on_pcm_chunk,
                );
            }

            // Close `job_tx` so the worker exits after flushing queued chunks.
            drop(job_tx.take());
            if stage_res.is_ok() {
                if let Some(rx) = pcm_rx.as_ref() {
                    let t_drain = prof.then(std::time::Instant::now);
                    let mut drain_cb_us = 0u64;
                    let mut wrapped_cb = |pcm: &[f32]| {
                        let t_cb = prof.then(std::time::Instant::now);
                        on_pcm_chunk(pcm);
                        if let Some(t0) = t_cb {
                            drain_cb_us += crate::perf::elapsed_us(t0);
                        }
                    };
                    while let Ok(item) = rx.recv() {
                        if let Err(e) = Self::emit_pcm_chunk(
                            &mut self.remaining_skip_samples,
                            &mut self.emitted_samples,
                            cancel,
                            item,
                            &mut wrapped_cb,
                        ) {
                            stage_res = Err(e);
                            break;
                        }
                    }
                    if let Some(t0) = t_drain {
                        let tot = crate::perf::elapsed_us(t0);
                        push_perf.cb_us += drain_cb_us;
                        push_perf.istft_us += tot.saturating_sub(drain_cb_us);
                    }
                }
            }
            if stage_res.is_ok() && cancel.is_cancelled() {
                stage_res = Err(TtsError::Cancelled);
            }
            // Drop `pcm_rx` before joining so a stalled worker `pcm_tx.send` always unblocks.
            drop(pcm_rx.take());
            if let Some(worker) = worker_opt {
                let join_res = worker.join();
                Self::drain_recycled_specs(&recycle_rx, &mut self.spec_pool);
                if join_res.is_err() && stage_res.is_ok() {
                    return Err(TtsError::Internal("iSTFT worker thread panicked".into()));
                }
            } else if let Some(istft) = inline_istft {
                *istft_cell.lock().unwrap_or_else(|e| e.into_inner()) = Some(istft);
            }
            stage_res
        });
        if let Some(istft) = istft_cell.into_inner().unwrap_or_else(|e| e.into_inner()) {
            self.istft = istft;
        }
        run_res?;

        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if let Some(t0) = t_wall {
            push_perf.wall_us = crate::perf::elapsed_us(t0);
            self.cum_perf.add_from(&push_perf);
            let seg_id = self.seg_id;
            let push = self.push_count;
            let fin = u8::from(is_final);
            crate::perf::emit(|| {
                format!(
                    "ev=npu_dec_push t_ms={} seg={seg_id} push={push} final={fin} avail={avail} {}",
                    crate::perf::mono_ms(),
                    push_perf.fmt_kv(),
                )
            });
        }
        if is_final {
            if !self.pre_done || !self.front_done || !self.tail_done {
                return Err(invalid("NPU vocoder failed to complete all tiled stages on final push"));
            }
            if prof {
                let seg_id = self.seg_id;
                let cum = self.cum_perf;
                crate::perf::emit(|| {
                    format!(
                        "ev=npu_dec_sum t_ms={} seg={seg_id} {}",
                        crate::perf::mono_ms(),
                        cum.fmt_kv(),
                    )
                });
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
                micro_kernel: None,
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
        let mut ring = RingCTW::new(c_dim, w);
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
        let mut bounded = RingCTW::new_bounded(c_dim, w, 2);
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
                micro_kernel: None,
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

    #[test]
    fn npu_vocoder_skip_decode_skips_prefix_tiles_and_matches_full_decode() {
        use std::sync::atomic::Ordering;
        // Exact ace-v5 tile/halo/stride geometry (pre=128/2/124, front=64/5/54, tail=64/9/46,
        // stft_scale=4) with compact channel/width dimensions so skip-decode triggers cleanly
        // at both 64f and 128f on a 200f song.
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
                output_shape: [2, 2, 128, 4],
                frames: 128,
                halo_frames: 2,
                stride_frames: 124,
            },
            front: NpuDecoderFrontMeta {
                subgraph: "dec_front".into(),
                input: "side_in".into(),
                output: "b4_out".into(),
                input_shape: [1, 2, 64, 4],
                output_shape: [1, 2, 256, 8],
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
                b4_freq_bins: 8,
                strips: vec![
                    NpuDecoderStripMeta { input: "x_0".into(), b4_lo: 0, b4_hi: 5, out_lo: 0, out_hi: 1024 },
                    NpuDecoderStripMeta { input: "x_1".into(), b4_lo: 3, b4_hi: 8, out_lo: 1024, out_hi: 2048 },
                ],
                micro_kernel: None,
            },
        };
        let total_lat = 200usize;
        let latents: Vec<f32> = (0..total_lat * LATENT_DIM)
            .map(|i| (i as f32 * 0.07).sin() * 0.35)
            .collect();
        let samples_per_lat = ACE_SAMPLES_PER_LATENT * ACE_CHANNELS;

        let full_runner = SynthConvRunner::new(meta.clone());
        let mut full_dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
        let mut full_pcm = Vec::new();
        full_dec
            .push_finalized_latents(&full_runner, &latents, true, &CancelToken::new(), &mut |c| {
                full_pcm.extend_from_slice(c)
            })
            .unwrap();
        let full_pre = full_runner.pre_calls.load(Ordering::Relaxed);
        let full_front = full_runner.front_calls.load(Ordering::Relaxed);
        let full_tail = full_runner.tail_calls.load(Ordering::Relaxed);

        for skip_frames in [64usize, 128usize] {
            let skip_samples = skip_frames * samples_per_lat;
            let skip_runner = SynthConvRunner::new(meta.clone());
            // Exercise set_initial_skip_samples after new(meta, 0) (streaming path).
            let mut dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
            dec.set_initial_skip_samples(skip_samples);
            assert!(dec.base_lat > 0, "expected skip-decode base_lat > 0 for skip={skip_frames}");
            let mut pcm = Vec::new();
            dec.push_finalized_latents(&skip_runner, &latents, true, &CancelToken::new(), &mut |c| {
                pcm.extend_from_slice(c)
            })
            .unwrap();

            assert_eq!(pcm.len(), full_pcm.len() - skip_samples, "skip={skip_frames}");
            assert_eq!(dec.emitted_samples(), pcm.len(), "skip={skip_frames}");
            let max_err = pcm
                .iter()
                .zip(&full_pcm[skip_samples..])
                .map(|(a, b)| (*a - *b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "skip={skip_frames} max_err={max_err}");

            let sp = skip_runner.pre_calls.load(Ordering::Relaxed);
            let sf = skip_runner.front_calls.load(Ordering::Relaxed);
            let st = skip_runner.tail_calls.load(Ordering::Relaxed);
            assert!(
                sp < full_pre || sf < full_front || st < full_tail,
                "skip={skip_frames} expected fewer calls: ({sp},{sf},{st}) vs full ({full_pre},{full_front},{full_tail})"
            );
            assert!(sf < full_front && st < full_tail, "skip={skip_frames}: front {sf} vs {full_front}, tail {st} vs {full_tail}");
        }

        // Exact skip == total audio emits 0 samples; skip beyond base_lat fails cleanly on finalization.
        let eq_runner = SynthConvRunner::new(meta.clone());
        let mut dec_eq =
            NpuAceDecoder::new_with_structural_validation(meta.clone(), total_lat * samples_per_lat)
                .unwrap();
        let mut eq_pcm = Vec::new();
        dec_eq
            .push_finalized_latents(&eq_runner, &latents, true, &CancelToken::new(), &mut |c| {
                eq_pcm.extend_from_slice(c)
            })
            .unwrap();
        assert_eq!(eq_pcm.len(), 0);
        assert_eq!(dec_eq.emitted_samples(), 0);

        let err_runner = SynthConvRunner::new(meta.clone());
        let mut dec_over = NpuAceDecoder::new_with_structural_validation(
            meta,
            (total_lat + 20) * samples_per_lat,
        )
        .unwrap();
        assert!(dec_over.base_lat >= total_lat);
        assert!(dec_over
            .push_finalized_latents(&err_runner, &latents, true, &CancelToken::new(), &mut |_| {})
            .is_err());
    }

    #[test]
    fn ring_ctw_parallel_multi_strip_and_preverified_output_contract() {
        // Exercise parallel branch (C=64 >= RING_PAR_MIN_CHANNELS) across wrap boundary + partial pad.
        let (c_dim, w, tile_t) = (64usize, 16usize, 8usize);
        let mk_nchw = |start_t: usize, n_t: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; c_dim * n_t * w];
            for c in 0..c_dim {
                for t in 0..n_t {
                    for x in 0..w {
                        v[(c * n_t + t) * w + x] = ((c * 1000) + (start_t + t) * 20 + x) as f32;
                    }
                }
            }
            v
        };
        let mut ring = RingCTW::new_bounded(c_dim, w, 10);
        ring.append_from_nchw(&mk_nchw(0, 8), 8, 0, 8).unwrap();
        ring.trim_before(5);
        ring.append_from_nchw(&mk_nchw(8, 5), 5, 0, 5).unwrap(); // wraps across physical slot 0

        let strips = vec![
            NpuDecoderStripMeta { input: "s0".into(), b4_lo: 0, b4_hi: 6, out_lo: 0, out_hi: 1 },
            NpuDecoderStripMeta { input: "s1".into(), b4_lo: 3, b4_hi: 11, out_lo: 1, out_hi: 2 },
            NpuDecoderStripMeta { input: "s2".into(), b4_lo: 9, b4_hi: 16, out_lo: 2, out_hi: 3 },
        ];
        let mut bufs: Vec<Vec<f32>> = strips
            .iter()
            .map(|s| vec![f32::NAN; c_dim * tile_t * (s.b4_hi - s.b4_lo)])
            .collect();
        // Start at 7, 6 valid frames [7..13), 2 padded frames [6..8).
        ring.slice_all_strips_to_nchw(7, tile_t, &strips, &mut bufs).unwrap();
        for (strip, buf) in strips.iter().zip(&bufs) {
            let sw = strip.b4_hi - strip.b4_lo;
            for c in 0..c_dim {
                for dt in 0..tile_t {
                    for dx in 0..sw {
                        let got = buf[(c * tile_t + dt) * sw + dx];
                        if dt < 6 {
                            let exp = (c * 1000 + (7 + dt) * 20 + strip.b4_lo + dx) as f32;
                            assert_eq!(got, exp);
                        } else {
                            assert_eq!(got, 0.0);
                        }
                    }
                }
            }
        }

        // Preverified outputs skip scalar finiteness scan while still rejecting length mismatch.
        assert!(NpuAceDecoder::verify_output("ok", &[f32::NAN; 4], 4, true).is_ok());
        assert!(NpuAceDecoder::verify_output("bad_len", &[0.0; 3], 4, true).is_err());
        assert!(NpuAceDecoder::verify_output("bad_nan", &[f32::NAN; 4], 4, false).is_err());
    }

    #[test]
    fn npu_vocoder_cancel_during_final_istft_callback_and_exact_spec_pool_accounting() {
        let meta = synth_meta();
        let runner = SynthConvRunner::new(meta.clone());
        let total_lat = 4usize;
        let latents = vec![0.1f32; total_lat * LATENT_DIM];

        // Exact pool bound: 1 worker + ISTFT_JOB_QUEUE_CAP + 1 producer = 4 slots.
        assert_eq!(SPEC_POOL_SLOTS, ISTFT_JOB_QUEUE_CAP + 2);
        let mut dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
        assert_eq!(dec.spec_pool.len(), SPEC_POOL_SLOTS);

        // Cancel strictly inside the final `on_pcm_chunk` callback (4f emits a single final chunk).
        let tok = CancelToken::new();
        let mut calls = 0usize;
        let err = dec
            .push_finalized_latents(&runner, &latents, true, &tok, &mut |_| {
                calls += 1;
                tok.cancel();
            })
            .unwrap_err();
        assert!(matches!(err, TtsError::Cancelled));
        assert_eq!(calls, 1);
        assert!(!dec.finished, "decoder must not mark finished after final-chunk cancellation");

        // Verify inline fallback path (used if OS thread spawning fails) returns identical PCM
        // and honors cancellation inside `on_pcm_chunk`.
        let mut inline_istft = StreamingStereoIstft::new();
        let mut inline_pool = vec![Vec::new()];
        let mut skip = 0usize;
        let mut emitted = 0usize;
        let spec = vec![0.0f32; ACE_CHANNELS * 2 * 4 * 2048];
        let inline_tok = CancelToken::new();
        let mut inline_calls = 0usize;
        let inline_err = NpuAceDecoder::submit_istft_job(
            Some(IstftJob {
                spec,
                valid_t: 4,
                is_final: true,
            }),
            None,
            None,
            None,
            Some(&mut inline_istft),
            &mut inline_pool,
            &mut skip,
            &mut emitted,
            &inline_tok,
            &mut |_| {
                inline_calls += 1;
                inline_tok.cancel();
            },
        )
        .unwrap_err();
        assert!(matches!(inline_err, TtsError::Cancelled));
        assert_eq!(inline_calls, 1);
    }

    #[test]
    fn micro_kernel_npu_vocoder_streaming_parity_skip_cancel_and_perf_hint_restore() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use voice_runtime::PerfHint;

        let snake_rows = 2usize;
        let snake_cols = 4usize;
        let snake_table: Vec<f32> = (0..(snake_rows * 2 * snake_cols))
            .map(|i| 0.5 + (i as f32) * 0.1)
            .collect();
        let mut raw = Vec::with_capacity(snake_table.len() * 4);
        for &v in &snake_table {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut snake_b64 = String::new();
        for ch in raw.chunks(3) {
            let (a, b, c) = (ch[0] as usize, *ch.get(1).unwrap_or(&0) as usize, *ch.get(2).unwrap_or(&0) as usize);
            snake_b64.push(TBL[a >> 2] as char);
            snake_b64.push(TBL[((a & 3) << 4) | (b >> 4)] as char);
            snake_b64.push(if ch.len() > 1 { TBL[((b & 15) << 2) | (c >> 6)] as char } else { '=' });
            snake_b64.push(if ch.len() > 2 { TBL[c & 63] as char } else { '=' });
        }

        // 4 strips covering freq_bins=2048 with strip_out_w=512 (lo, mid0, mid1, hi).
        let meta = NpuDecoderMeta {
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
                subgraph: "dec_tail_mid".into(),
                output: "spectrum".into(),
                output_shape: [1, 2, 20, 512],
                stft_frames: 20,
                halo_stft: 2,
                stride_stft: 16,
                num_strips: 4,
                b4_freq_bins: 8,
                strips: vec![
                    NpuDecoderStripMeta { input: "x".into(), b4_lo: 0, b4_hi: 2, out_lo: 0, out_hi: 512 },
                    NpuDecoderStripMeta { input: "x".into(), b4_lo: 2, b4_hi: 4, out_lo: 512, out_hi: 1024 },
                    NpuDecoderStripMeta { input: "x".into(), b4_lo: 4, b4_hi: 6, out_lo: 1024, out_hi: 1536 },
                    NpuDecoderStripMeta { input: "x".into(), b4_lo: 6, b4_hi: 8, out_lo: 1536, out_hi: 2048 },
                ],
                micro_kernel: Some(crate::config::NpuDecoderMicroKernelMeta {
                    lo_subgraph: "dec_tail_lo".into(),
                    mid_subgraph: "dec_tail_mid".into(),
                    hi_subgraph: "dec_tail_hi".into(),
                    x_input: "x".into(),
                    snake_table_shape: [2, 2, 4],
                    snake_inputs: vec![
                        crate::config::NpuDecoderSnakeInputMeta { name: "a".into(), row: 0, offset: 0, len: 2 },
                        crate::config::NpuDecoderSnakeInputMeta { name: "b".into(), row: 1, offset: 2, len: 2 },
                    ],
                    mid_snake_f32_le_b64: snake_b64,
                }),
            },
        };

        struct MicroRunner {
            snake_table: Vec<f32>,
            tail_calls: AtomicUsize,
            tail_perfs: std::sync::Mutex<Vec<(String, PerfHint)>>,
            cur_perf: std::sync::Mutex<PerfHint>,
            cancel_on_strip: Option<(usize, CancelToken)>,
            nan_on_mid: bool,
        }
        impl MicroRunner {
            fn monolithic_spec(&self, latents: &[f32]) -> Vec<f32> {
                let n_lat = latents.len() / LATENT_DIM;
                let total_stft = n_lat * 4;
                let mut spec = vec![0.0f32; 2 * 2 * total_stft * 2048];
                for side in 0..2 {
                    let s_sign = if side == 0 { 1.0f32 } else { -0.7f32 };
                    for k in 0..4 {
                        let scale_k = match k {
                            0 => 1.0f32,
                            3 => 1.3f32,
                            _ => {
                                let r = k - 1;
                                let a0 = self.snake_table[(r * 2) * 4];
                                let b0 = self.snake_table[(r * 2 + 1) * 4 + 2];
                                a0 + b0
                            }
                        };
                        let out_lo = k * 512;
                        for part in 0..2 {
                            for ts in 0..total_stft {
                                let t_lat = ts / 4;
                                let val = latents[t_lat * LATENT_DIM + k] * s_sign * scale_k * (if part == 0 { 0.5 } else { -0.25 });
                                for f in 0..8 {
                                    spec[((side * 2 + part) * total_stft + ts) * 2048 + out_lo + f] = val;
                                }
                            }
                        }
                    }
                }
                spec
            }
        }
        impl NpuVocoderRunner for MicroRunner {
            fn set_perf_hint(&self, hint: PerfHint) {
                *self.cur_perf.lock().unwrap() = hint;
            }
            fn run_multi(&self, id: &str, inputs: &[(&str, &[f32])], _cancel: &CancelToken) -> Result<Vec<f32>, TtsError> {
                if id == "dec_pre" {
                    let lat = inputs[0].1;
                    let mut out = vec![0.0f32; 2 * 2 * 16 * 4];
                    for side in 0..2 {
                        let s_sign = if side == 0 { 1.0f32 } else { -0.7f32 };
                        for t in 0..16 {
                            for w in 0..4 {
                                out[((side * 2) * 16 + t) * 4 + w] = lat[t * LATENT_DIM + w] * s_sign;
                            }
                        }
                    }
                    Ok(out)
                } else if id == "dec_front" {
                    let x = inputs[0].1;
                    let mut out = vec![0.0f32; 2 * 32 * 8];
                    for t in 0..8 {
                        for s in 0..4 {
                            for w in 0..8 {
                                let c = w / 2;
                                out[(t * 4 + s) * 8 + w] = x[t * 4 + c];
                            }
                        }
                    }
                    Ok(out)
                } else {
                    let call_idx = self.tail_calls.fetch_add(1, Ordering::Relaxed);
                    self.tail_perfs.lock().unwrap().push((id.to_string(), *self.cur_perf.lock().unwrap()));
                    if let Some((target_idx, ref tok)) = self.cancel_on_strip {
                        if call_idx == target_idx {
                            tok.cancel();
                        }
                    }
                    if self.nan_on_mid && id == "dec_tail_mid" {
                        return Ok(vec![f32::NAN; 2 * 20 * 512]);
                    }
                    let x = inputs.iter().find(|(n, _)| *n == "x").unwrap().1;
                    let scale_k = match id {
                        "dec_tail_lo" => { assert_eq!(inputs.len(), 1); 1.0f32 }
                        "dec_tail_hi" => { assert_eq!(inputs.len(), 1); 1.3f32 }
                        "dec_tail_mid" => {
                            assert_eq!(inputs.len(), 3);
                            let a = inputs.iter().find(|(n, _)| *n == "a").unwrap().1;
                            let b = inputs.iter().find(|(n, _)| *n == "b").unwrap().1;
                            assert_eq!((a.len(), b.len()), (2, 2));
                            a[0] + b[0]
                        }
                        _ => panic!("unexpected {id}"),
                    };
                    let mut out = vec![0.0f32; 2 * 20 * 512];
                    for part in 0..2 {
                        let p_scale = if part == 0 { 0.5 } else { -0.25 };
                        for ts in 0..20 {
                            let v = x[ts * 2] * scale_k * p_scale;
                            for f in 0..8 {
                                out[(part * 20 + ts) * 512 + f] = v;
                            }
                        }
                    }
                    Ok(out)
                }
            }
        }

        let total_lat = 40usize;
        let latents: Vec<f32> = (0..total_lat * LATENT_DIM)
            .map(|i| ((i as f32 * 0.11).sin()) * 0.4)
            .collect();
        let runner = MicroRunner {
            snake_table: snake_table.clone(),
            tail_calls: 0.into(),
            tail_perfs: std::sync::Mutex::new(Vec::new()),
            cur_perf: std::sync::Mutex::new(PerfHint::Balanced),
            cancel_on_strip: None,
            nan_on_mid: false,
        };
        let mono_spec = runner.monolithic_spec(&latents);
        let mut mono_istft = StreamingStereoIstft::new();
        let mut mono_pcm = Vec::new();
        mono_istft
            .push_stft_frames(&mono_spec, total_lat * 4, true, &mut |c| mono_pcm.extend_from_slice(c))
            .unwrap();

        // Streaming parity + Burst tail perf switching & Balanced restore.
        let mut dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
        dec.set_stage_perf_hints(PerfHint::Balanced, PerfHint::Burst);
        let mut got_pcm = Vec::new();
        let cancel = CancelToken::new();
        for end in [16usize, 32, total_lat] {
            dec.push_finalized_latents(&runner, &latents[..end * LATENT_DIM], end == total_lat, &cancel, &mut |c| got_pcm.extend_from_slice(c))
                .unwrap();
        }
        assert_eq!(got_pcm.len(), mono_pcm.len());
        let max_err = got_pcm.iter().zip(&mono_pcm).map(|(a, b)| (*a - *b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "micro-kernel max_err={max_err}");
        assert_eq!(*runner.cur_perf.lock().unwrap(), PerfHint::Balanced);
        assert!(runner.tail_perfs.lock().unwrap().iter().all(|(_, p)| *p == PerfHint::Burst));
        assert!(runner.tail_perfs.lock().unwrap().iter().any(|(id, _)| id == "dec_tail_lo"));
        assert!(runner.tail_perfs.lock().unwrap().iter().any(|(id, _)| id == "dec_tail_mid"));
        assert!(runner.tail_perfs.lock().unwrap().iter().any(|(id, _)| id == "dec_tail_hi"));

        // Thermal step-down keeps tail at Balanced.
        let bal_runner = MicroRunner {
            snake_table: snake_table.clone(), tail_calls: 0.into(),
            tail_perfs: std::sync::Mutex::new(Vec::new()),
            cur_perf: std::sync::Mutex::new(PerfHint::Balanced), cancel_on_strip: None, nan_on_mid: false,
        };
        let mut bal_dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
        bal_dec.set_stage_perf_hints(PerfHint::Balanced, PerfHint::Balanced);
        bal_dec.push_finalized_latents(&bal_runner, &latents, true, &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(bal_runner.tail_perfs.lock().unwrap().iter().all(|(_, p)| *p == PerfHint::Balanced));

        // Rolling skip emits exact suffix.
        let skip_samples = 12 * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS;
        let skip_runner = MicroRunner {
            snake_table: snake_table.clone(), tail_calls: 0.into(),
            tail_perfs: std::sync::Mutex::new(Vec::new()),
            cur_perf: std::sync::Mutex::new(PerfHint::Balanced), cancel_on_strip: None, nan_on_mid: false,
        };
        let mut skip_dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), skip_samples).unwrap();
        let mut skip_pcm = Vec::new();
        skip_dec.push_finalized_latents(&skip_runner, &latents, true, &CancelToken::new(), &mut |c| skip_pcm.extend_from_slice(c)).unwrap();
        assert_eq!(skip_pcm.len(), mono_pcm.len() - skip_samples);
        let skip_err = skip_pcm.iter().zip(&mono_pcm[skip_samples..]).map(|(a, b)| (*a - *b).abs()).fold(0.0f32, f32::max);
        assert!(skip_err < 1e-5, "micro-kernel skip max_err={skip_err}");

        // Cancel mid-strip stops promptly AND restores front_perf via RAII guard.
        let tok = CancelToken::new();
        let c_runner = MicroRunner {
            snake_table: snake_table.clone(), tail_calls: 0.into(),
            tail_perfs: std::sync::Mutex::new(Vec::new()),
            cur_perf: std::sync::Mutex::new(PerfHint::Balanced), cancel_on_strip: Some((1, tok.clone())), nan_on_mid: false,
        };
        let mut c_dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
        c_dec.set_stage_perf_hints(PerfHint::Balanced, PerfHint::Burst);
        let err = c_dec.push_finalized_latents(&c_runner, &latents, true, &tok, &mut |_| {}).unwrap_err();
        assert!(matches!(err, TtsError::Cancelled));
        assert_eq!(*c_runner.cur_perf.lock().unwrap(), PerfHint::Balanced);
        assert_eq!(c_runner.tail_calls.load(Ordering::Relaxed), 2);

        // Non-finite mid output fails closed AND restores front_perf via RAII guard.
        let nan_runner = MicroRunner {
            snake_table, tail_calls: 0.into(),
            tail_perfs: std::sync::Mutex::new(Vec::new()),
            cur_perf: std::sync::Mutex::new(PerfHint::Balanced), cancel_on_strip: None, nan_on_mid: true,
        };
        let mut nan_dec = NpuAceDecoder::new_with_structural_validation(meta, 0).unwrap();
        nan_dec.set_stage_perf_hints(PerfHint::Balanced, PerfHint::Burst);
        assert!(nan_dec.push_finalized_latents(&nan_runner, &latents, true, &CancelToken::new(), &mut |_| {}).is_err());
        assert_eq!(*nan_runner.cur_perf.lock().unwrap(), PerfHint::Balanced);
    }
}
