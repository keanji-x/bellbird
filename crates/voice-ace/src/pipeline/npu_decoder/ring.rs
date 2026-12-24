//! Channel-major circular halo ring buffer (`[C, cap_t, W]`) backing streaming
//! `dec_pre` -> `dec_front` -> `dec_tail` tiles.

use voice_contract::TtsError;
use crate::{config::NpuDecoderStripMeta, invalid};

/// Circular channel-major `[C, cap_t, W]` sliding ring buffer holding contiguous unconsumed
/// frames starting at global frame index `base_t` and physical slot `head_slot`.
///
/// Channel-major storage matches NCHW layout directly, turning `append_from_nchw` and
/// `slice_to_nchw` into large contiguous per-channel copies (no double transpose, no `drain`).
pub(super) struct RingCTW {
    channels: usize,
    width: usize,
    pub(super) base_t: usize,
    pub(super) head_slot: usize,
    cap_t: usize,
    pub(super) len_t: usize,
    max_cap_t: Option<usize>,
    data: Vec<f32>,
}

const RING_PAR_MIN_CHANNELS: usize = 64;
const RING_PAR_MAX_THREADS: usize = 4;

impl RingCTW {
    #[cfg(test)]
    pub(super) fn new(channels: usize, width: usize) -> Self {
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
    pub(super) fn new_bounded(channels: usize, width: usize, max_cap_t: usize) -> Self {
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
    pub(super) fn cap_frames(&self) -> usize {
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
    pub(super) fn append_from_nchw(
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
    pub(super) fn slice_to_nchw(&self, start_t: usize, tile_t: usize, dst: &mut [f32]) -> Result<(), TtsError> {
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
    pub(super) fn slice_all_strips_to_nchw(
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
    pub(super) fn slice_strip_to_nchw(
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
    pub(super) fn trim_before(&mut self, keep_from_t: usize) {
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

    pub(super) fn clear(&mut self) {
        self.head_slot = 0;
        self.len_t = 0;
        self.cap_t = 0;
        self.data = Vec::new();
    }
}
