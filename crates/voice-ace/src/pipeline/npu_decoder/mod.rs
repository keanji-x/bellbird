//! Halo-tiled V79 NPU FP16 vocoder (`dec_pre` -> `dec_front` -> `dec_tail`) with continuous
//! streaming 48 kHz stereo iSTFT. Zero GPU / Vulkan dependencies.

mod istft_pipe;
mod ring;
mod runner;
mod v5_tail;
mod v6_micro_kernel;

use std::sync::mpsc;
use voice_contract::{CancelToken, TtsError};
use crate::{
    audio::{StreamingStereoIstft, ACE_CHANNELS, ACE_SAMPLES_PER_LATENT},
    config::{NpuDecoderMeta, LATENT_DIM},
    invalid,
};
use istft_pipe::{IstftJob, ISTFT_JOB_QUEUE_CAP, SPEC_POOL_SLOTS};
use ring::RingCTW;
use runner::NpuVocoderRunner;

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
                if is_micro {
                    self.run_v6_micro_kernel_tail_tile(
                        runner,
                        side,
                        local_t_lo,
                        valid_t,
                        src_plane,
                        chunk_plane,
                        freq_bins,
                        strip_out_w,
                        expected_tail_out,
                        preverified,
                        cancel,
                        perf.as_deref_mut(),
                        &mut spec_buf,
                    )?;
                } else {
                    self.run_v5_monolithic_tail_tile(
                        runner,
                        side,
                        local_t_lo,
                        src_plane,
                        chunk_plane,
                        freq_bins,
                        expected_tail_out,
                        preverified,
                        cancel,
                        perf.as_deref_mut(),
                        &mut spec_buf,
                    )?;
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
mod tests;
