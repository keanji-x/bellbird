//! 48 kHz stereo iSTFT, sliding-window latent decoder with raised-cosine crossfade, and WAV writer.

use std::{f64::consts::{PI, TAU}, io::Write, path::Path, sync::Arc};
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use voice_contract::{CancelToken, TtsError};
use crate::{config::LATENT_DIM, invalid};

pub const ACE_SAMPLE_RATE: u32 = 48_000;
pub const ACE_CHANNELS: usize = 2;
pub const ACE_STFT_N: usize = 4096;
pub const ACE_STFT_BINS: usize = 2048;
pub const ACE_STFT_HOP: usize = 480;
pub const ACE_STFT_STEPS: usize = 512;
pub const ACE_STFT_STEPS_256: usize = 1024;
pub const ACE_SAMPLES_PER_LATENT: usize = 1920;
pub const DECODER_CHUNK_FRAMES: usize = 128;
pub const DECODER_STRIDE_FRAMES: usize = 96;
pub const DECODER_CHUNK_FRAMES_256: usize = 256;
pub const DECODER_STRIDE_FRAMES_256: usize = 224;
pub const DECODER_OVERLAP_FRAMES: usize = 32;
pub const DECODER_HALO_FRAMES: usize = 8;
pub const DECODER_BLEND_FRAMES: usize = 16;
pub const DECODER_SPEC_FLOATS: usize = ACE_CHANNELS * 2 * ACE_STFT_STEPS * ACE_STFT_BINS;
pub const DECODER_SPEC_FLOATS_256: usize = ACE_CHANNELS * 2 * ACE_STFT_STEPS_256 * ACE_STFT_BINS;
pub const DECODER_CHUNK_FRAMES_PCM: usize = ACE_STFT_STEPS * ACE_STFT_HOP;
pub const DECODER_CHUNK_FRAMES_PCM_256: usize = ACE_STFT_STEPS_256 * ACE_STFT_HOP;
pub const DECODER_CHUNK_INTERLEAVED_FLOATS: usize = DECODER_CHUNK_FRAMES_PCM * ACE_CHANNELS;
pub const DECODER_CHUNK_INTERLEAVED_FLOATS_256: usize = DECODER_CHUNK_FRAMES_PCM_256 * ACE_CHANNELS;
const CENTER_CROP_OFFSET: usize = ACE_STFT_N / 2;
const SAMPLES_PER_LATENT_F32: usize = ACE_SAMPLES_PER_LATENT * ACE_CHANNELS;

/// Trait implemented by an ACE latent-to-STFT decoder (`libvk_ace_decoder.so` or mock).
pub trait LatentDecoder: Send + Sync {
    /// Decode `[128, 128]` f32 latents into `[2, 2, 512, 2048]` stereo complex STFT spectrum.
    fn decode_128(&self, latents_128x128: &[f32], spectrum_out: &mut [f32]) -> Result<(), TtsError>;

    /// Returns `true` when this decoder natively supports 256-frame (`stride=224`) decoding.
    fn supports_256(&self) -> bool {
        false
    }

    /// Decode `[256, 128]` f32 latents into `[2, 2, 1024, 2048]` stereo complex STFT spectrum.
    fn decode_256(&self, _latents_256x128: &[f32], _spectrum_out: &mut [f32]) -> Result<(), TtsError> {
        Err(invalid("256-frame latent decoding is not supported by this decoder"))
    }
}

/// Center-cropped 48 kHz stereo iSTFT matching upstream `synthesis.h` (`N=4096, hop=480`, Hann).
pub struct StereoIstft {
    stft_steps: usize,
    half_fft: Arc<dyn Fft<f32>>,
    twiddles: Vec<Complex<f32>>,
    window: Vec<f32>,
    inv_n_norm: Vec<f32>,
}

impl Default for StereoIstft { fn default() -> Self { Self::new() } }

impl StereoIstft {
    pub fn new() -> Self {
        Self::new_with_steps(ACE_STFT_STEPS)
    }

    pub fn new_256() -> Self {
        Self::new_with_steps(ACE_STFT_STEPS_256)
    }

    fn new_with_steps(stft_steps: usize) -> Self {
        let half = ACE_STFT_N / 2;
        let ola_len = (stft_steps - 1) * ACE_STFT_HOP + ACE_STFT_N;
        let chunk_frames_pcm = stft_steps * ACE_STFT_HOP;
        let twiddles = (0..half).map(|k| {
            let (s, c) = (TAU * (k as f64) / (ACE_STFT_N as f64)).sin_cos();
            Complex::new(-s as f32, c as f32) // i * exp(+i * 2*pi*k / N)
        }).collect();
        let window: Vec<f32> = (0..ACE_STFT_N)
            .map(|i| (0.5 - 0.5 * (TAU * (i as f64) / (ACE_STFT_N as f64)).cos()) as f32).collect();
        let mut norm = vec![0.0f64; ola_len];
        for t in 0..stft_steps {
            for (i, &w) in window.iter().enumerate() { norm[t * ACE_STFT_HOP + i] += (w as f64) * (w as f64); }
        }
        let inv_n_norm = (0..chunk_frames_pcm)
            .map(|s| (1.0 / ((ACE_STFT_N as f64) * norm[s + CENTER_CROP_OFFSET])) as f32).collect();
        Self { stft_steps, half_fft: FftPlanner::new().plan_fft_inverse(half), twiddles, window, inv_n_norm }
    }

    pub fn stft_steps(&self) -> usize {
        self.stft_steps
    }

    fn half_ifft_frame(
        half_fft: &dyn Fft<f32>,
        twiddles: &[Complex<f32>],
        re_row: &[f32],
        im_row: &[f32],
        bins: &mut [Complex<f32>],
        z: &mut [Complex<f32>],
        scratch: &mut [Complex<f32>],
    ) {
        let half = ACE_STFT_N / 2;
        for k in 0..ACE_STFT_BINS { bins[k] = Complex::new(re_row[k], im_row[k]); }
        bins[0].im = 0.0;
        bins[half] = Complex::new(0.0, 0.0);
        for k in 0..half {
            let (xk, xm_conj) = (bins[k], bins[half - k].conj());
            z[k] = (xk + xm_conj) + twiddles[k] * (xk - xm_conj);
        }
        half_fft.process_with_scratch(z, scratch);
    }

    /// Invert `[2, 2, stft_steps, 2048]` complex STFT into interleaved stereo `[L0, R0, ...]`.
    pub fn decode_into(&self, spectrum: &[f32], out_interleaved: &mut [f32]) -> Result<(), TtsError> {
        let expected_spec = ACE_CHANNELS * 2 * self.stft_steps * ACE_STFT_BINS;
        let chunk_frames_pcm = self.stft_steps * ACE_STFT_HOP;
        let expected_out = chunk_frames_pcm * ACE_CHANNELS;
        if spectrum.len() != expected_spec || out_interleaved.len() != expected_out {
            return Err(invalid("StereoIstft spectrum/output length mismatch"));
        }
        if spectrum.iter().any(|v| !v.is_finite()) { return Err(invalid("non-finite value in STFT spectrum")); }
        let half = ACE_STFT_N / 2;
        let plane = self.stft_steps * ACE_STFT_BINS;
        let ola_len = (self.stft_steps - 1) * ACE_STFT_HOP + ACE_STFT_N;
        let mut z = vec![Complex::new(0.0f32, 0.0f32); half];
        let mut scratch = vec![Complex::new(0.0f32, 0.0f32); self.half_fft.get_inplace_scratch_len()];
        let (mut acc, mut bins) = (vec![0.0f32; ola_len], vec![Complex::new(0.0f32, 0.0f32); half + 1]);
        for ch in 0..ACE_CHANNELS {
            acc.fill(0.0);
            let ch_base = ch * 2 * plane;
            let (re_plane, im_plane) = (&spectrum[ch_base..ch_base + plane], &spectrum[ch_base + plane..ch_base + 2 * plane]);
            for t in 0..self.stft_steps {
                let row = t * ACE_STFT_BINS;
                Self::half_ifft_frame(
                    &*self.half_fft,
                    &self.twiddles,
                    &re_plane[row..row + ACE_STFT_BINS],
                    &im_plane[row..row + ACE_STFT_BINS],
                    &mut bins,
                    &mut z,
                    &mut scratch,
                );
                let out_base = t * ACE_STFT_HOP;
                for (m, &val) in z.iter().enumerate() {
                    let j = 2 * m;
                    acc[out_base + j] += val.re * self.window[j];
                    acc[out_base + j + 1] += val.im * self.window[j + 1];
                }
            }
            for s in 0..chunk_frames_pcm {
                let sample = acc[s + CENTER_CROP_OFFSET] * self.inv_n_norm[s];
                if !sample.is_finite() { return Err(invalid("iSTFT produced non-finite sample")); }
                out_interleaved[s * ACE_CHANNELS + ch] = sample;
            }
        }
        Ok(())
    }

    pub fn decode(&self, spectrum: &[f32]) -> Result<Vec<f32>, TtsError> {
        let mut out = vec![0.0f32; self.stft_steps * ACE_STFT_HOP * ACE_CHANNELS];
        self.decode_into(spectrum, &mut out)?;
        Ok(out)
    }
}

/// Continuous streaming overlap-add 48 kHz stereo iSTFT (`N=4096, hop=480`, Hann).
///
/// Produces mathematically identical output (`< 1e-6` max abs) to batch [`StereoIstft`]
/// across arbitrary STFT tile boundaries while carrying only `N` overlap samples across tiles.
pub struct StreamingStereoIstft {
    half_fft: Arc<dyn Fft<f32>>,
    twiddles: Vec<Complex<f32>>,
    window: Vec<f32>,
    window_sq: Vec<f64>,
    acc_l: Vec<f32>,
    acc_r: Vec<f32>,
    norm: Vec<f64>,
    z: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    bins: Vec<Complex<f32>>,
    base_pos: usize,
    next_emit_pos: usize,
    total_frames: usize,
    emitted_frames: usize,
    finished: bool,
}

impl Default for StreamingStereoIstft {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingStereoIstft {
    pub fn new() -> Self {
        let half = ACE_STFT_N / 2;
        let twiddles = (0..half).map(|k| {
            let (s, c) = (TAU * (k as f64) / (ACE_STFT_N as f64)).sin_cos();
            Complex::new(-s as f32, c as f32)
        }).collect();
        let window: Vec<f32> = (0..ACE_STFT_N)
            .map(|i| (0.5 - 0.5 * (TAU * (i as f64) / (ACE_STFT_N as f64)).cos()) as f32).collect();
        let window_sq: Vec<f64> = window.iter().map(|&w| (w as f64) * (w as f64)).collect();
        let half_fft = FftPlanner::new().plan_fft_inverse(half);
        let scratch = vec![Complex::new(0.0f32, 0.0f32); half_fft.get_inplace_scratch_len()];
        Self {
            half_fft,
            twiddles,
            window,
            window_sq,
            acc_l: Vec::new(),
            acc_r: Vec::new(),
            norm: Vec::new(),
            z: vec![Complex::new(0.0f32, 0.0f32); half],
            scratch,
            bins: vec![Complex::new(0.0f32, 0.0f32); half + 1],
            base_pos: 0,
            next_emit_pos: CENTER_CROP_OFFSET,
            total_frames: 0,
            emitted_frames: 0,
            finished: false,
        }
    }

    pub fn emitted_frames(&self) -> usize { self.emitted_frames }
    pub fn emitted_samples(&self) -> usize { self.emitted_frames * ACE_CHANNELS }

    /// Push a contiguous `[2, 2, t_frames, 2048]` stereo complex STFT chunk (`[ch][re/im][t][f]`)
    /// and emit all newly finalized interleaved stereo 48 kHz PCM samples.
    pub fn push_stft_frames(
        &mut self,
        spectrum: &[f32],
        t_frames: usize,
        is_final: bool,
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        if self.finished {
            return Ok(());
        }
        let plane = t_frames
            .checked_mul(ACE_STFT_BINS)
            .ok_or_else(|| invalid("StreamingStereoIstft plane overflow"))?;
        let expected_len = plane
            .checked_mul(ACE_CHANNELS * 2)
            .ok_or_else(|| invalid("StreamingStereoIstft spectrum overflow"))?;
        if spectrum.len() != expected_len {
            return Err(invalid(format!(
                "StreamingStereoIstft spectrum len {} != expected {expected_len} for t_frames={t_frames}",
                spectrum.len()
            )));
        }
        if t_frames == 0 {
            if !is_final {
                return Ok(());
            }
            if self.total_frames == 0 {
                return Err(invalid("cannot finalize StreamingStereoIstft with 0 STFT frames"));
            }
        } else if spectrum.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite value in STFT spectrum"));
        }

        let new_total = self
            .total_frames
            .checked_add(t_frames)
            .ok_or_else(|| invalid("StreamingStereoIstft frame count overflow"))?;
        let write_start_global = self
            .total_frames
            .checked_mul(ACE_STFT_HOP)
            .ok_or_else(|| invalid("StreamingStereoIstft sample offset overflow"))?;
        let write_base = write_start_global
            .checked_sub(self.base_pos)
            .ok_or_else(|| invalid("StreamingStereoIstft base_pos overtook write position"))?;

        if t_frames > 0 {
            let need_len = write_base
                .checked_add(t_frames.checked_mul(ACE_STFT_HOP).ok_or_else(|| invalid("OLA len overflow"))?)
                .and_then(|v| v.checked_add(ACE_STFT_N - ACE_STFT_HOP))
                .ok_or_else(|| invalid("StreamingStereoIstft OLA buffer overflow"))?;
            if self.acc_l.len() < need_len {
                self.acc_l.resize(need_len, 0.0);
                self.acc_r.resize(need_len, 0.0);
                self.norm.resize(need_len, 0.0);
            }
            let (l_re, l_im) = (&spectrum[..plane], &spectrum[plane..2 * plane]);
            let (r_re, r_im) = (&spectrum[2 * plane..3 * plane], &spectrum[3 * plane..4 * plane]);
            for t in 0..t_frames {
                let row = t * ACE_STFT_BINS;
                let out_base = write_base + t * ACE_STFT_HOP;
                for (i, &wsq) in self.window_sq.iter().enumerate() {
                    self.norm[out_base + i] += wsq;
                }
                StereoIstft::half_ifft_frame(
                    &*self.half_fft,
                    &self.twiddles,
                    &l_re[row..row + ACE_STFT_BINS],
                    &l_im[row..row + ACE_STFT_BINS],
                    &mut self.bins,
                    &mut self.z,
                    &mut self.scratch,
                );
                for (m, &val) in self.z.iter().enumerate() {
                    let j = 2 * m;
                    self.acc_l[out_base + j] += val.re * self.window[j];
                    self.acc_l[out_base + j + 1] += val.im * self.window[j + 1];
                }
                StereoIstft::half_ifft_frame(
                    &*self.half_fft,
                    &self.twiddles,
                    &r_re[row..row + ACE_STFT_BINS],
                    &r_im[row..row + ACE_STFT_BINS],
                    &mut self.bins,
                    &mut self.z,
                    &mut self.scratch,
                );
                for (m, &val) in self.z.iter().enumerate() {
                    let j = 2 * m;
                    self.acc_r[out_base + j] += val.re * self.window[j];
                    self.acc_r[out_base + j + 1] += val.im * self.window[j + 1];
                }
            }
        }
        self.total_frames = new_total;

        let new_write_global = new_total
            .checked_mul(ACE_STFT_HOP)
            .ok_or_else(|| invalid("StreamingStereoIstft write offset overflow"))?;
        let ready_end = if is_final {
            new_write_global
                .checked_add(CENTER_CROP_OFFSET)
                .ok_or_else(|| invalid("StreamingStereoIstft final offset overflow"))?
        } else {
            new_write_global
        };
        if ready_end > self.next_emit_pos {
            let count = ready_end - self.next_emit_pos;
            let emit_local_start = self
                .next_emit_pos
                .checked_sub(self.base_pos)
                .ok_or_else(|| invalid("StreamingStereoIstft emit offset underflow"))?;
            let mut out = Vec::with_capacity(count * ACE_CHANNELS);
            for i in 0..count {
                let local = emit_local_start + i;
                let n = self.norm[local];
                if n <= 0.0 || !n.is_finite() {
                    return Err(invalid("StreamingStereoIstft invalid normalization weight"));
                }
                let inv = (1.0 / ((ACE_STFT_N as f64) * n)) as f32;
                let l = self.acc_l[local] * inv;
                let r = self.acc_r[local] * inv;
                if !l.is_finite() || !r.is_finite() {
                    return Err(invalid("StreamingStereoIstft produced non-finite sample"));
                }
                out.push(l);
                out.push(r);
            }
            self.next_emit_pos = ready_end;
            self.emitted_frames += count;
            on_pcm_chunk(&out);
        }

        if is_final {
            self.acc_l.clear();
            self.acc_r.clear();
            self.norm.clear();
            self.finished = true;
            return Ok(());
        }

        let safe_drop = (new_write_global.saturating_sub(self.base_pos))
            .min(self.next_emit_pos.saturating_sub(self.base_pos));
        if safe_drop > 0 {
            let drop_n = safe_drop.min(self.acc_l.len());
            self.acc_l.drain(0..drop_n);
            self.acc_r.drain(0..drop_n);
            self.norm.drain(0..drop_n);
            self.base_pos += drop_n;
        }
        Ok(())
    }
}

/// Sliding-window decoder with 16-frame raised-cosine center crossfade (skipping both 8-frame halos).
/// Uses `256f / stride=224` when `decoder.supports_256()` is true and `total_frames > 128`,
/// otherwise uses `128f / stride=96`. Emits exact `total_frames * 1920 * 2` stereo 48 kHz samples.
pub struct StreamingLatentDecoder {
    decoder: Arc<dyn LatentDecoder>,
    istft: StereoIstft,
    spectrum_buf: Vec<f32>,
    chunk_pcm: Vec<f32>,
    chunk_latents: Vec<f32>,
    blend_weights: Vec<f32>,
    prev_blend: Vec<f32>,
    mode_256: Option<bool>,
    mode_observer: Option<Arc<std::sync::atomic::AtomicU8>>,
    force_128: bool,
    next_start: usize,
    last_seen_frames: usize,
    emitted_samples: usize,
    finished: bool,
}

impl StreamingLatentDecoder {
    pub fn new(decoder: Arc<dyn LatentDecoder>) -> Self {
        let blend_samples = DECODER_BLEND_FRAMES * ACE_SAMPLES_PER_LATENT;
        let blend_weights = (0..blend_samples)
            .map(|i| (0.5 - 0.5 * (PI * (i as f64 + 0.5) / blend_samples as f64).cos()) as f32).collect();
        let can_256 = decoder.supports_256();
        Self {
            decoder, istft: StereoIstft::new(), spectrum_buf: Vec::new(),
            chunk_pcm: Vec::new(), chunk_latents: Vec::new(),
            blend_weights, prev_blend: Vec::new(),
            mode_256: if can_256 { None } else { Some(false) },
            mode_observer: None,
            force_128: !can_256,
            next_start: 0, last_seen_frames: 0, emitted_samples: 0, finished: false,
        }
    }
    pub fn emitted_samples(&self) -> usize { self.emitted_samples }
    pub fn active_mode_256(&self) -> Option<bool> { self.mode_256 }
    pub fn set_mode_observer(&mut self, observer: Arc<std::sync::atomic::AtomicU8>) {
        if let Some(m) = self.mode_256 {
            observer.store(if m { 2 } else { 1 }, std::sync::atomic::Ordering::Release);
        }
        self.mode_observer = Some(observer);
    }

    fn ensure_mode_buffers(&mut self, use_256: bool) {
        let (target_steps, chunk_frames, spec_floats, pcm_floats) = if use_256 {
            (ACE_STFT_STEPS_256, DECODER_CHUNK_FRAMES_256, DECODER_SPEC_FLOATS_256, DECODER_CHUNK_INTERLEAVED_FLOATS_256)
        } else {
            (ACE_STFT_STEPS, DECODER_CHUNK_FRAMES, DECODER_SPEC_FLOATS, DECODER_CHUNK_INTERLEAVED_FLOATS)
        };
        if self.istft.stft_steps() != target_steps {
            self.istft = StereoIstft::new_with_steps(target_steps);
        }
        self.spectrum_buf.resize(spec_floats, 0.0);
        self.chunk_pcm.resize(pcm_floats, 0.0);
        self.chunk_latents.resize(chunk_frames * LATENT_DIM, 0.0);
        if self.mode_256 != Some(use_256) {
            self.mode_256 = Some(use_256);
            if let Some(obs) = self.mode_observer.as_ref() {
                obs.store(if use_256 { 2 } else { 1 }, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Process newly finalized windows; pad tail with `silence_fn` when `is_final`.
    pub fn push_finalized_latents(
        &mut self, all_finalized_latents: &[f32], is_final: bool,
        mut silence_fn: impl FnMut(usize, &mut [f32]) -> Result<(), TtsError>,
        cancel: &CancelToken, on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        if self.finished { return Ok(()); }
        if !all_finalized_latents.len().is_multiple_of(LATENT_DIM) {
            return Err(invalid("finalized latents must be finite and aligned to LATENT_DIM"));
        }
        let total_frames = all_finalized_latents.len() / LATENT_DIM;
        if total_frames < self.last_seen_frames || total_frames < self.next_start {
            return Err(invalid(format!("non-monotonic finalized latents: {total_frames} < seen {} / next_start {}", self.last_seen_frames, self.next_start)));
        }
        if all_finalized_latents[self.last_seen_frames * LATENT_DIM..]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(invalid("finalized latents must be finite and aligned to LATENT_DIM"));
        }
        if is_final && total_frames == 0 { return Err(invalid("cannot finalize audio decode with 0 latent frames")); }

        let use_256 = match self.mode_256 {
            Some(v) => v,
            None => {
                if self.force_128 || !self.decoder.supports_256() {
                    false
                } else if total_frames > DECODER_CHUNK_FRAMES {
                    true
                } else if is_final {
                    false
                } else {
                    self.last_seen_frames = total_frames;
                    return Ok(());
                }
            }
        };
        self.ensure_mode_buffers(use_256);

        let halo = DECODER_HALO_FRAMES;
        let blend_end = DECODER_HALO_FRAMES + DECODER_BLEND_FRAMES;
        while self.next_start < total_frames {
            let active_256 = self.mode_256.unwrap_or(false);
            let (chunk_frames, stride_frames) = if active_256 {
                (DECODER_CHUNK_FRAMES_256, DECODER_STRIDE_FRAMES_256)
            } else {
                (DECODER_CHUNK_FRAMES, DECODER_STRIDE_FRAMES)
            };
            let stride_end = stride_frames + halo;
            let save_end = stride_end + DECODER_BLEND_FRAMES;

            let remaining = total_frames - self.next_start;
            let is_last_chunk = is_final && remaining <= chunk_frames;
            if !is_last_chunk && remaining < chunk_frames { break; }
            if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
            let valid_frames = remaining.min(chunk_frames);
            let src_off = self.next_start * LATENT_DIM;
            self.chunk_latents[..valid_frames * LATENT_DIM].copy_from_slice(&all_finalized_latents[src_off..src_off + valid_frames * LATENT_DIM]);
            for f in valid_frames..chunk_frames {
                silence_fn(self.next_start + f, &mut self.chunk_latents[f * LATENT_DIM..(f + 1) * LATENT_DIM])?;
            }
            if active_256 {
                if let Err(err) = self.decoder.decode_256(&self.chunk_latents, &mut self.spectrum_buf) {
                    if self.next_start == 0 && !self.decoder.supports_256() {
                        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
                        self.force_128 = true;
                        self.ensure_mode_buffers(false);
                        continue;
                    }
                    return Err(err);
                }
            } else {
                self.decoder.decode_128(&self.chunk_latents, &mut self.spectrum_buf)?;
            }
            if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
            self.istft.decode_into(&self.spectrum_buf, &mut self.chunk_pcm)?;
            if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
            let emit_start_f = if self.prev_blend.is_empty() { 0 } else {
                let b_start = halo * SAMPLES_PER_LATENT_F32;
                for (i, &w) in self.blend_weights.iter().enumerate() {
                    let (inv, idx) = (1.0 - w, i * ACE_CHANNELS);
                    self.chunk_pcm[b_start + idx] = self.prev_blend[idx] * inv + self.chunk_pcm[b_start + idx] * w;
                    self.chunk_pcm[b_start + idx + 1] = self.prev_blend[idx + 1] * inv + self.chunk_pcm[b_start + idx + 1] * w;
                }
                halo
            };
            let emit_end_f = if is_last_chunk { valid_frames } else { stride_end };
            debug_assert!(emit_start_f == 0 || emit_end_f >= blend_end);
            let emit_slice = &self.chunk_pcm[emit_start_f * SAMPLES_PER_LATENT_F32..emit_end_f * SAMPLES_PER_LATENT_F32];
            on_pcm_chunk(emit_slice);
            self.emitted_samples += emit_slice.len();
            if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
            self.prev_blend.clear();
            if is_last_chunk { self.finished = true; break; }
            self.prev_blend.extend_from_slice(&self.chunk_pcm[stride_end * SAMPLES_PER_LATENT_F32..save_end * SAMPLES_PER_LATENT_F32]);
            self.next_start += stride_frames;
        }
        self.last_seen_frames = total_frames;
        Ok(())
    }
}

/// Write interleaved 48 kHz stereo PCM as 16-bit signed WAV with peak protection (`<= 0.95`).
pub fn write_stereo_wav_i16(path: &Path, pcm_stereo: &[f32]) -> Result<(), TtsError> {
    if pcm_stereo.is_empty() || !pcm_stereo.len().is_multiple_of(ACE_CHANNELS) {
        return Err(invalid("stereo PCM must be non-empty and even length"));
    }
    let mut peak = 0.0f32;
    for &s in pcm_stereo {
        if !s.is_finite() { return Err(invalid("cannot write WAV containing non-finite PCM sample")); }
        peak = peak.max(s.abs());
    }
    let gain = if peak > 0.0 { (0.95 / peak).min(1.0) } else { 1.0 };
    let data_bytes = pcm_stereo.len().checked_mul(2).and_then(|n| u32::try_from(n).ok()).ok_or_else(|| invalid("WAV data size exceeds u32"))?;
    let riff_size = data_bytes.checked_add(36).ok_or_else(|| invalid("WAV header size overflow"))?;
    let mut file = std::fs::File::create(path).map_err(|e| invalid(format!("create WAV {}: {e}", path.display())))?;
    let mut hdr = Vec::with_capacity(44);
    hdr.extend_from_slice(b"RIFF"); hdr.extend_from_slice(&riff_size.to_le_bytes());
    hdr.extend_from_slice(b"WAVEfmt "); hdr.extend_from_slice(&16u32.to_le_bytes()); hdr.extend_from_slice(&1u16.to_le_bytes());
    hdr.extend_from_slice(&(ACE_CHANNELS as u16).to_le_bytes()); hdr.extend_from_slice(&ACE_SAMPLE_RATE.to_le_bytes());
    hdr.extend_from_slice(&(ACE_SAMPLE_RATE * (ACE_CHANNELS as u32) * 2).to_le_bytes());
    hdr.extend_from_slice(&((ACE_CHANNELS as u16) * 2).to_le_bytes()); hdr.extend_from_slice(&16u16.to_le_bytes());
    hdr.extend_from_slice(b"data"); hdr.extend_from_slice(&data_bytes.to_le_bytes());
    file.write_all(&hdr).map_err(|e| invalid(format!("write WAV header: {e}")))?;
    let mut buf = Vec::with_capacity(8192);
    for chunk in pcm_stereo.chunks(4096) {
        buf.clear();
        for &s in chunk { buf.extend_from_slice(&((s * gain * 32767.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes()); }
        file.write_all(&buf).map_err(|e| invalid(format!("write WAV samples: {e}")))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn naive_ifft(re: &[f32], im: &[f32]) -> Vec<f64> {
        (0..ACE_STFT_N).map(|idx| {
            let step = TAU * (idx as f64) / (ACE_STFT_N as f64);
            (1..ACE_STFT_BINS).fold(re[0] as f64, |acc, k| {
                let (s, c) = (step * k as f64).sin_cos();
                acc + 2.0 * ((re[k] as f64) * c - (im[k] as f64) * s)
            })
        }).collect()
    }

    #[test]
    fn stereo_istft_matches_naive_4096_ifft_and_rejects_bad_inputs() {
        let (istft, plane, t_test) = (StereoIstft::new(), ACE_STFT_STEPS * ACE_STFT_BINS, 10usize);
        let mut spec = vec![0.0f32; DECODER_SPEC_FLOATS];
        let bins = [(0usize, 0.3f32, 0.9f32), (3, 1.2, -0.4), (17, -0.7, 0.5), (120, 0.25, -0.8)];
        let (mut re_l, mut im_l, mut re_r, mut im_r) = (vec![0.0; ACE_STFT_BINS], vec![0.0; ACE_STFT_BINS], vec![0.0; ACE_STFT_BINS], vec![0.0; ACE_STFT_BINS]);
        for &(k, re, im) in &bins {
            (spec[t_test * ACE_STFT_BINS + k], spec[plane + t_test * ACE_STFT_BINS + k]) = (re, im);
            (spec[2 * plane + t_test * ACE_STFT_BINS + k], spec[3 * plane + t_test * ACE_STFT_BINS + k]) = (-0.5 * re, 0.7 * im);
            (re_l[k], im_l[k], re_r[k], im_r[k]) = (re, im, -0.5 * re, 0.7 * im);
        }
        let pcm = istft.decode(&spec).unwrap();
        let mut norm = vec![0.0f64; (ACE_STFT_STEPS - 1) * ACE_STFT_HOP + ACE_STFT_N];
        let win: Vec<f64> = (0..ACE_STFT_N).map(|i| 0.5 - 0.5 * (TAU * i as f64 / ACE_STFT_N as f64).cos()).collect();
        for t in 0..ACE_STFT_STEPS { for i in 0..ACE_STFT_N { norm[t * ACE_STFT_HOP + i] += win[i] * win[i]; } }
        let (xl, xr) = (naive_ifft(&re_l, &im_l), naive_ifft(&re_r, &im_r));
        let mut max_err = 0.0f64;
        for i in (0..ACE_STFT_N).step_by(8) {
            let pos = t_test * ACE_STFT_HOP + i;
            if (CENTER_CROP_OFFSET..CENTER_CROP_OFFSET + DECODER_CHUNK_FRAMES_PCM).contains(&pos) {
                let (s, scale) = (pos - CENTER_CROP_OFFSET, win[i] / (ACE_STFT_N as f64 * norm[pos]));
                max_err = max_err.max((pcm[s * 2] as f64 - xl[i] * scale).abs()).max((pcm[s * 2 + 1] as f64 - xr[i] * scale).abs());
            }
        }
        assert!(max_err < 1e-4, "max_err={max_err}");
        let mut bad = spec; bad[42] = f32::NAN;
        assert!(istft.decode(&bad[..100]).is_err() && istft.decode(&bad).is_err());
    }

    #[test]
    fn streaming_stereo_istft_matches_batch_across_arbitrary_chunks() {
        let istft = StereoIstft::new();
        let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
        let mut full_spec = vec![0.0f32; DECODER_SPEC_FLOATS];
        for ch in 0..ACE_CHANNELS {
            for t in 0..ACE_STFT_STEPS {
                let row = t * ACE_STFT_BINS;
                let phase = (t as f32) * 0.17 + (ch as f32) * 0.9;
                for k in 0..64 {
                    let amp = 0.05 / (1.0 + k as f32 * 0.1);
                    full_spec[ch * 2 * plane + row + k] = amp * (phase * (k + 1) as f32 * 0.1).cos();
                    full_spec[(ch * 2 + 1) * plane + row + k] = amp * (phase * (k + 1) as f32 * 0.1).sin();
                }
            }
        }
        let batch_pcm = istft.decode(&full_spec).unwrap();

        for chunk_sizes in [
            vec![1usize, 2, 1, 3, 46, 64, 17, 100, 999],
            vec![46usize; 20],
            vec![64usize; 10],
            vec![512usize],
        ] {
            let mut s = StreamingStereoIstft::new();
            let mut stream_pcm = Vec::new();
            let mut pos = 0usize;
            for &sz in &chunk_sizes {
                if pos >= ACE_STFT_STEPS {
                    break;
                }
                let take = sz.min(ACE_STFT_STEPS - pos);
                let is_final = pos + take == ACE_STFT_STEPS;
                let chunk_plane = take * ACE_STFT_BINS;
                let mut chunk = vec![0.0f32; ACE_CHANNELS * 2 * chunk_plane];
                for ch in 0..ACE_CHANNELS {
                    for part in 0..2 {
                        let src_base = (ch * 2 + part) * plane + pos * ACE_STFT_BINS;
                        let dst_base = (ch * 2 + part) * chunk_plane;
                        chunk[dst_base..dst_base + chunk_plane]
                            .copy_from_slice(&full_spec[src_base..src_base + chunk_plane]);
                    }
                }
                s.push_stft_frames(&chunk, take, is_final, &mut |pcm| {
                    stream_pcm.extend_from_slice(pcm);
                })
                .unwrap();
                pos += take;
            }
            assert_eq!(stream_pcm.len(), batch_pcm.len(), "chunk_sizes={chunk_sizes:?}");
            assert_eq!(s.emitted_frames(), ACE_STFT_STEPS * ACE_STFT_HOP);
            let max_err = stream_pcm
                .iter()
                .zip(&batch_pcm)
                .map(|(a, b)| (*a - *b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "chunk_sizes={chunk_sizes:?} max_err={max_err}");
        }

        // Empty finalization and non-finite rejection.
        let mut s_empty = StreamingStereoIstft::new();
        assert!(s_empty.push_stft_frames(&[], 0, true, &mut |_| {}).is_err());
        let mut bad = vec![0.0f32; ACE_CHANNELS * 2 * ACE_STFT_BINS];
        bad[7] = f32::NAN;
        assert!(s_empty.push_stft_frames(&bad, 1, true, &mut |_| {}).is_err());
    }

    struct ConstDec { dc_l: f32, dc_r: f32 }
    impl LatentDecoder for ConstDec {
        fn decode_128(&self, lat: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            assert_eq!((lat.len(), out.len()), (DECODER_CHUNK_FRAMES * LATENT_DIM, DECODER_SPEC_FLOATS));
            out.fill(0.0);
            let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
            for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (self.dc_l, self.dc_r); }
            Ok(())
        }
    }

    #[test]
    fn streaming_decoder_exact_counts_continuity_cancel_and_nonfinite() {
        for total in [10usize, 128, 129, 224, 300] {
            let mut sdec = StreamingLatentDecoder::new(Arc::new(ConstDec { dc_l: 4096.0 * 0.25, dc_r: -4096.0 * 0.5 }));
            let (lat, mut pcm, cancel) = (vec![0.1f32; total * LATENT_DIM], Vec::new(), CancelToken::new());
            for end in [128usize, 224, total] {
                if end <= total {
                    let fin = end == total;
                    sdec.push_finalized_latents(&lat[..end * LATENT_DIM], fin, |_, d| { d.fill(0.0); Ok(()) }, &cancel, &mut |c| pcm.extend_from_slice(c)).unwrap();
                    if fin { break; }
                }
            }
            assert_eq!((pcm.len(), sdec.emitted_samples()), (total * SAMPLES_PER_LATENT_F32, total * SAMPLES_PER_LATENT_F32));
            for f in 1..total.saturating_sub(1) {
                let s = f * ACE_SAMPLES_PER_LATENT + ACE_SAMPLES_PER_LATENT / 2;
                assert!((pcm[s * 2] - 0.25 * (4.0 / 3.0)).abs() < 1e-3 && (pcm[s * 2 + 1] + 0.5 * (4.0 / 3.0)).abs() < 1e-3);
            }
        }
        struct StepDec(AtomicUsize);
        impl LatentDecoder for StepDec {
            fn decode_128(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
                let val = if self.0.fetch_add(1, Ordering::SeqCst) == 0 { 0.0 } else { 4096.0 * 0.375 };
                out.fill(0.0); for t in 0..ACE_STFT_STEPS { out[t * ACE_STFT_BINS] = val; } Ok(())
            }
        }
        let (mut sdec, mut pcm) = (StreamingLatentDecoder::new(Arc::new(StepDec(0.into()))), Vec::new());
        sdec.push_finalized_latents(&vec![0.0; 224 * LATENT_DIM], true, |_, d| { d.fill(0.0); Ok(()) }, &CancelToken::new(), &mut |c| pcm.extend_from_slice(c)).unwrap();
        let (bs, bl) = (104 * ACE_SAMPLES_PER_LATENT, DECODER_BLEND_FRAMES * ACE_SAMPLES_PER_LATENT);
        assert!(pcm[bs * 2].abs() < 1e-3 && (pcm[(bs + bl / 2) * 2] - 0.25).abs() < 1e-2 && (pcm[(bs + bl - 1) * 2] - 0.5).abs() < 1e-2);
        let tok = CancelToken::new(); tok.cancel();
        let mut sdec_c = StreamingLatentDecoder::new(Arc::new(ConstDec { dc_l: 0.0, dc_r: 0.0 }));
        assert!(matches!(sdec_c.push_finalized_latents(&vec![0.0; 128 * LATENT_DIM], true, |_, d| { d.fill(0.0); Ok(()) }, &tok, &mut |_| {}), Err(TtsError::Cancelled)));
        let mut bad_lat = vec![0.0f32; 128 * LATENT_DIM]; bad_lat[5] = f32::INFINITY;
        assert!(sdec_c.push_finalized_latents(&bad_lat, true, |_, d| { d.fill(0.0); Ok(()) }, &CancelToken::new(), &mut |_| {}).is_err());

        // Regression: mid-decode cancellation emits zero PCM and returns Cancelled.
        struct CancelDuringDecode(CancelToken);
        impl LatentDecoder for CancelDuringDecode {
            fn decode_128(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
                out.fill(0.0); self.0.cancel(); Ok(())
            }
        }
        let mid_tok = CancelToken::new();
        let (mut sdec_mid, mut emitted_mid) = (StreamingLatentDecoder::new(Arc::new(CancelDuringDecode(mid_tok.clone()))), 0usize);
        assert!(matches!(
            sdec_mid.push_finalized_latents(&vec![0.0; 64 * LATENT_DIM], true, |_, d| { d.fill(0.0); Ok(()) }, &mid_tok, &mut |c| emitted_mid += c.len()),
            Err(TtsError::Cancelled)
        ));
        assert_eq!((emitted_mid, sdec_mid.emitted_samples()), (0, 0));

        // Regression: non-monotonic prefix shrink fails fast instead of panicking.
        let mut sdec_mono = StreamingLatentDecoder::new(Arc::new(ConstDec { dc_l: 0.0, dc_r: 0.0 }));
        let lat_full = vec![0.0f32; 128 * LATENT_DIM];
        sdec_mono.push_finalized_latents(&lat_full, false, |_, d| { d.fill(0.0); Ok(()) }, &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(sdec_mono.push_finalized_latents(&lat_full[..64 * LATENT_DIM], true, |_, d| { d.fill(0.0); Ok(()) }, &CancelToken::new(), &mut |_| {}).is_err());
    }

    #[test]
    fn write_stereo_wav_peak_protects_and_validates() {
        let tmp = crate::TempTestDir::new("wav");
        let p = tmp.0.join("out.wav");
        write_stereo_wav_i16(&p, &[2.0, -2.0, 0.0, 1.0, -0.5, 0.5]).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!((&bytes[..4], &bytes[8..12], bytes.len()), (b"RIFF".as_slice(), b"WAVE".as_slice(), 56));
        assert!((i16::from_le_bytes([bytes[44], bytes[45]]) as f32 / 32767.0 - 0.95).abs() < 0.002);
        assert!(write_stereo_wav_i16(&p, &[]).is_err() && write_stereo_wav_i16(&p, &[0.0; 3]).is_err() && write_stereo_wav_i16(&p, &[f32::NAN, 0.0]).is_err());
    }

    struct ConstDec256 {
        dc_l: f32,
        dc_r: f32,
        calls_128: AtomicUsize,
        calls_256: AtomicUsize,
        unsup_256: std::sync::atomic::AtomicBool,
    }
    impl LatentDecoder for ConstDec256 {
        fn decode_128(&self, lat: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            assert_eq!((lat.len(), out.len()), (DECODER_CHUNK_FRAMES * LATENT_DIM, DECODER_SPEC_FLOATS));
            self.calls_128.fetch_add(1, Ordering::SeqCst);
            out.fill(0.0);
            let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
            for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (self.dc_l, self.dc_r); }
            Ok(())
        }
        fn supports_256(&self) -> bool {
            !self.unsup_256.load(Ordering::SeqCst)
        }
        fn decode_256(&self, lat: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            assert_eq!((lat.len(), out.len()), (DECODER_CHUNK_FRAMES_256 * LATENT_DIM, DECODER_SPEC_FLOATS_256));
            self.calls_256.fetch_add(1, Ordering::SeqCst);
            if self.unsup_256.load(Ordering::SeqCst) {
                return Err(invalid("unsupported"));
            }
            out.fill(0.0);
            let plane = ACE_STFT_STEPS_256 * ACE_STFT_BINS;
            for t in 0..ACE_STFT_STEPS_256 { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (self.dc_l, self.dc_r); }
            Ok(())
        }
    }

    #[test]
    fn streaming_decoder_256_exact_counts_3_chunks_704f_and_short_128f_fallback() {
        // 704f = 3 exact 256f/stride-224 chunks (232 + 224 + 248 = 704f, 0 wasted chunk).
        let dec = Arc::new(ConstDec256 {
            dc_l: 4096.0 * 0.25,
            dc_r: -4096.0 * 0.5,
            calls_128: AtomicUsize::new(0),
            calls_256: AtomicUsize::new(0),
            unsup_256: std::sync::atomic::AtomicBool::new(false),
        });
        let mut sdec = StreamingLatentDecoder::new(dec.clone());
        let mode_obs = Arc::new(std::sync::atomic::AtomicU8::new(0));
        sdec.set_mode_observer(Arc::clone(&mode_obs));
        assert_eq!(mode_obs.load(Ordering::Acquire), 0);
        let lat = vec![0.1f32; 704 * LATENT_DIM];
        let mut chunk_frames = Vec::new();
        let mut pcm = Vec::new();
        let cancel = CancelToken::new();
        // Multi-window 256f pushes: w0=240 (waits!), w1=464 (emits 232f), w2=704 final (emits 224f + 248f).
        for (end, fin) in [(240usize, false), (464, false), (704, true)] {
            sdec.push_finalized_latents(&lat[..end * LATENT_DIM], fin, |_, d| { d.fill(0.0); Ok(()) }, &cancel, &mut |c| {
                assert_eq!(mode_obs.load(Ordering::Acquire), 2);
                chunk_frames.push(c.len() / SAMPLES_PER_LATENT_F32);
                pcm.extend_from_slice(c);
            }).unwrap();
        }
        assert_eq!(sdec.active_mode_256(), Some(true));
        assert_eq!(mode_obs.load(Ordering::Acquire), 2);
        assert_eq!(dec.calls_128.load(Ordering::SeqCst), 0);
        assert_eq!(dec.calls_256.load(Ordering::SeqCst), 3);
        assert_eq!(chunk_frames, vec![232, 224, 248]);
        assert_eq!(pcm.len(), 704 * SAMPLES_PER_LATENT_F32);
        assert_eq!(sdec.emitted_samples(), 704 * SAMPLES_PER_LATENT_F32);
        for f in 1..703 {
            let s = f * ACE_SAMPLES_PER_LATENT + ACE_SAMPLES_PER_LATENT / 2;
            assert!((pcm[s * 2] - 0.25 * (4.0 / 3.0)).abs() < 1e-3 && (pcm[s * 2 + 1] + 0.5 * (4.0 / 3.0)).abs() < 1e-3);
        }

        // Crossfade continuity across 256f/stride-224 boundary (frames 232..248).
        struct StepDec256(AtomicUsize);
        impl LatentDecoder for StepDec256 {
            fn decode_128(&self, _: &[f32], _: &mut [f32]) -> Result<(), TtsError> { unreachable!() }
            fn supports_256(&self) -> bool { true }
            fn decode_256(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
                let val = if self.0.fetch_add(1, Ordering::SeqCst) == 0 { 0.0 } else { 4096.0 * 0.375 };
                out.fill(0.0);
                for t in 0..ACE_STFT_STEPS_256 { out[t * ACE_STFT_BINS] = val; }
                Ok(())
            }
        }
        let (mut sdec_s, mut pcm_s) = (StreamingLatentDecoder::new(Arc::new(StepDec256(0.into()))), Vec::new());
        sdec_s.push_finalized_latents(&vec![0.0; 480 * LATENT_DIM], true, |_, d| { d.fill(0.0); Ok(()) }, &CancelToken::new(), &mut |c| pcm_s.extend_from_slice(c)).unwrap();
        let (bs, bl) = (232 * ACE_SAMPLES_PER_LATENT, DECODER_BLEND_FRAMES * ACE_SAMPLES_PER_LATENT);
        assert!(pcm_s[bs * 2].abs() < 1e-3 && (pcm_s[(bs + bl / 2) * 2] - 0.25).abs() < 1e-2 && (pcm_s[(bs + bl - 1) * 2] - 0.5).abs() < 1e-2);

        // Short clips (<= 128f) stay on decode_128 even when decoder supports 256f.
        for total in [10usize, 128] {
            let dec_s = Arc::new(ConstDec256 {
                dc_l: 4096.0 * 0.25,
                dc_r: -4096.0 * 0.5,
                calls_128: AtomicUsize::new(0),
                calls_256: AtomicUsize::new(0),
                unsup_256: std::sync::atomic::AtomicBool::new(false),
            });
            let mut sd = StreamingLatentDecoder::new(dec_s.clone());
            let short_obs = Arc::new(std::sync::atomic::AtomicU8::new(0));
            sd.set_mode_observer(Arc::clone(&short_obs));
            let mut out = Vec::new();
            sd.push_finalized_latents(&vec![0.0; total * LATENT_DIM], true, |_, d| { d.fill(0.0); Ok(()) }, &CancelToken::new(), &mut |c| {
                assert_eq!(short_obs.load(Ordering::Acquire), 1);
                out.extend_from_slice(c);
            }).unwrap();
            assert_eq!(sd.active_mode_256(), Some(false));
            assert_eq!(short_obs.load(Ordering::Acquire), 1);
            assert_eq!(dec_s.calls_128.load(Ordering::SeqCst), 1);
            assert_eq!(dec_s.calls_256.load(Ordering::SeqCst), 0);
            assert_eq!(out.len(), total * SAMPLES_PER_LATENT_F32);
        }

        // Runtime VK_ACE_ERR_UNSUP fallback on chunk 0 transparently retries in 128f/stride-96 mode.
        struct UnsupAtCallDec {
            unsup: std::sync::atomic::AtomicBool,
            calls_128: AtomicUsize,
        }
        impl LatentDecoder for UnsupAtCallDec {
            fn decode_128(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
                self.calls_128.fetch_add(1, Ordering::SeqCst);
                out.fill(0.0);
                Ok(())
            }
            fn supports_256(&self) -> bool {
                !self.unsup.load(Ordering::SeqCst)
            }
            fn decode_256(&self, _: &[f32], _: &mut [f32]) -> Result<(), TtsError> {
                self.unsup.store(true, Ordering::SeqCst);
                Err(TtsError::InvalidArgument("unsupported".into()))
            }
        }
        let fb_dec = Arc::new(UnsupAtCallDec { unsup: std::sync::atomic::AtomicBool::new(false), calls_128: AtomicUsize::new(0) });
        let mut sd_fb = StreamingLatentDecoder::new(fb_dec.clone());
        let fb_obs = Arc::new(std::sync::atomic::AtomicU8::new(0));
        sd_fb.set_mode_observer(Arc::clone(&fb_obs));
        let mut out_fb = Vec::new();
        sd_fb.push_finalized_latents(&vec![0.0; 256 * LATENT_DIM], true, |_, d| { d.fill(0.0); Ok(()) }, &CancelToken::new(), &mut |c| {
            assert_eq!(fb_obs.load(Ordering::Acquire), 1);
            out_fb.extend_from_slice(c);
        }).unwrap();
        assert_eq!(sd_fb.active_mode_256(), Some(false));
        assert_eq!(fb_obs.load(Ordering::Acquire), 1);
        assert_eq!(fb_dec.calls_128.load(Ordering::SeqCst), 3); // 128 + 96 + 32 = 256
        assert_eq!(out_fb.len(), 256 * SAMPLES_PER_LATENT_F32);

        // Non-aligned 300f and 256f exact counts on 256f/stride-224.
        for (total, exp_chunks) in [(256usize, 1usize), (300, 2), (480, 2)] {
            let dec_n = Arc::new(ConstDec256 {
                dc_l: 0.0,
                dc_r: 0.0,
                calls_128: AtomicUsize::new(0),
                calls_256: AtomicUsize::new(0),
                unsup_256: std::sync::atomic::AtomicBool::new(false),
            });
            let mut sd = StreamingLatentDecoder::new(dec_n.clone());
            let mut out = Vec::new();
            sd.push_finalized_latents(&vec![0.0; total * LATENT_DIM], true, |_, d| { d.fill(0.0); Ok(()) }, &CancelToken::new(), &mut |c| out.extend_from_slice(c)).unwrap();
            assert_eq!(dec_n.calls_256.load(Ordering::SeqCst), exp_chunks);
            assert_eq!(out.len(), total * SAMPLES_PER_LATENT_F32);
        }
    }
}
