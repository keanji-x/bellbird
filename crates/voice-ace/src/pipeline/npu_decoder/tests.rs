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
