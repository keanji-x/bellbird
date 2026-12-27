use super::*;
use crate::audio::ACE_SAMPLES_PER_LATENT;
use crate::config::{
    NpuDecoderFrontMeta, NpuDecoderMicroKernelMeta, NpuDecoderPreMeta, NpuDecoderSnakeInputMeta,
    NpuDecoderStripMeta, NpuDecoderTailMeta,
};

fn zero_snake_b64(rows: usize, cols: usize) -> String {
    let raw = vec![0u8; rows * 2 * cols * 4];
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(raw.len().div_ceil(3) * 4);
    for ch in raw.chunks(3) {
        let (a, b, c) = (
            ch[0] as usize,
            *ch.get(1).unwrap_or(&0) as usize,
            *ch.get(2).unwrap_or(&0) as usize,
        );
        out.push(TBL[a >> 2] as char);
        out.push(TBL[((a & 3) << 4) | (b >> 4)] as char);
        out.push(if ch.len() > 1 { TBL[((b & 15) << 2) | (c >> 6)] as char } else { '=' });
        out.push(if ch.len() > 2 { TBL[c & 63] as char } else { '=' });
    }
    out
}

/// Compact synthetic 4-strip micro-kernel metadata exercising exact halo tiling, strip slicing,
/// and stft_scale=4 with fast unit-test tensors.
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
            subgraph: "dec_tail_mid".into(),
            output: "spectrum".into(),
            output_shape: [1, 2, 16, 512],
            stft_frames: 16,
            halo_stft: 2,
            stride_stft: 12,
            num_strips: 4,
            b4_freq_bins: 8,
            strips: vec![
                NpuDecoderStripMeta { input: "x".into(), b4_lo: 0, b4_hi: 2, out_lo: 0, out_hi: 512 },
                NpuDecoderStripMeta { input: "x".into(), b4_lo: 2, b4_hi: 4, out_lo: 512, out_hi: 1024 },
                NpuDecoderStripMeta { input: "x".into(), b4_lo: 4, b4_hi: 6, out_lo: 1024, out_hi: 1536 },
                NpuDecoderStripMeta { input: "x".into(), b4_lo: 6, b4_hi: 8, out_lo: 1536, out_hi: 2048 },
            ],
            micro_kernel: Some(NpuDecoderMicroKernelMeta {
                lo_subgraph: "dec_tail_lo".into(),
                mid_subgraph: "dec_tail_mid".into(),
                hi_subgraph: "dec_tail_hi".into(),
                x_input: "x".into(),
                snake_table_shape: [2, 2, 4],
                snake_inputs: vec![
                    NpuDecoderSnakeInputMeta { name: "a".into(), row: 0, offset: 0, len: 2 },
                    NpuDecoderSnakeInputMeta { name: "b".into(), row: 1, offset: 2, len: 2 },
                ],
                mid_snake_f32_le_b64: zero_snake_b64(2, 4),
            }),
        },
    }
}

struct ZeroMicroRunner {
    meta: NpuDecoderMeta,
    nan_on_tail: bool,
    cancel_after_pre: Option<CancelToken>,
}

impl ZeroMicroRunner {
    fn new(meta: NpuDecoderMeta) -> Self {
        Self {
            meta,
            nan_on_tail: false,
            cancel_after_pre: None,
        }
    }
}

impl NpuVocoderRunner for ZeroMicroRunner {
    fn run_multi(&self, id: &str, _inputs: &[(&str, &[f32])], _cancel: &CancelToken) -> Result<Vec<f32>, TtsError> {
        match id {
            "dec_pre" => {
                if let Some(tok) = &self.cancel_after_pre {
                    tok.cancel();
                }
                let [c, t, w] = [
                    self.meta.pre.output_shape[1],
                    self.meta.pre.frames,
                    self.meta.pre.output_shape[3],
                ];
                Ok(vec![0.0f32; ACE_CHANNELS * c * t * w])
            }
            "dec_front" => {
                let [c, t, w] = [
                    self.meta.front.output_shape[1],
                    self.meta.front.output_shape[2],
                    self.meta.front.output_shape[3],
                ];
                Ok(vec![0.0f32; c * t * w])
            }
            "dec_tail_lo" | "dec_tail_mid" | "dec_tail_hi" => {
                let len = ACE_CHANNELS * self.meta.tail.stft_frames * self.meta.tail.output_shape[3];
                if self.nan_on_tail {
                    return Ok(vec![f32::NAN; len]);
                }
                Ok(vec![0.0f32; len])
            }
            _ => Err(invalid(format!("unexpected subgraph {id}"))),
        }
    }
}

#[test]
fn npu_vocoder_handles_cancel_nonfinite_retired_v5_and_empty_finalization() {
    let meta = synth_meta();
    let latents = vec![0.1f32; 20 * LATENT_DIM];

    // Non-finite tail output rejected.
    let mut nan_runner = ZeroMicroRunner::new(meta.clone());
    nan_runner.nan_on_tail = true;
    let mut dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
    assert!(dec
        .push_finalized_latents(&nan_runner, &latents, true, &CancelToken::new(), &mut |_| {})
        .is_err());

    // Mid-flight cancel after dec_pre stops cleanly with zero PCM.
    let tok = CancelToken::new();
    let mut c_runner = ZeroMicroRunner::new(meta.clone());
    c_runner.cancel_after_pre = Some(tok.clone());
    let mut dec_c = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
    let mut got = 0usize;
    let err = dec_c
        .push_finalized_latents(&c_runner, &latents, true, &tok, &mut |c| got += c.len())
        .unwrap_err();
    assert!(matches!(err, TtsError::Cancelled));
    assert_eq!(got, 0);

    // Empty finalization rejected.
    let runner = ZeroMicroRunner::new(meta.clone());
    let mut dec_e = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
    assert!(dec_e
        .push_finalized_latents(&runner, &[], true, &CancelToken::new(), &mut |_| {})
        .is_err());

    // Retired ace-v5 monolithic dec_tail (micro_kernel: None) fails closed.
    let mut retired_v5 = meta.clone();
    retired_v5.tail.micro_kernel = None;
    assert!(matches!(
        NpuAceDecoder::new_with_structural_validation(retired_v5.clone(), 0),
        Err(TtsError::InvalidModel(_))
    ));
    assert!(matches!(NpuAceDecoder::new(retired_v5, 0), Err(TtsError::InvalidModel(_))));

    // Aggregate scratch-buffer cap fails closed before allocating.
    let mut huge = meta;
    huge.front.output_shape[1] = 4096;
    huge.tail.stft_frames = 1024;
    let err = match NpuAceDecoder::new_with_structural_validation(huge, 0) {
        Ok(_) => panic!("expected InvalidModel for oversized scratch buffers"),
        Err(e) => e,
    };
    assert!(matches!(err, TtsError::InvalidModel(_)));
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
    let runner = ZeroMicroRunner::new(meta.clone());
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
    let runner = ZeroMicroRunner::new(meta.clone());
    let total_lat = 4usize;
    let latents = vec![0.1f32; total_lat * LATENT_DIM];

    // Exact pool bound: 1 worker + ISTFT_JOB_QUEUE_CAP + 1 producer = 4 slots.
    assert_eq!(SPEC_POOL_SLOTS, ISTFT_JOB_QUEUE_CAP + 2);
    let mut dec = NpuAceDecoder::new_with_structural_validation(meta, 0).unwrap();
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
        pre_calls: AtomicUsize,
        front_calls: AtomicUsize,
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
                self.pre_calls.fetch_add(1, Ordering::Relaxed);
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
                self.front_calls.fetch_add(1, Ordering::Relaxed);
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
        pre_calls: 0.into(),
        front_calls: 0.into(),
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

    // Streaming parity + buffer reuse + Burst tail perf switching & Balanced restore.
    let mut dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
    let out_ptr = dec.out_buf.as_ptr();
    let out_cap = dec.out_buf.capacity();
    dec.set_stage_perf_hints(PerfHint::Balanced, PerfHint::Burst);
    let mut got_pcm = Vec::new();
    let cancel = CancelToken::new();
    for end in [16usize, 32, total_lat] {
        dec.push_finalized_latents(&runner, &latents[..end * LATENT_DIM], end == total_lat, &cancel, &mut |c| got_pcm.extend_from_slice(c))
            .unwrap();
    }
    assert_eq!(dec.out_buf.as_ptr(), out_ptr, "out_buf must never reallocate");
    assert_eq!(dec.out_buf.capacity(), out_cap, "out_buf capacity must stay fixed");
    assert_eq!(dec.b4_ring[0].cap_frames(), 0, "b4_ring must release after final tail");
    let full_pre = runner.pre_calls.load(Ordering::Relaxed);
    let full_front = runner.front_calls.load(Ordering::Relaxed);
    let full_tail = runner.tail_calls.load(Ordering::Relaxed);
    assert_eq!(got_pcm.len(), mono_pcm.len());
    let max_err = got_pcm.iter().zip(&mono_pcm).map(|(a, b)| (*a - *b).abs()).fold(0.0f32, f32::max);
    assert!(max_err < 1e-5, "micro-kernel max_err={max_err}");
    assert_eq!(*runner.cur_perf.lock().unwrap(), PerfHint::Balanced);
    assert!(runner.tail_perfs.lock().unwrap().iter().all(|(_, p)| *p == PerfHint::Burst));
    assert!(runner.tail_perfs.lock().unwrap().iter().any(|(id, _)| id == "dec_tail_lo"));
    assert!(runner.tail_perfs.lock().unwrap().iter().any(|(id, _)| id == "dec_tail_mid"));
    assert!(runner.tail_perfs.lock().unwrap().iter().any(|(id, _)| id == "dec_tail_hi"));

    // Ring capacity & worst-case RSS budget for production 16-strip ace-v6/v7 micro-kernel geometry.
    let v6_prod_meta = NpuDecoderMeta {
        schema_version: 1,
        sample_rate: 48_000,
        stft_scale: 4,
        freq_bins: 2048,
        pre: NpuDecoderPreMeta {
            subgraph: "dec_pre".into(), input: "latent".into(), output: "pre_out".into(),
            input_shape: [128, LATENT_DIM], output_shape: [2, 1024, 128, 8],
            frames: 128, halo_frames: 2, stride_frames: 124,
        },
        front: NpuDecoderFrontMeta {
            subgraph: "dec_front".into(), input: "side_in".into(), output: "b4_out".into(),
            input_shape: [1, 1024, 64, 8], output_shape: [1, 512, 256, 128],
            frames: 64, halo_frames: 5, stride_frames: 54,
        },
        tail: NpuDecoderTailMeta {
            subgraph: "dec_tail_mid".into(), output: "spectrum".into(), output_shape: [1, 2, 80, 128],
            stft_frames: 80, halo_stft: 9, stride_stft: 62, num_strips: 16, b4_freq_bins: 128,
            strips: (0..16)
                .map(|i| {
                    let out_lo = i * 128;
                    let b4_lo = if i == 0 { 0 } else { i * 8 - 3 };
                    let b4_hi = if i == 15 { 128 } else { (i + 1) * 8 + 3 };
                    NpuDecoderStripMeta { input: "x".into(), b4_lo, b4_hi, out_lo, out_hi: out_lo + 128 }
                })
                .collect(),
            micro_kernel: Some(NpuDecoderMicroKernelMeta {
                lo_subgraph: "dec_tail_lo".into(),
                mid_subgraph: "dec_tail_mid".into(),
                hi_subgraph: "dec_tail_hi".into(),
                x_input: "x".into(),
                snake_table_shape: [14, 2, 238],
                snake_inputs: vec![NpuDecoderSnakeInputMeta { name: "a".into(), row: 0, offset: 0, len: 238 }],
                mid_snake_f32_le_b64: zero_snake_b64(14, 238),
            }),
        },
    };
    assert_eq!(ring_caps_for_meta(&v6_prod_meta).unwrap(), (191, 335));
    let v6_rss = estimate_npu_decoder_rss_bytes(&v6_prod_meta).unwrap();
    assert!(v6_rss <= MAX_NPU_DECODER_SCRATCH_BYTES as u64, "ace-v6 rss={v6_rss}");
    assert!(v6_rss > 200 * 1024 * 1024 && v6_rss < 320 * 1024 * 1024, "ace-v6 rss={v6_rss}");

    // Thermal step-down keeps tail at Balanced.
    let bal_runner = MicroRunner {
        snake_table: snake_table.clone(), pre_calls: 0.into(), front_calls: 0.into(), tail_calls: 0.into(),
        tail_perfs: std::sync::Mutex::new(Vec::new()),
        cur_perf: std::sync::Mutex::new(PerfHint::Balanced), cancel_on_strip: None, nan_on_mid: false,
    };
    let mut bal_dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), 0).unwrap();
    bal_dec.set_stage_perf_hints(PerfHint::Balanced, PerfHint::Balanced);
    bal_dec.push_finalized_latents(&bal_runner, &latents, true, &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(bal_runner.tail_perfs.lock().unwrap().iter().all(|(_, p)| *p == PerfHint::Balanced));

    // Rolling skip emits exact suffix AND reduces pre/front/tail compute calls.
    let skip_samples = 24 * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS;
    let skip_runner = MicroRunner {
        snake_table: snake_table.clone(), pre_calls: 0.into(), front_calls: 0.into(), tail_calls: 0.into(),
        tail_perfs: std::sync::Mutex::new(Vec::new()),
        cur_perf: std::sync::Mutex::new(PerfHint::Balanced), cancel_on_strip: None, nan_on_mid: false,
    };
    let mut skip_dec = NpuAceDecoder::new_with_structural_validation(meta.clone(), skip_samples).unwrap();
    assert!(skip_dec.base_lat > 0, "expected skip-decode base_lat > 0");
    let mut skip_pcm = Vec::new();
    skip_dec.push_finalized_latents(&skip_runner, &latents, true, &CancelToken::new(), &mut |c| skip_pcm.extend_from_slice(c)).unwrap();
    assert_eq!(skip_pcm.len(), mono_pcm.len() - skip_samples);
    let skip_err = skip_pcm.iter().zip(&mono_pcm[skip_samples..]).map(|(a, b)| (*a - *b).abs()).fold(0.0f32, f32::max);
    assert!(skip_err < 1e-5, "micro-kernel skip max_err={skip_err}");
    let (sp, sf, st) = (
        skip_runner.pre_calls.load(Ordering::Relaxed),
        skip_runner.front_calls.load(Ordering::Relaxed),
        skip_runner.tail_calls.load(Ordering::Relaxed),
    );
    assert!(
        sp < full_pre && sf < full_front && st < full_tail,
        "prefix skip must reduce calls: ({sp},{sf},{st}) vs full ({full_pre},{full_front},{full_tail})"
    );

    // Cancel mid-strip stops promptly AND restores front_perf via RAII guard.
    let tok = CancelToken::new();
    let c_runner = MicroRunner {
        snake_table: snake_table.clone(), pre_calls: 0.into(), front_calls: 0.into(), tail_calls: 0.into(),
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
        snake_table, pre_calls: 0.into(), front_calls: 0.into(), tail_calls: 0.into(),
        tail_perfs: std::sync::Mutex::new(Vec::new()),
        cur_perf: std::sync::Mutex::new(PerfHint::Balanced), cancel_on_strip: None, nan_on_mid: true,
    };
    let mut nan_dec = NpuAceDecoder::new_with_structural_validation(meta, 0).unwrap();
    nan_dec.set_stage_perf_hints(PerfHint::Balanced, PerfHint::Burst);
    assert!(nan_dec.push_finalized_latents(&nan_runner, &latents, true, &CancelToken::new(), &mut |_| {}).is_err());
    assert_eq!(*nan_runner.cur_perf.lock().unwrap(), PerfHint::Balanced);
}
