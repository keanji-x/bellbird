use std::f32::consts::PI;

use super::audio_vae::{CausalTransConv1d, FinalAudioConv1d, PointwiseConv1d, TransConvState};
use super::backbone::MiniCpmBlock;
use super::backbone::{BatchDecodeCtx, CausalStepCtx, MiniCpmBackbone, MiniCpmScratch};
use super::local_modules::{LocEncBuffers, VoxCpmLocEnc};
use super::*;
use voice_contract::{CancelToken, TtsError, VoiceInfo};
use voice_dsp::StreamingResampler;
use voice_hal::quant::QuantDType;
use voice_hal::{ClusterRole, ClusterThreadPool, DeviceProfile, KleidiCpuBackend, StaticArena};
use voice_nn::{BiasedLinear, CpuBackend, DepthwiseCausalConv1d, FloatWeightView, KvCache, LinearWeight};

#[test]
fn concurrent_prompt_publication_is_voice_local_and_first_writer_wins() {
    let tok = VoxCpmTokenizer::from_json_bytes(
        br#"{"model":{"type":"BPE","vocab":{"<unk>":0},"merges":[]}}"#,
    )
    .unwrap();
    let cache = VoxCpmSharedCache::with_tokenizer(tok);
    let candidate = |id: &str| VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: id.into(),
        prompt_patches: vec![vec![1.0]],
        cached_feat_embeds: None,
    };
    std::thread::scope(|scope| {
        let a = scope.spawn(|| cache.publish_prompt("voice1", candidate("a")));
        let b = scope.spawn(|| cache.publish_prompt("voice1", candidate("b")));
        assert_eq!(
            a.join().unwrap().unwrap().1.prompt_text,
            b.join().unwrap().unwrap().1.prompt_text
        );
    });
    assert_eq!(
        cache
            .publish_prompt("voice2", candidate("other"))
            .unwrap()
            .1
            .prompt_text,
        "other"
    );
}

#[test]
fn tokenizer_bpe_and_multichar_chinese_mask_work() {
    // Minimal Llama BPE JSON with ▁ normalizer, byte fallback, and multichar Chinese token
    let json = r#"{
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true},
            {"id": 1, "content": "<s>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "byte_fallback": true,
            "fuse_unk": true,
            "vocab": {
                "<unk>": 0, "<s>": 1,
                "▁": 10, "你": 11, "好": 12, "你好": 13, "▁你好": 14,
                "世": 15, "界": 16, "世界": 17,
                "H": 20, "i": 21, "▁H": 22, "▁Hi": 23
            },
            "merges": [
                "你 好",
                "▁ 你好",
                "世 界",
                "▁ H",
                "▁H i"
            ]
        }
    }"#;
    let tok = VoxCpmTokenizer::from_json_bytes(json.as_bytes()).expect("parse tokenizer");

    // Base BPE merges "▁你好" (14) and "世界" (17)
    assert_eq!(tok.encode_base("你好世界"), vec![14, 17]);
    // mask_multichar_chinese_tokens splits BOTH "▁你好" -> [你, 好] and "世界" -> [世, 界]
    // (dropping the leading ▁ on "▁你好", matching official utils.py!)
    assert_eq!(tok.encode("你好世界"), vec![11, 12, 15, 16]);
    // Non-Chinese tokens remain intact with ▁ prefix
    assert_eq!(tok.encode("Hi"), vec![23]);
    // TTS prompt appends <|audio_start|> = 101 and does NOT prepend BOS <s> = 1
    let (prompt, text_len) = tok.encode_tts_prompt("Hi\n\t  你好");
    assert_eq!(text_len, 3); // [▁Hi, 你, 好]
    assert_eq!(prompt, vec![23, 11, 12, VOXCPM15_AUDIO_START_TOKEN]);
}

#[test]
fn fsq_quantize_matches_pytorch_round_ties_even() {
    let mut v = vec![0.0f32, 10.0, -10.0, 0.25];
    fsq_quantize_inplace(&mut v, 9.0);
    assert_eq!(v[0], 0.0);
    assert!((v[1] - 1.0).abs() < 1e-6);
    assert!((v[2] + 1.0).abs() < 1e-6);
    let expected = (0.25f32.tanh() * 9.0).round_ties_even() / 9.0;
    assert!((v[3] - expected).abs() < 1e-6);
}

#[test]
fn cfm_sway_schedule_and_cfg_zero_star_math_are_exact() {
    let t_span = cfm_sway_t_span(10, 1.0);
    assert_eq!(t_span.len(), 11);
    assert!((t_span[0] - 1.0).abs() < 1e-6);
    assert!(t_span[10].abs() < 1e-6);
    // Strictly monotonically decreasing
    for i in 0..10 {
        assert!(t_span[i] > t_span[i + 1], "not decreasing at {i}");
    }
    // Check midpoint u=0.5: 0.5 + (cos(pi/4) - 1 + 0.5) = cos(pi/4) = sqrt(2)/2
    assert!((t_span[5] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);

    // Sinusoidal pos emb at t = 0.0 must be [0..0 (half), 1..1 (half)]!
    let mut emb0 = vec![0.0f32; 16];
    sinusoidal_pos_emb(0.0, 16, 1000.0, &mut emb0);
    for i in 0..8 {
        assert!(emb0[i].abs() < 1e-6);
        assert!((emb0[8 + i] - 1.0).abs() < 1e-6);
    }

    // CFG-Zero* scale: pos = 2 * neg -> st_star = 2.0
    let neg = [1.0f32, -2.0, 3.0, 4.0];
    let pos = [2.0f32, -4.0, 6.0, 8.0];
    let st = cfg_zero_star_scale(&pos, &neg);
    assert!((st - 2.0).abs() < 1e-6);
}

#[test]
fn streaming_resampler_44100_to_24000_preserves_sine_and_length() {
    let in_sr = 44_100u32;
    let out_sr = 24_000u32;
    let freq = 440.0f32;
    let n_in = in_sr as usize; // 1.0 second
    let sig: Vec<f32> = (0..n_in)
        .map(|i| 0.5 * (2.0 * PI * freq * (i as f32) / (in_sr as f32)).sin())
        .collect();

    // Stream in 7056-sample patches (160ms VoxCPM patches)
    let mut r = StreamingResampler::new(in_sr, out_sr);
    let mut out = Vec::new();
    for chunk in sig.chunks(VOXCPM15_DEFAULT_PATCH_SAMPLES) {
        out.extend_from_slice(&r.push(chunk, false));
    }
    out.extend_from_slice(&r.push(&[], true));

    let ratio = (out.len() as f64) / (out_sr as f64);
    assert!((ratio - 1.0).abs() < 0.005, "unexpected resampled duration {ratio}");
    // Verify interior signal energy and zero NaNs
    let interior = &out[500..out.len() - 500];
    let rms = (interior.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
        / interior.len() as f64)
        .sqrt();
    // Sine wave of amplitude 0.5 has RMS = 0.5 / sqrt(2) ~= 0.3535
    assert!((rms - 0.3535).abs() < 0.02, "unexpected resampled RMS {rms}");
}

#[test]
fn stateful_depthwise_conv_matches_full_sequence_exact() {
    let profile = DeviceProfile::probe();
    let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));
    let channels = 8usize;
    let kernel = 7usize;
    let dilation = 3usize;
    let dw = DepthwiseCausalConv1d {
        weight_kc: (0..kernel * channels)
            .map(|i| ((i as f32) * 0.17).sin() * 0.3)
            .collect(),
        bias: (0..channels).map(|c| (c as f32) * 0.05 - 0.1).collect(),
        channels,
        kernel,
        dilation,
    };

    let t_total = 36usize;
    let inp: Vec<f32> = (0..t_total * channels)
        .map(|i| ((i as f32) * 0.13).cos())
        .collect();

    // Full sequence in one call
    let mut hist_full = vec![0.0f32; dw.left_pad() * channels];
    let mut out_full = vec![0.0f32; t_total * channels];
    dw.forward_stateful(&pool, &inp, t_total, &mut hist_full, &mut out_full);

    // Streamed 4 frames at a time
    let mut hist_stream = vec![0.0f32; dw.left_pad() * channels];
    let mut out_stream = vec![0.0f32; t_total * channels];
    for chunk_idx in 0..(t_total / 4) {
        let s = chunk_idx * 4 * channels;
        let e = (chunk_idx + 1) * 4 * channels;
        dw.forward_stateful(
            &pool,
            &inp[s..e],
            4,
            &mut hist_stream,
            &mut out_stream[s..e],
        );
    }

    let max_err = out_full
        .iter()
        .zip(out_stream.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-6, "stateful depthwise conv diverged: {max_err}");
}

#[test]
fn stateful_transconv_and_final_conv_match_full_sequence_exact() {
    let profile = DeviceProfile::probe();
    let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));

    // 1. CausalTransConv1d (c_in=6, c_out=4, stride=3, kernel=6)
    let c_in = 6usize;
    let c_out = 4usize;
    let stride = 3usize;
    let kernel = 2 * stride;
    let w_f32: Vec<f32> = (0..c_in * c_out * kernel)
        .map(|i| ((i as f32) * 0.19).sin() * 0.25)
        .collect();
    let w_bytes: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bias: Vec<f32> = (0..c_out).map(|c| (c as f32) * 0.07 - 0.1).collect();
    let tc = CausalTransConv1d {
        weight: Some(FloatWeightView {
            dtype: QuantDType::F32,
            bytes: &w_bytes,
            shape: [c_in, c_out, kernel, 0],
            ndim: 3,
        }),
        taps_mmap_f16: None,
        taps_f16: None,
        taps_i8: None,
        bias,
        c_in,
        c_out,
        kernel,
        stride,
    };

    let t_in = 12usize;
    let inp: Vec<f32> = (0..t_in * c_in)
        .map(|i| ((i as f32) * 0.11).cos())
        .collect();

    let mut prev_full = vec![0.0f32; c_in];
    let mut has_prev_full = false;
    let mut wf16 = Vec::new();
    let mut wf32 = Vec::new();
    let mut aq8 = Vec::new();
    let mut asc = Vec::new();
    let mut out_full = vec![0.0f32; t_in * stride * c_out];
    tc.forward_stateful(
        &pool,
        &inp,
        t_in,
        &mut TransConvState {
            prev_frame: &mut prev_full,
            has_prev: &mut has_prev_full,
            w_f16_buf: &mut wf16,
            w_f32_buf: &mut wf32,
            a_q8_buf: &mut aq8,
            a_sc_buf: &mut asc,
        },
        &mut out_full,
    );

    let mut prev_stream = vec![0.0f32; c_in];
    let mut has_prev_stream = false;
    let mut out_stream = vec![0.0f32; t_in * stride * c_out];
    for chunk_idx in 0..(t_in / 4) {
        let in_s = chunk_idx * 4 * c_in;
        let in_e = (chunk_idx + 1) * 4 * c_in;
        let out_s = chunk_idx * 4 * stride * c_out;
        let out_e = (chunk_idx + 1) * 4 * stride * c_out;
        tc.forward_stateful(
            &pool,
            &inp[in_s..in_e],
            4,
            &mut TransConvState {
                prev_frame: &mut prev_stream,
                has_prev: &mut has_prev_stream,
                w_f16_buf: &mut wf16,
                w_f32_buf: &mut wf32,
                a_q8_buf: &mut aq8,
                a_sc_buf: &mut asc,
            },
            &mut out_stream[out_s..out_e],
        );
    }

    let max_err_tc = out_full
        .iter()
        .zip(out_stream.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err_tc < 1e-5, "stateful transconv diverged: {max_err_tc}");

    // 2. FinalAudioConv1d + tanh (c_in=4, kernel=7)
    let fc = FinalAudioConv1d {
        weight_kc: (0..7 * c_out)
            .map(|i| ((i as f32) * 0.23).cos() * 0.2)
            .collect(),
        bias: 0.05,
        c_in: c_out,
        kernel: 7,
    };
    let t_out = t_in * stride;
    let mut h_full = vec![0.0f32; fc.left_pad() * c_out];
    let mut a_full = vec![0.0f32; t_out];
    fc.forward_stateful_tanh(&pool, &out_full, t_out, &mut h_full, &mut a_full);

    let mut h_stream = vec![0.0f32; fc.left_pad() * c_out];
    let mut a_stream = vec![0.0f32; t_out];
    for chunk_idx in 0..(t_out / 12) {
        let s = chunk_idx * 12;
        let e = s + 12;
        fc.forward_stateful_tanh(
            &pool,
            &out_full[s * c_out..e * c_out],
            12,
            &mut h_stream,
            &mut a_stream[s..e],
        );
    }

    let max_err_fc = a_full
        .iter()
        .zip(a_stream.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err_fc < 1e-6, "stateful final conv diverged: {max_err_fc}");

    // 3. Multi-threaded FinalAudioConv1d regression with t_len = 257 (> grain 256, closes P0-2 test gap)
    let t_par = 257usize;
    let inp_par: Vec<f32> = (0..t_par * c_out)
        .map(|i| ((i as f32) * 0.07).sin() * 0.5)
        .collect();
    let single_pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(1));
    let mut h_single = vec![0.0f32; fc.left_pad() * c_out];
    let mut out_single = vec![0.0f32; t_par];
    fc.forward_stateful_tanh(&single_pool, &inp_par, t_par, &mut h_single, &mut out_single);

    let mut h_par = vec![0.0f32; fc.left_pad() * c_out];
    let mut out_par = vec![0.0f32; t_par];
    fc.forward_stateful_tanh(&pool, &inp_par, t_par, &mut h_par, &mut out_par);

    let max_err_par = out_single
        .iter()
        .zip(out_par.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err_par < 1e-6, "parallel final conv (t=257) diverged: {max_err_par}");
    assert_eq!(h_single, h_par);
}

#[test]
fn audio_vae_decode_chunk_stateful_rejects_mismatched_inputs_and_state() {
    let profile = DeviceProfile::probe();
    let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(1));
    let cancel = CancelToken::new();

    let latent_dim = 4usize;
    let pw_w: Vec<f32> = vec![0.1f32; latent_dim * latent_dim];
    let pw_bytes: Vec<u8> = pw_w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let decoder = AudioVaeDecoder {
        sample_rate: 44_100,
        latent_dim,
        hop_length: 1,
        decoder_rates: Vec::new(),
        init_dw: DepthwiseCausalConv1d {
            weight_kc: vec![0.1f32; latent_dim * 3],
            bias: vec![0.0f32; latent_dim],
            channels: latent_dim,
            kernel: 3,
            dilation: 1,
        },
        init_pw: PointwiseConv1d {
            weight: FloatWeightView {
                dtype: QuantDType::F32,
                bytes: &pw_bytes,
                shape: [latent_dim, latent_dim, 1, 0],
                ndim: 3,
            },
            packed_i8: None,
            bias: vec![0.0f32; latent_dim],
            c_in: latent_dim,
            c_out: latent_dim,
        },
        blocks: Vec::new(),
        final_act: Snake1dParams {
            alpha: vec![1.0f32; latent_dim],
            inv_alpha: vec![1.0f32; latent_dim],
        },
        final_conv: FinalAudioConv1d {
            weight_kc: vec![0.1f32; 3 * latent_dim],
            bias: 0.0,
            c_in: latent_dim,
            kernel: 3,
        },
    };

    let mut state = decoder.new_stream_state();

    // Empty t_frames=0 with empty slice is valid no-op
    assert!(decoder
        .decode_chunk_stateful(&pool, &mut state, &[], 0, &cancel)
        .expect("empty chunk ok")
        .is_empty());

    // Mismatched latents length must return InvalidArgument in Release builds too (P0-3)
    let err_short = decoder
        .decode_chunk_stateful(&pool, &mut state, &[0.0f32; 3], 1, &cancel)
        .unwrap_err();
    assert!(matches!(err_short, TtsError::InvalidArgument(_)));

    let err_overflow = decoder
        .decode_chunk_stateful(&pool, &mut state, &[], usize::MAX, &cancel)
        .unwrap_err();
    assert!(matches!(err_overflow, TtsError::InvalidArgument(_)));

    // Corrupted / foreign AudioVaeStreamState must return InvalidArgument
    state.init_dw_hist.pop();
    let err_state = decoder
        .decode_chunk_stateful(&pool, &mut state, &[0.0f32; 4], 1, &cancel)
        .unwrap_err();
    assert!(matches!(err_state, TtsError::InvalidArgument(_)));
}

#[test]
fn long_rope_table_applies_ext_factors_and_preserves_norm() {
    let head_dim = 64usize;
    let factors: Vec<f32> = (0..32).map(|i| 1.0 + (i as f32) * 0.5).collect();
    let rope = LongRopeTable::new(head_dim, 16, 10_000.0, 32768, 32768, &factors);
    let orig: Vec<f32> = (0..2 * head_dim).map(|i| ((i as f32) * 0.13).sin()).collect();
    let norm_before: f32 = orig.iter().map(|v| v * v).sum::<f32>().sqrt();
    let mut rot = orig.clone();
    rope.apply_inplace(&mut rot, 2, 7);
    let norm_after: f32 = rot.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm_before - norm_after).abs() < 1e-4);
    // Position 0 must be identity
    let mut rot0 = orig.clone();
    rope.apply_inplace(&mut rot0, 2, 0);
    let err0 = orig
        .iter()
        .zip(rot0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err0 < 1e-6);
}

#[test]
fn mini_cpm_decode_step_batch_matches_single_lane() {
    use voice_hal::quant::{CanonicalQ8G32, DEFAULT_GROUP_SIZE};
    use voice_hal::RepackedQ4Matrix;

    let profile = DeviceProfile::probe();
    let isa = profile.isa_tier;
    let backend = KleidiCpuBackend::new(isa);
    let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));
    let arena = StaticArena::new(4 * 1024 * 1024);
    let cpu = CpuBackend::new(&backend, &pool, &arena);
    let cancel = CancelToken::new();

    // Small realistic GQA MiniCPM-4 dimensions (divisible by 32 for Q4/Q8 g32)
    let num_layers = 2usize;
    let h = 64usize;
    let inter = 128usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 16usize; // q_dim = 64, kv_dim = 32
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

    let make_w = |rows: usize, cols: usize, salt: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i * 17 + salt * 31) % 97) as f32 - 48.0) / 180.0)
            .collect()
    };

    // Build mixed Q4/Q8 weights for 2 layers (matching real VoxCPM2 layout: v/down Q8, rest Q4)
    let mut q_mats = Vec::new();
    let mut k_mats = Vec::new();
    let mut v_mats = Vec::new();
    let mut o_mats = Vec::new();
    let mut gate_mats = Vec::new();
    let mut up_mats = Vec::new();
    let mut down_mats = Vec::new();

    for l in 0..num_layers {
        let s = l * 100 + 1;
        q_mats.push(RepackedQ4Matrix::quantize_and_repack(isa, &make_w(q_dim, h, s), q_dim, h, None).unwrap());
        k_mats.push(RepackedQ4Matrix::quantize_and_repack(isa, &make_w(kv_dim, h, s + 1), kv_dim, h, None).unwrap());
        v_mats.push(CanonicalQ8G32::quantize_from_f32(&make_w(kv_dim, h, s + 2), kv_dim, h, DEFAULT_GROUP_SIZE));
        o_mats.push(RepackedQ4Matrix::quantize_and_repack(isa, &make_w(h, q_dim, s + 3), h, q_dim, None).unwrap());
        gate_mats.push(RepackedQ4Matrix::quantize_and_repack(isa, &make_w(inter, h, s + 4), inter, h, None).unwrap());
        up_mats.push(RepackedQ4Matrix::quantize_and_repack(isa, &make_w(inter, h, s + 5), inter, h, None).unwrap());
        down_mats.push(CanonicalQ8G32::quantize_from_f32(&make_w(h, inter, s + 6), h, inter, DEFAULT_GROUP_SIZE));
    }

    let factors = vec![1.0f32; head_dim / 2];
    let rope = LongRopeTable::new(head_dim, 64, 10_000.0, 32768, 32768, &factors);

    for use_rope in [true, false] {
        let layers: Vec<MiniCpmBlock<'_>> = (0..num_layers)
            .map(|l| MiniCpmBlock {
                input_norm: (0..h).map(|i| 0.8 + (i as f32) * 0.005 + (l as f32) * 0.05).collect(),
                post_attn_norm: (0..h).map(|i| 0.9 + (i as f32) * 0.004).collect(),
                q_proj: LinearWeight::Q4(q_mats[l].as_view()),
                k_proj: LinearWeight::Q4(k_mats[l].as_view()),
                v_proj: LinearWeight::Q8(v_mats[l].as_view()),
                o_proj: LinearWeight::Q4(o_mats[l].as_view()),
                gate_proj: LinearWeight::Q4(gate_mats[l].as_view()),
                up_proj: LinearWeight::Q4(up_mats[l].as_view()),
                down_proj: LinearWeight::Q8(down_mats[l].as_view()),
            })
            .collect();

        let backbone = MiniCpmBackbone {
            observed: None,
            layers,
            final_norm: (0..h).map(|i| 1.0 + (i as f32) * 0.002).collect(),
            hidden_size: h,
            intermediate_size: inter,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_eps: 1e-5,
            residual_scale: 1.4 / (num_layers as f32).sqrt(),
            use_rope,
        };

        // 4 lanes with 4 DIFFERENT prompt lengths!
        let prompt_lens = [3usize, 5, 2, 7];
        let mut single_kvs: Vec<KvCache> = (0..4)
            .map(|_| KvCache::new(num_layers, kv_dim, 32))
            .collect();
        let mut batch_kvs: Vec<KvCache> = (0..4)
            .map(|_| KvCache::new(num_layers, kv_dim, 32))
            .collect();
        let mut scratch = MiniCpmScratch::default();

        for (b, _plen) in prompt_lens.iter().enumerate() {
            let prompt_in: Vec<f32> = (0.._plen * h)
                .map(|i| ((i as f32 + (b as f32) * 13.0) * 0.17).sin() * 0.6)
                .collect();
            let mut h_s = prompt_in.clone();
            backbone
                .forward_prefill_causal(&cpu, &rope, &mut h_s, &mut single_kvs[b], &mut scratch, &cancel)
                .unwrap();
            let mut h_b = prompt_in;
            backbone
                .forward_prefill_causal(&cpu, &rope, &mut h_b, &mut batch_kvs[b], &mut scratch, &cancel)
                .unwrap();
        }

        // Exercise full B=4, then compacted B=3 (lane 1 finished), then compacted B=2 (lane 0 finished)
        let active_schedule: [&[usize]; 3] = [&[0, 1, 2, 3], &[0, 2, 3], &[2, 3]];
        for (step, active) in active_schedule.iter().enumerate() {
            let m = active.len();
            let mut batch_in = vec![0.0f32; m * h];
            let mut single_outs = vec![0.0f32; m * h];
            for (a, &lane) in active.iter().enumerate() {
                let row = &mut batch_in[a * h..(a + 1) * h];
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = (((step * 19 + lane * 37 + j * 7) as f32) * 0.11).cos() * 0.8;
                }
                let pos = single_kvs[lane].len();
                backbone
                    .forward_step_causal(
                        &cpu,
                        &rope,
                        row,
                        &mut single_outs[a * h..(a + 1) * h],
                        &mut CausalStepCtx {
                            pos,
                            kv_cache: &mut single_kvs[lane],
                            scratch: &mut scratch,
                        },
                        &cancel,
                    )
                    .unwrap();
            }

            let mut batch_outs = vec![0.0f32; m * h];
            backbone
                .decode_step_batch(
                    &cpu,
                    &rope,
                    &batch_in,
                    &mut batch_outs,
                    &mut BatchDecodeCtx {
                        active_lanes: active,
                        kv_caches: &mut batch_kvs,
                        scratch: &mut scratch,
                    },
                    &cancel,
                )
                .unwrap();

            let max_diff = single_outs
                .iter()
                .zip(batch_outs.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "decode_step_batch diverged from single-lane (use_rope={use_rope}, step={step}, active={active:?}): max_diff={max_diff}"
            );
            for &lane in *active {
                assert_eq!(single_kvs[lane].len(), batch_kvs[lane].len());
            }
        }
    }
}

#[test]
fn voxcpm_loc_enc_batch_matches_single_lane() {
    use voice_hal::quant::{CanonicalQ8G32, DEFAULT_GROUP_SIZE};
    use voice_hal::RepackedQ4Matrix;

    let profile = DeviceProfile::probe();
    let isa = profile.isa_tier;
    let backend = KleidiCpuBackend::new(isa);
    let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));
    let arena = StaticArena::new(4 * 1024 * 1024);
    let cpu = CpuBackend::new(&backend, &pool, &arena);
    let cancel = CancelToken::new();

    let h = 64usize;
    let lm_h = 64usize;
    let inter = 128usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 16usize;
    let p = 4usize;
    let d = 32usize;
    let pd = p * d;

    let make_w = |rows: usize, cols: usize, salt: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i * 13 + salt * 29) % 89) as f32 - 44.0) / 160.0)
            .collect()
    };

    let in_w = RepackedQ4Matrix::quantize_and_repack(isa, &make_w(h, d, 1), h, d, None).unwrap();
    let out_w = RepackedQ4Matrix::quantize_and_repack(isa, &make_w(lm_h, h, 2), lm_h, h, None).unwrap();
    let q_w = RepackedQ4Matrix::quantize_and_repack(isa, &make_w(h, h, 3), h, h, None).unwrap();
    let k_w = RepackedQ4Matrix::quantize_and_repack(isa, &make_w(32, h, 4), 32, h, None).unwrap();
    let v_w = CanonicalQ8G32::quantize_from_f32(&make_w(32, h, 5), 32, h, DEFAULT_GROUP_SIZE);
    let o_w = RepackedQ4Matrix::quantize_and_repack(isa, &make_w(h, h, 6), h, h, None).unwrap();
    let gate_w = RepackedQ4Matrix::quantize_and_repack(isa, &make_w(inter, h, 7), inter, h, None).unwrap();
    let up_w = RepackedQ4Matrix::quantize_and_repack(isa, &make_w(inter, h, 8), inter, h, None).unwrap();
    let down_w = CanonicalQ8G32::quantize_from_f32(&make_w(h, inter, 9), h, inter, DEFAULT_GROUP_SIZE);

    let loc_enc = VoxCpmLocEnc {
        special_token: (0..h).map(|i| (i as f32 * 0.09).sin() * 0.2).collect(),
        in_proj: BiasedLinear {
            weight: LinearWeight::Q4(in_w.as_view()),
            bias: vec![0.02; h],
        },
        encoder: MiniCpmBackbone {
            observed: None,
            layers: vec![MiniCpmBlock {
                input_norm: vec![1.0; h],
                post_attn_norm: vec![1.0; h],
                q_proj: LinearWeight::Q4(q_w.as_view()),
                k_proj: LinearWeight::Q4(k_w.as_view()),
                v_proj: LinearWeight::Q8(v_w.as_view()),
                o_proj: LinearWeight::Q4(o_w.as_view()),
                gate_proj: LinearWeight::Q4(gate_w.as_view()),
                up_proj: LinearWeight::Q4(up_w.as_view()),
                down_proj: LinearWeight::Q8(down_w.as_view()),
            }],
            final_norm: vec![1.0; h],
            hidden_size: h,
            intermediate_size: inter,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_eps: 1e-5,
            residual_scale: 1.0,
            use_rope: true,
        },
        enc_to_lm_proj: BiasedLinear {
            weight: LinearWeight::Q4(out_w.as_view()),
            bias: vec![-0.01; lm_h],
        },
        patch_size: p,
        feat_dim: d,
    };

    let factors = vec![1.0f32; head_dim / 2];
    let rope = LongRopeTable::new(head_dim, 32, 10_000.0, 32768, 32768, &factors);
    let patches: Vec<f32> = (0..4 * pd)
        .map(|i| ((i as f32) * 0.13).sin() * 0.7)
        .collect();

    let mut scratch = MiniCpmScratch::default();
    let mut seq_single = vec![0.0f32; (1 + p) * h];
    let mut out_single = vec![0.0f32; 4 * lm_h];
    for b in 0..4 {
        let mut single_bufs = LocEncBuffers {
            seq_buf: &mut seq_single,
            cls_buf: &mut [],
            scratch: &mut scratch,
        };
        loc_enc
            .encode_patch(
                &cpu,
                &rope,
                &patches[b * pd..(b + 1) * pd],
                &mut single_bufs,
                &mut out_single[b * lm_h..(b + 1) * lm_h],
                &cancel,
            )
            .unwrap();
    }

    let mut seq_batch = vec![0.0f32; 4 * (1 + p) * h];
    let mut cls_batch = vec![0.0f32; 4 * h];
    let mut out_batch = vec![0.0f32; 4 * lm_h];
    let mut batch_bufs = LocEncBuffers {
        seq_buf: &mut seq_batch,
        cls_buf: &mut cls_batch,
        scratch: &mut scratch,
    };
    loc_enc
        .encode_patches_batch(&cpu, &rope, &patches, &mut batch_bufs, &mut out_batch, &cancel)
        .unwrap();

    let max_diff = out_single
        .iter()
        .zip(out_batch.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "encode_patches_batch diverged from single-lane: max_diff={max_diff}"
    );
}

#[test]
fn tokenizer_after_control_omits_leading_sp_and_prefix_hash_tracks_control_tokens() {
    let json = r#"{
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true},
            {"id": 2, "content": "</s>", "special": true},
            {"id": 101, "content": "<|audio_start|>", "special": true},
            {"id": 104, "content": "<|ref_audio_end|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "byte_fallback": true,
            "fuse_unk": true,
            "vocab": {
                "<unk>": 0, "</s>": 2, "<|audio_start|>": 101, "<|ref_audio_end|>": 104,
                "▁": 10, "(": 30, ")": 31, "▁(": 32,
                "快": 33, "你": 11, "好": 12, "▁你": 13,
                "<0xF0>": 40, "<0x9F>": 41, "<0x98>": 42, "<0x80>": 43
            },
            "merges": ["▁ (", "▁ 你"]
        }
    }"#;
    // Byte fallback is enabled only for complete vocabularies.
    let mut fixture: serde_json::Value = serde_json::from_str(json).unwrap();
    for byte in 0..256 {
        fixture["model"]["vocab"][format!("<0x{byte:02X}>")] = (200 + byte).into();
    }
    let json = fixture.to_string();
    let tok = VoxCpmTokenizer::from_json_bytes(json.as_bytes()).expect("parse tokenizer");
    let full = tok.encode("(快)你好");
    let mut split = tok.encode_control_tag("快");
    let (after, after_len) = tok.encode_tts_prompt_after_control("你好");
    assert_eq!(after.last().copied(), Some(VOXCPM15_AUDIO_START_TOKEN));
    assert_eq!(after_len, after.len() - 1);
    split.extend_from_slice(&after[..after_len]);
    assert_eq!(split, full);

    // Special tokens must NEVER be injected via control prompts.
    let injected = tok.encode_control_tag("<|audio_start|><|ref_audio_end|></s>快");
    assert!(!injected.is_empty());
    assert!(!injected.contains(&2));
    assert!(!injected.contains(&101));
    assert!(!injected.contains(&104));
    assert_eq!(injected.first().copied(), Some(32)); // ▁(
    assert_eq!(injected.last().copied(), Some(31)); // )

    // Full 64-char CJK prompt fits untruncated within MAX_CONTROL_PROMPT_TOKENS (80).
    let long = "快".repeat(voice_models::style::MAX_CONTROL_PROMPT_CHARS);
    let encoded = tok.encode_control_tag(&long);
    assert_eq!(encoded.len(), long.chars().count() + 2);
    assert_eq!(encoded.first().copied(), Some(32)); // ▁(
    assert_eq!(encoded.last().copied(), Some(31)); // )

    // Pathological 4-byte UTF-8 byte-fallback emojis truncate cleanly with balanced parens
    // under both the full budget (80) and the 256-slot HTP delivery budget (48).
    let emojis = "😀".repeat(32);
    let capped_full = tok.encode_control_tag(&emojis);
    assert!(!capped_full.is_empty());
    assert!(capped_full.len() <= voice_models::style::MAX_CONTROL_PROMPT_TOKENS);
    assert_eq!(capped_full.first().copied(), Some(32));
    assert_eq!(capped_full.last().copied(), Some(31));

    let capped_256 = tok.encode_control_tag_with_budget(
        &emojis,
        voice_models::style::MAX_COMPACT_DELIVERY_PROMPT_TOKENS,
    );
    assert!(!capped_256.is_empty());
    assert!(capped_256.len() <= voice_models::style::MAX_COMPACT_DELIVERY_PROMPT_TOKENS);
    assert_eq!(capped_256.first().copied(), Some(32));
    assert_eq!(capped_256.last().copied(), Some(31));
    let worst_case_256_prefix = VOXCPM2_REF_PREFIX_MAX_PATCHES + 2 + capped_256.len();
    assert!(
        worst_case_256_prefix <= 80,
        "256-slot HTP delivery prefix_len too large: {worst_case_256_prefix}"
    );

    // Combined 256-slot HTP prefill test: even when a 60-char out-of-vocab CJK sentence expands
    // to 180 byte-fallback tokens alongside a 46-char control prompt, dynamic headroom budgeting
    // shrinks/drops control tokens so prefill never overflows 256 slots.
    let gen_cfg = VoxCpmGenerateConfig::default();
    let long_ctrl = "快".repeat(46);
    let oov_60 = "测".repeat(60); // 60 * 3 UTF-8 bytes = 180 byte-fallback tokens
    let (ctrl_oov, tgt_oov, tgt_len_oov) = resolve_ref_controlled_prompt_tokens(
        &tok,
        VOXCPM2_REF_PREFIX_MAX_PATCHES,
        &oov_60,
        Some(&long_ctrl),
        4096,
        Some(256),
    );
    assert!(ctrl_oov.is_empty(), "oversized sentence must drop control prefix");
    let oov_prefill = VOXCPM2_REF_PREFIX_MAX_PATCHES + 2 + ctrl_oov.len() + tgt_oov.len();
    assert!(oov_prefill < 256, "oov prefill overflowed 256: {oov_prefill}");
    assert!(compute_prefill_effective_max_len(oov_prefill, tgt_len_oov, &gen_cfg, 4096, Some(256)).is_ok());

    // Mid-size byte-fallback sentence (~140 target tokens) shrinks control cleanly while keeping
    // at least MIN_HTP_CONTROL_DECODE_HEADROOM (64) decode slots.
    let oov_46 = "测".repeat(46); // 138 byte-fallback tokens + 1 audio_start = 139
    let (ctrl_mid, tgt_mid, tgt_len_mid) = resolve_ref_controlled_prompt_tokens(
        &tok,
        VOXCPM2_REF_PREFIX_MAX_PATCHES,
        &oov_46,
        Some(&long_ctrl),
        4096,
        Some(256),
    );
    assert!(!ctrl_mid.is_empty());
    assert_eq!(ctrl_mid.first().copied(), Some(32));
    assert_eq!(ctrl_mid.last().copied(), Some(31));
    let mid_prefill = VOXCPM2_REF_PREFIX_MAX_PATCHES + 2 + ctrl_mid.len() + tgt_mid.len();
    assert!(
        mid_prefill + MIN_HTP_CONTROL_DECODE_HEADROOM <= 256,
        "mid prefill starved decode headroom: {mid_prefill}"
    );
    assert!(compute_prefill_effective_max_len(mid_prefill, tgt_len_mid, &gen_cfg, 4096, Some(256)).is_ok());

    // Normal short sentence preserves the full 48-token compact delivery control budget on KV=256.
    let (ctrl_short, _, _) = resolve_ref_controlled_prompt_tokens(
        &tok,
        VOXCPM2_REF_PREFIX_MAX_PATCHES,
        "你好",
        Some(&long_ctrl),
        4096,
        Some(256),
    );
    assert_eq!(ctrl_short.len(), voice_models::style::MAX_COMPACT_DELIVERY_PROMPT_TOKENS);

    // Prefix hash tracks control_tokens so switching presets always forces KV cache invalidation,
    // while identical (ref_patches, control_tokens) deterministically hits.
    let ref_patches = vec![vec![0.25f32, -0.5, 0.75]];
    let ctrl_fast = tok.encode_control_tag("快");
    let ctrl_none: Vec<u32> = Vec::new();
    let h_none = hash_ref_audio_prefix(&ref_patches, &ctrl_none);
    let h_fast = hash_ref_audio_prefix(&ref_patches, &ctrl_fast);
    let h_other = hash_ref_audio_prefix(&ref_patches, &[32, 11, 31]);
    assert_ne!(h_none, h_fast);
    assert_ne!(h_fast, h_other);
    assert_eq!(h_fast, hash_ref_audio_prefix(&ref_patches, &ctrl_fast));
}

#[test]
fn normal_synthesis_preserves_builtin_anchor_and_voice_design_preview_avoids_double_application() {
    use pipeline::{
        select_sentence_control_for_mode, snapshot_voice_prompt,
        VoiceAnchorMode,
    };

    let tok = VoxCpmTokenizer::from_json_bytes(
        br#"{"model":{"type":"BPE","vocab":{"<unk>":0},"merges":[]}}"#,
    )
    .unwrap();
    let shared = VoxCpmSharedCache::with_tokenizer(tok);
    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "VoxCPM2 默认音色".into(),
        language_tag: "zh-CN".into(),
        preview_text: "夜色如墨，风穿过青石长街。".into(),
    }];
    let custom_id = "custom_0123456789abcdef";
    let custom_voices = std::sync::RwLock::new(vec![voice_models::voice_store::StoredVoiceMeta {
        schema_version: voice_models::voice_store::ANCHOR_SCHEMA_VERSION,
        origin: Default::default(),
        voice_id: custom_id.into(),
        display_name: "设计角色".into(),
        language_tag: "zh-CN".into(),
        preview_text: "测试".into(),
        created_at_ms: 1,
        transcript: None,
    }]);

    let make_prompt = |val: f32| VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![val; 8]; 12],
        cached_feat_embeds: None,
    };
    shared
        .publish_prompt("voxcpm_default", make_prompt(0.25))
        .expect("publish base anchor");
    shared.set_prompt(custom_id, make_prompt(0.75));

    // 1. Normal synthesis (`LockedVoice`) with ANY built-in style preset MUST keep `"voxcpm_default"`
    //    and reuse the locked base anchor (never bypassing into an isolated cold-start key).
    for preset in [
        "语速偏快，自然流畅",
        "语速很快，紧凑利落",
        "沉稳克制，语调低沉舒缓",
        "温柔舒缓，娓娓道来",
    ] {
        let (key, snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            VoiceAnchorMode::LockedVoice,
            Some(preset),
        )
        .expect("normal built-in preset must resolve");
        assert_eq!(key, "voxcpm_default");
        assert_eq!(snap.expect("base anchor hit").1.prompt_patches[0][0], 0.25);
        // Delivery modulation still passes through under LockedVoice.
        assert_eq!(
            select_sentence_control_for_mode(
                VoiceAnchorMode::LockedVoice,
                false,
                Some(preset),
            ),
            Some(preset.to_owned())
        );
    }

    // The design instruction belongs to anchor generation only, even on the first sentence.
    let design_desc = "年轻甜美少女，嗓音清脆软萌";
    let (design_key, cold_snap) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::VoiceDesignPreview,
        Some(design_desc),
    )
    .expect("voice design preview must resolve");
    assert!(is_style_prompt_cache_key(&design_key));
    assert!(cold_snap.is_none());
    assert_eq!(
        select_sentence_control_for_mode(
            VoiceAnchorMode::VoiceDesignPreview,
            false,
            Some(design_desc),
        ),
        None
    );

    // Warm VoiceDesignPreview cache hit still suppresses double-application and leaves base intact.
    shared
        .publish_prompt(&design_key, make_prompt(0.55))
        .expect("publish design preview anchor");
    let (warm_key, warm_snap) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::VoiceDesignPreview,
        Some(design_desc),
    )
    .expect("warm preview resolves");
    assert_eq!(warm_key, design_key);
    assert_eq!(warm_snap.expect("warm hit").1.prompt_patches[0][0], 0.55);
    assert_eq!(
        shared.get_prompt("voxcpm_default").unwrap().prompt_patches[0][0],
        0.25
    );

    // Custom voices under VoiceDesignPreview still key safely by custom_id.
    let (custom_key, custom_snap) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        custom_id,
        VoiceAnchorMode::VoiceDesignPreview,
        Some(design_desc),
    )
    .expect("custom voice resolves safely");
    assert_eq!(custom_key, custom_id);
    assert!(custom_snap.is_some());

}

#[test]
fn assess_anchor_waveform_health_detects_whisper_clipping_buzz_nonfinite_and_healthy() {
    use pipeline::assess_anchor_waveform_health;

    // 1. Empty slice -> unhealthy
    let empty = assess_anchor_waveform_health(&[]);
    assert!(!empty.is_healthy);
    assert_eq!(empty.sample_count, 0);

    // 2. Healthy -20 dBFS (~0.10 RMS) smooth 220 Hz sine at 48 kHz -> healthy
    let sr = 48_000.0f32;
    let amp = 0.10f32 * std::f32::consts::SQRT_2;
    let healthy_wave: Vec<f32> = (0..4800)
        .map(|i| amp * (2.0 * PI * 220.0 * (i as f32) / sr).sin())
        .collect();
    let h_ok = assess_anchor_waveform_health(&healthy_wave);
    assert!(h_ok.all_finite);
    assert!(h_ok.is_healthy, "expected healthy sine: {h_ok:?}");
    assert!((h_ok.rms - 0.10).abs() < 0.005);
    assert_eq!(h_ok.clip_count, 0);
    assert!(h_ok.high_jump_ratio < 1e-6);

    // 3. -40 dBFS whisper dud (amp=0.01 -> RMS ~0.007 < 0.025) -> unhealthy
    let whisper_wave: Vec<f32> = (0..4800)
        .map(|i| 0.01 * (2.0 * PI * 220.0 * (i as f32) / sr).sin())
        .collect();
    let h_whisper = assess_anchor_waveform_health(&whisper_wave);
    assert!(h_whisper.all_finite);
    assert!(!h_whisper.is_healthy, "whisper dud must fail health gate: {h_whisper:?}");
    assert!(h_whisper.rms < 0.025);

    // 4. Clipped waveform (peak >= 0.995 on > 0.1% samples) -> unhealthy
    let mut clipped_wave = healthy_wave.clone();
    for s in clipped_wave.iter_mut().take(20) {
        *s = 0.999;
    }
    let h_clip = assess_anchor_waveform_health(&clipped_wave);
    assert!(h_clip.all_finite);
    assert!(!h_clip.is_healthy, "clipped waveform must fail health gate: {h_clip:?}");
    assert_eq!(h_clip.clip_count, 20);
    assert!(h_clip.clip_ratio > 0.001);

    // 5. High-jump metallic crackle / buzz (alternating +/-0.45 -> |dx| = 0.90 > 0.35) -> unhealthy
    let buzz_wave: Vec<f32> = (0..4800)
        .map(|i| if i % 2 == 0 { 0.45 } else { -0.45 })
        .collect();
    let h_buzz = assess_anchor_waveform_health(&buzz_wave);
    assert!(h_buzz.all_finite);
    assert!(!h_buzz.is_healthy, "buzz waveform must fail health gate: {h_buzz:?}");
    assert!(h_buzz.high_jump_ratio > 0.99);

    // 6. NaN / Inf -> unhealthy and infinite penalty
    let mut nan_wave = healthy_wave.clone();
    nan_wave[100] = f32::NAN;
    let h_nan = assess_anchor_waveform_health(&nan_wave);
    assert!(!h_nan.all_finite);
    assert!(!h_nan.is_healthy);
    assert!(!h_nan.penalty_score().is_finite());

    let mut inf_wave = healthy_wave;
    inf_wave[200] = f32::NEG_INFINITY;
    let h_inf = assess_anchor_waveform_health(&inf_wave);
    assert!(!h_inf.all_finite);
    assert!(!h_inf.is_healthy);

    // Penalty ranking prefers mild whisper over heavy buzz/clipping for fail-open selection.
    assert!(h_whisper.penalty_score() < h_buzz.penalty_score());
}

#[test]
fn cancellation_does_not_poison_cpu_probes() {
    use voice_contract::{CancelToken, TtsError};
    use voice_runtime::observation::{Observation, Op, Probe};
    let obs = Observation::default();
    let _scope = obs.attach();
    obs.update(|s| s.catalog.cpu(&[Op::Enc, Op::Dit]));
    Probe::start(Op::Enc).record_error(&TtsError::Cancelled);
    let result = solve_cfm_euler_cfg(
        1,
        1,
        &[0.],
        1,
        2.,
        false,
        &mut [0.; 2],
        &mut [0.],
        &CancelToken::new(),
        |_, _, _, _| Err(TtsError::Cancelled),
    );
    assert!(matches!(result, Err(TtsError::Cancelled)));
    obs.update(|s| {
        for op in [Op::Enc, Op::Dit] {
            let m = s.metrics[op as usize];
            assert!(!m.failed);
            assert_eq!(m.calls, 0);
        }
    });
    Probe::start(Op::Enc).record_error(&TtsError::Internal("fault".into()));
    obs.update(|s| assert!(s.metrics[Op::Enc as usize].failed));
}

#[test]
fn distinguish_velocity_failure_from_euler_overflow() {
    use voice_runtime::observation::{Observation, Op};
    for (velocity, graph, latent) in [(f32::NAN, 1, 0), (f32::MAX, 0, 1)] {
        let obs = Observation::default();
        let _scope = obs.attach();
        let result = solve_cfm_euler_cfg(
            1,
            1,
            &[0.],
            1,
            2.,
            false,
            &mut [0.; 2],
            &mut [0.],
            &voice_contract::CancelToken::new(),
            |_, _, _, out| {
                out.copy_from_slice(&[velocity, 0.]);
                Ok(())
            },
        );
        assert!(result.is_err());
        obs.update(|s| {
            assert_eq!(s.metrics[Op::Dit as usize].bad, graph);
            assert_eq!(s.latent_bad, latent);
        });
    }
}

#[test]
fn thai_200char_paragraphs_stay_within_htp_256_prefill_with_headroom() {
    // Simulate MiniCPM-4 BPE vocab where only 12 Thai single chars exist natively and all other
    // Thai chars fall back to 3 UTF-8 bytes (<0xE0><0xB8><0xXX>).
    let mut vocab = vec![
        ("<unk>", 0),
        ("<s>", 1),
        ("</s>", 2),
        ("<|audio_start|>", 101),
        ("▁(", 32),
        ("(", 33),
        (")", 31),
        ("▁", 30),
        ("快", 40),
    ];
    let native_thai = [
        ("า", 200),
        ("น", 201),
        ("ร", 202),
        ("อ", 203),
        ("่", 204),
        ("ง", 205),
        ("ก", 206),
        ("เ", 207),
        ("้", 208),
        ("ั", 209),
        ("ม", 210),
        ("฿", 211),
    ];
    vocab.extend_from_slice(&native_thai);
    let byte_tokens: Vec<(String, u32)> = (0u8..=255)
        .enumerate()
        .map(|(i, b)| (format!("<0x{b:02X}>"), 300u32 + i as u32))
        .collect();
    let mut vocab_map = serde_json::Map::new();
    for (tok, id) in vocab {
        vocab_map.insert(tok.to_owned(), serde_json::json!(id));
    }
    for (tok, id) in byte_tokens {
        vocab_map.insert(tok, serde_json::json!(id));
    }
    let json = serde_json::json!({
        "model": {
            "type": "BPE",
            "byte_fallback": true,
            "vocab": vocab_map,
            "merges": []
        },
        "added_tokens": [
            {"id": 101, "content": "<|audio_start|>", "special": true}
        ],
        "normalizer": serde_json::Value::Null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
            ]
        },
        "post_processor": serde_json::Value::Null,
        "decoder": serde_json::Value::Null
    })
    .to_string();
    let tok = VoxCpmTokenizer::from_json_bytes(json.as_bytes()).expect("valid simulated tokenizer");
    // Verify REAL UTF-8 byte-fallback is active: leading `▁` (30) + uncached Thai `ส` (E0 B8 AA) -> 3 byte tokens.
    let s_tokens = tok.encode("ส");
    assert_eq!(
        s_tokens,
        vec![30, 300 + 0xE0, 300 + 0xB8, 300 + 0xAA],
        "expected leading `▁` + 3 byte-fallback tokens (<0xE0><0xB8><0xAA>) for uncached Thai `ส`, got {s_tokens:?}"
    );
    // Verify `▁` + `(` + 21 CJK + `)` = 24 control tokens.
    let ctrl_prompt = "快".repeat(21);
    assert_eq!(tok.encode_control_tag(&ctrl_prompt).len(), 24);

    let spaced_thai = "สายลมยามเย็นพัดผ่านถนนสายเงียบสงบ แสงอาทิตย์ลับขอบฟ้าอย่างอ่อนโยน ผู้คนต่างเดินกลับบ้านด้วยความสงบสุข และรอยยิ้มที่อบอุ่นในยามค่ำคืนอันงดงามแห่งฤดูหนาว เสียงคลื่นกระทบฝั่งเบาๆ เหมือนเสียงเพลงกล่อมโลกให้หลับใหลอย่างช้าๆ ตลอดทั้งคืนอันแสนยาวนาน";
    let spaceless_thai = spaced_thai.replace(' ', "");
    // Worst-case 100% non-vocab Thai string (every scalar = 3 UTF-8 byte-fallback tokens).
    let worst_case_thai = "ส".repeat(160);
    assert!(spaceless_thai.chars().count() >= 200);

    let gen_cfg = VoxCpmGenerateConfig::default();
    for (label, text) in [
        ("spaced", spaced_thai),
        ("spaceless", spaceless_thai.as_str()),
        ("worst_case_non_vocab", worst_case_thai.as_str()),
    ] {
        let b1_chunks = voice_models::text_frontend::split_sentences(text);
        let b4_chunks = voice_models::text_frontend::split_batch_segments(text);
        assert!(b1_chunks.len() >= 4, "{label}: expected multiple B=1 chunks");
        assert!(b4_chunks.len() >= 4, "{label}: expected multiple B=4 chunks");
        for (path_label, chunks) in [("B=1", &b1_chunks), ("B=4", &b4_chunks)] {
            for chunk in chunks {
                let (ctrl, tgt, tgt_len) = resolve_ref_controlled_prompt_tokens(
                    &tok,
                    VOXCPM2_REF_PREFIX_MAX_PATCHES,
                    chunk,
                    Some(&ctrl_prompt),
                    4096,
                    Some(256),
                );
                let prefill_len =
                    VOXCPM2_REF_PREFIX_MAX_PATCHES + 2 + ctrl.len() + tgt.len();
                assert!(
                    prefill_len + MIN_HTP_CONTROL_DECODE_HEADROOM <= 256,
                    "{label}/{path_label}: Thai chunk overflowed HTP 256 headroom: prefill_len={prefill_len} chunk={chunk:?}"
                );
                assert!(
                    compute_prefill_effective_max_len(prefill_len, tgt_len, &gen_cfg, 4096, Some(256)).is_ok(),
                    "{label}/{path_label}: compute_prefill_effective_max_len rejected chunk: prefill_len={prefill_len}"
                );
            }
        }
    }
}
