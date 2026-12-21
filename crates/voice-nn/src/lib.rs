//! Model-agnostic, container-agnostic atomic neural-network primitives and operator-level
//! [`ComputeBackend`] abstraction shared across Bellbird inference models.

pub mod attention;
pub mod backend;
pub mod conv;
pub mod embedding;
pub mod kv_cache;
pub mod linear;
pub mod prng;
pub mod rope;
pub mod tensor;

pub use attention::{axpy_128_bf16, axpy_128_f32, dot_128_bf16, dot_128_f32, gqa_attend_single};
pub use backend::{ComputeBackend, CpuBackend, PoolCpuBackend, Q4ComputeBackend};
pub use conv::{
    extract_trans_conv1d_tap_f16, snake_beta_inplace_time_major, snake_beta_time_major,
    DepthwiseCausalConv1d, Snake1dParams,
};
pub use embedding::EmbeddingTable;
pub use kv_cache::{HeadMajorBf16Kv, KvCache};
pub use linear::{BiasedLinear, LinearWeight};
pub use prng::{SplitMix64, SPLITMIX64_GAMMA};
pub use rope::{LongRopeTable, RopeTable};
pub use tensor::{bytes_as_slice, FloatWeightView, Pod};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::slice_as_bytes;
    use voice_contract::TtsError;
    use voice_hal::quant::{
        bf16_from_f32, bf16_to_f32, f16_from_f32, CanonicalQ8G32, QuantDType, DEFAULT_GROUP_SIZE,
    };
    use voice_hal::{
        ClusterRole, ClusterThreadPool, DeviceProfile, KleidiCpuBackend, RepackedQ4Matrix,
        StaticArena,
    };

    #[test]
    fn float_weight_view_from_raw_validates_and_decodes() {
        // F16 round-trip & aligned slice
        let f16_words = [
            f16_from_f32(1.0),
            f16_from_f32(-2.5),
            f16_from_f32(0.25),
            0x0000u16, // trailing padding ignored
        ];
        let f16_bytes = slice_as_bytes(&f16_words);
        let view = FloatWeightView::from_raw("w_f16", QuantDType::F16, f16_bytes, [3, 0, 0, 0], 1)
            .expect("valid f16 view");
        assert_eq!(view.num_elems(), 3);
        assert_eq!(view.as_f16_slice(), Some(&f16_words[..3]));
        assert!(view.as_f32_slice().is_none());
        assert!((view.get_f32(1) - (-2.5)).abs() < 1e-3);
        let mut decoded = [0.0f32; 3];
        view.decode_range(0, &mut decoded);
        assert!((decoded[0] - 1.0).abs() < 1e-3);
        assert!((decoded[1] - (-2.5)).abs() < 1e-3);
        assert!((decoded[2] - 0.25).abs() < 1e-3);

        // Misaligned subslice must reject zero-copy slice cleanly
        let unaligned = FloatWeightView::from_raw(
            "w_unaligned",
            QuantDType::F16,
            &f16_bytes[1..7],
            [3, 0, 0, 0],
            1,
        )
        .expect("raw view allows unaligned decode");
        assert!(unaligned.as_f16_slice().is_none());

        // BF16 decode
        let bf16_words = [bf16_from_f32(3.0), bf16_from_f32(-0.5)];
        let bf16_view = FloatWeightView::from_raw(
            "w_bf16",
            QuantDType::Bf16,
            slice_as_bytes(&bf16_words),
            [2, 0, 0, 0],
            1,
        )
        .expect("valid bf16 view");
        assert!(bf16_view.as_f16_slice().is_none());
        assert!(bf16_view.as_f32_slice().is_none());
        let mut bf_out = [0.0f32; 2];
        bf16_view.decode_range(0, &mut bf_out);
        assert!((bf_out[0] - 3.0).abs() < 1e-2);
        assert!((bf_out[1] - (-0.5)).abs() < 1e-2);

        // Reject unsupported dtype, overflow, zero-dim, truncation, and ndim > 4
        assert!(matches!(
            FloatWeightView::from_raw("q8", QuantDType::Q8_0G32, f16_bytes, [2, 0, 0, 0], 1),
            Err(TtsError::InvalidModel(_))
        ));
        for (shape, ndim) in [
            ([usize::MAX, 2, 0, 0], 2),
            ([usize::MAX / 2 + 1, 1, 0, 0], 2),
            ([4, 4, 0, 0], 2),
            ([0, 2, 0, 0], 2),
            ([2, 2, 2, 2], 5),
            ([2, 0, 0, 0], 0),
        ] {
            assert!(matches!(
                FloatWeightView::from_raw("bad", QuantDType::F16, &[0; 8], shape, ndim),
                Err(TtsError::InvalidModel(_))
            ));
        }
    }

    #[test]
    fn linear_weight_and_biased_linear_compute_backend_dispatch() {
        let profile = DeviceProfile::probe();
        let isa = profile.isa_tier;
        let kleidi = KleidiCpuBackend::new(isa);
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));
        let arena = StaticArena::new(2 * 1024 * 1024);
        let backend = CpuBackend::new(&kleidi, &pool, &arena);

        let n = 32usize;
        let k = 64usize;
        let m = 3usize;
        let weights: Vec<f32> = (0..n * k)
            .map(|i| (((i * 19 + 7) % 89) as f32 - 44.0) / 120.0)
            .collect();
        let lhs: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.13).sin() * 0.8)
            .collect();
        let bias: Vec<f32> = (0..n).map(|j| (j as f32) * 0.02 - 0.3).collect();

        // Scalar reference: dst[row, col] = dot(lhs[row], weights[col]) + bias[col]
        let mut ref_out = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = bias[col];
                for d in 0..k {
                    acc += lhs[row * k + d] * weights[col * k + d];
                }
                ref_out[row * n + col] = acc;
            }
        }

        // Q8 path
        let q8 = CanonicalQ8G32::quantize_from_f32(&weights, n, k, DEFAULT_GROUP_SIZE);
        let lw_q8 = LinearWeight::Q8(q8.as_view());
        assert!(lw_q8.matches(n, k));
        assert!(!lw_q8.matches(n + 1, k));
        assert!(matches!(
            BiasedLinear::new("bad_bias", lw_q8, vec![0.0; n - 1]),
            Err(TtsError::InvalidModel(_))
        ));
        let bl_q8 = BiasedLinear::new("q8_lin", lw_q8, bias.clone()).expect("valid q8 linear");
        let mut out_q8 = vec![0.0f32; m * n];
        bl_q8.forward(&backend, m, &lhs, &mut out_q8);
        let max_err_q8 = out_q8
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_q8 < 0.08, "Q8 BiasedLinear max_err={max_err_q8}");

        // Q4 path
        let q4 = RepackedQ4Matrix::quantize_and_repack(isa, &weights, n, k, None).unwrap();
        let lw_q4 = LinearWeight::Q4(q4.as_view());
        assert!(lw_q4.matches(n, k));
        let bl_q4 = BiasedLinear::new("q4_lin", lw_q4, bias).expect("valid q4 linear");
        let mut out_q4 = vec![0.0f32; m * n];
        bl_q4.forward(&backend, m, &lhs, &mut out_q4);
        let max_err_q4 = out_q4
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_q4 < 0.5, "Q4 BiasedLinear max_err={max_err_q4}");
    }

    #[test]
    fn pool_cpu_backend_executes_pool_ops_and_cpu_backend_adds_q4() {
        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(1));
        let pool_backend = PoolCpuBackend::new(&pool);

        // PoolCpuBackend executes Q8/FP/norm/activation ops without KleidiAI or StaticArena.
        let mut x = [1.0f32, -2.0, 3.0, -4.0];
        pool_backend.rmsnorm_inplace(&mut x, &[1.0; 4], 1e-5);
        assert!(x.iter().all(|v| v.is_finite()));

        // Full CpuBackend implements Q4ComputeBackend without Option/panic indirection.
        let kleidi = KleidiCpuBackend::new(profile.isa_tier);
        let arena = StaticArena::new(1024 * 1024);
        let full_backend = CpuBackend::new(&kleidi, &pool, &arena);
        let q4 = RepackedQ4Matrix::quantize_and_repack(
            profile.isa_tier,
            &vec![0.1f32; 32 * 32],
            32,
            32,
            None,
        )
        .unwrap();
        let mut dst = vec![0.0f32; 32];
        full_backend.matmul_q4_g32(1, &[0.1f32; 32], q4.as_view(), &mut dst);
        assert!(dst.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn embedding_table_strict_and_clamped_lookup() {
        // F16 table
        let rows = 3usize;
        let dim = 4usize;
        let vals: Vec<f32> = (0..rows * dim).map(|i| (i as f32) * 0.5 - 2.0).collect();
        let words: Vec<u16> = vals.iter().map(|&v| f16_from_f32(v)).collect();
        let bytes = slice_as_bytes(&words);

        assert!(matches!(
            EmbeddingTable::from_f16_bytes("empty", 0, dim, &[]),
            Err(TtsError::InvalidModel(_))
        ));
        assert!(matches!(
            EmbeddingTable::from_f16_bytes("trunc", rows, dim, &bytes[..bytes.len() - 2]),
            Err(TtsError::InvalidModel(_))
        ));

        let emb_f16 =
            EmbeddingTable::from_f16_bytes("f16_emb", rows, dim, bytes).expect("valid f16 emb");
        let mut dst = vec![0.0f32; dim];
        emb_f16.lookup(1, &mut dst).expect("valid row");
        for d in 0..dim {
            assert!((dst[d] - vals[dim + d]).abs() < 1e-2);
        }
        assert!(matches!(
            emb_f16.lookup(rows, &mut dst),
            Err(TtsError::InvalidArgument(_))
        ));
        assert!(matches!(
            emb_f16.lookup(0, &mut vec![0.0; dim - 1]),
            Err(TtsError::InvalidArgument(_))
        ));

        // Clamped scaled clamps OOB to last row
        emb_f16.lookup_clamped_scaled(99, 2.0, &mut dst);
        for d in 0..dim {
            assert!((dst[d] - vals[(rows - 1) * dim + d] * 2.0).abs() < 2e-2);
        }

        // Q8 table
        let q8_dim = 32usize;
        let q8_vals: Vec<f32> = (0..rows * q8_dim)
            .map(|i| ((i as f32) * 0.11).sin())
            .collect();
        let q8 = CanonicalQ8G32::quantize_from_f32(&q8_vals, rows, q8_dim, DEFAULT_GROUP_SIZE);
        let emb_q8 = EmbeddingTable::from_q8(q8.as_view());
        assert_eq!(emb_q8.rows(), rows);
        assert_eq!(emb_q8.dim(), q8_dim);
        let mut q8_dst = vec![0.0f32; q8_dim];
        emb_q8.lookup(2, &mut q8_dst).expect("valid q8 row");
        for d in 0..q8_dim {
            assert!((q8_dst[d] - q8_vals[2 * q8_dim + d]).abs() < 0.03);
        }
        assert!(matches!(
            emb_q8.lookup(rows, &mut q8_dst),
            Err(TtsError::InvalidArgument(_))
        ));
    }

    #[test]
    fn kv_cache_growth_write_truncate_and_reset() {
        let mut kv = KvCache::new(2, 4, 8);
        assert_eq!(kv.num_layers(), 2);
        assert_eq!(kv.kv_dim(), 4);
        assert!(kv.capacity() >= 64);
        assert!(kv.is_empty());

        kv.write_token(0, 0, &[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0]);
        kv.write_token(0, 1, &[9.0, 10.0, 11.0, 12.0], &[13.0, 14.0, 15.0, 16.0]);
        kv.advance(2);
        assert_eq!(kv.len(), 2);
        assert_eq!(kv.layer(0).0, &[1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0]);

        kv.truncate(1);
        assert_eq!(kv.len(), 1);
        assert_eq!(kv.layer(0).0, &[1.0, 2.0, 3.0, 4.0]);

        kv.ensure_capacity(130);
        assert!(kv.capacity() >= 130);
        assert_eq!(kv.layer(0).0, &[1.0, 2.0, 3.0, 4.0]);

        kv.set_len(129);
        assert_eq!(kv.len(), 129);
        kv.reset();
        assert!(kv.is_empty());
    }

    #[test]
    fn head_major_bf16_kv_validates_and_slices_per_head() {
        let len = 3usize;
        let kv_heads = 2usize;
        let head_dim = 4usize;
        let layer0_k: Vec<u16> = (0..(kv_heads * len * head_dim) as u16).collect();
        let layer0_v: Vec<u16> = (100..(100 + kv_heads * len * head_dim) as u16).collect();

        // Reject mismatched layer count or wrong element count
        assert!(matches!(
            HeadMajorBf16Kv::from_layers(len, kv_heads, head_dim, vec![layer0_k.clone()], vec![]),
            Err(TtsError::InvalidArgument(_))
        ));
        assert!(matches!(
            HeadMajorBf16Kv::from_layers(len, kv_heads, head_dim, vec![vec![0; 5]], vec![vec![0; 5]]),
            Err(TtsError::InvalidArgument(_))
        ));
        assert!(matches!(
            HeadMajorBf16Kv::from_layers(len, 0, head_dim, vec![], vec![]),
            Err(TtsError::InvalidArgument(_))
        ));

        let kv = HeadMajorBf16Kv::from_layers(
            len,
            kv_heads,
            head_dim,
            vec![layer0_k.clone()],
            vec![layer0_v.clone()],
        )
        .expect("valid HeadMajorBf16Kv");
        assert_eq!(kv.len(), len);
        assert_eq!(kv.num_layers(), 1);
        assert_eq!(kv.kv_heads(), kv_heads);
        assert_eq!(kv.head_dim(), head_dim);
        assert_eq!(kv.layer(0), (layer0_k.as_slice(), layer0_v.as_slice()));
        let (k1, v1) = kv.layer_head(0, 1);
        assert_eq!(k1, &layer0_k[len * head_dim..]);
        assert_eq!(v1, &layer0_v[len * head_dim..]);
    }

    #[test]
    fn long_rope_table_preserves_norm_and_fills_full_cos_sin() {
        let head_dim = 16usize;
        let factors = vec![1.0f32; head_dim / 2];
        let rope = LongRopeTable::new(head_dim, 8, 10_000.0, 32768, 32768, &factors);

        let mut cos_full = vec![0.0f32; head_dim];
        let mut sin_full = vec![0.0f32; head_dim];
        rope.fill_cos_sin_full(3, &mut cos_full, &mut sin_full);
        assert_eq!(&cos_full[..head_dim / 2], &cos_full[head_dim / 2..]);
        assert_eq!(&sin_full[..head_dim / 2], &sin_full[head_dim / 2..]);

        let orig: Vec<f32> = (0..2 * head_dim).map(|i| ((i as f32) * 0.17).sin()).collect();
        let norm_before: f32 = orig.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mut rot = orig.clone();
        rope.apply_inplace(&mut rot, 2, 5);
        let norm_after: f32 = rot.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_before - norm_after).abs() < 1e-4);
    }

    #[test]
    fn gqa_attend_single_and_128_dim_attention_kernels() {
        // 1. gqa_attend_single: 2 query heads sharing 1 KV head, head_dim=2, kv_len=2
        let q = [1.0f32, 0.0, 0.0, 1.0];
        let k = [1.0f32, 0.0, 0.0, 1.0];
        let v = [10.0f32, 20.0, 30.0, 40.0];
        let mut scores = [0.0f32; 2];
        let mut out = [0.0f32; 4];
        gqa_attend_single(&q, &k, &v, 2, 2, 2, 2, 2, 1.0, &mut scores, &mut out);
        let w0 = 1.0f32.exp() / (1.0f32.exp() + 1.0);
        let w1 = 1.0 - w0;
        assert!((out[0] - (w0 * 10.0 + w1 * 30.0)).abs() < 1e-5);
        assert!((out[1] - (w0 * 20.0 + w1 * 40.0)).abs() < 1e-5);
        assert!((out[2] - (w1 * 10.0 + w0 * 30.0)).abs() < 1e-5);
        assert!((out[3] - (w1 * 20.0 + w0 * 40.0)).abs() < 1e-5);

        // 2. 128-dim dot / axpy (f32 and bf16)
        let mut a = [0.0f32; 128];
        let mut b = [0.0f32; 128];
        let mut b_bf16 = [0u16; 128];
        for i in 0..128 {
            a[i] = ((i as f32) * 0.07).sin();
            b[i] = ((i as f32) * 0.11).cos();
            b_bf16[i] = bf16_from_f32(b[i]);
        }
        let ref_dot_f32: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let ref_dot_bf16: f32 = a
            .iter()
            .zip(b_bf16.iter())
            .map(|(x, &y)| x * bf16_to_f32(y))
            .sum();
        assert!((dot_128_f32(&a, &b) - ref_dot_f32).abs() < 1e-4);
        assert!((dot_128_bf16(&a, &b_bf16) - ref_dot_bf16).abs() < 1e-4);

        let mut acc_f32 = [0.5f32; 128];
        axpy_128_f32(&mut acc_f32, 2.25, &b);
        let mut acc_bf16 = [0.5f32; 128];
        axpy_128_bf16(&mut acc_bf16, 2.25, &b_bf16);
        for i in 0..128 {
            assert!((acc_f32[i] - (0.5 + 2.25 * b[i])).abs() < 1e-5);
            assert!((acc_bf16[i] - (0.5 + 2.25 * bf16_to_f32(b_bf16[i]))).abs() < 1e-5);
        }
    }

    #[test]
    fn snake1d_and_depthwise_causal_conv_streaming_equivalence() {
        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));

        // Snake1dParams inplace == apply_into
        let snake = Snake1dParams::from_alpha_default(vec![0.7, 1.3, 2.1, 0.4]);
        let src: Vec<f32> = (0..16).map(|i| (i as f32) * 0.19 - 1.2).collect();
        let mut dst = vec![0.0f32; 16];
        let mut inplace = src.clone();
        snake.apply_into(&pool, &src, &mut dst, 4);
        snake.apply_inplace(&pool, &mut inplace, 4);
        for (&a, &b) in dst.iter().zip(inplace.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // DepthwiseCausalConv1d validation & streaming == full pass
        assert!(matches!(
            DepthwiseCausalConv1d::new(4, 3, 1, vec![0.0; 11], vec![0.0; 4]),
            Err(TtsError::InvalidModel(_))
        ));
        let channels = 6usize;
        let kernel = 5usize;
        let dilation = 2usize;
        let dw = DepthwiseCausalConv1d::new(
            channels,
            kernel,
            dilation,
            (0..kernel * channels)
                .map(|i| ((i as f32) * 0.17).sin() * 0.3)
                .collect(),
            (0..channels).map(|c| (c as f32) * 0.05 - 0.1).collect(),
        )
        .expect("valid depthwise conv");

        let t_total = 24usize;
        let inp: Vec<f32> = (0..t_total * channels)
            .map(|i| ((i as f32) * 0.13).cos())
            .collect();
        let mut hist_full = vec![0.0f32; dw.left_pad() * channels];
        let mut out_full = vec![0.0f32; t_total * channels];
        dw.forward_stateful(&pool, &inp, t_total, &mut hist_full, &mut out_full);

        let mut hist_stream = vec![0.0f32; dw.left_pad() * channels];
        let mut out_stream = vec![0.0f32; t_total * channels];
        for ch_idx in 0..(t_total / 4) {
            let s = ch_idx * 4 * channels;
            let e = (ch_idx + 1) * 4 * channels;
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
        assert!(max_err < 1e-6, "streaming depthwise conv max_err={max_err}");
        assert_eq!(hist_full, hist_stream);

        // Construct via from_weight_view ([C, 1, K]) and verify exact unpack into [K, C]
        let mut w_ck = vec![0.0f32; channels * kernel];
        for c in 0..channels {
            for k in 0..kernel {
                w_ck[c * kernel + k] = dw.weight_kc[k * channels + c];
            }
        }
        let w_view = FloatWeightView::from_raw(
            "dw",
            QuantDType::F32,
            slice_as_bytes(&w_ck),
            [channels, 1, kernel, 0],
            3,
        )
        .expect("valid f32 view");
        let dw_from_view =
            DepthwiseCausalConv1d::from_weight_view(w_view, dw.bias.clone(), dilation)
                .expect("valid dw from view");
        assert_eq!(dw_from_view.weight_kc, dw.weight_kc);
    }

    #[test]
    fn pool_cpu_backend_ops_match_reference() {
        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));
        let backend = PoolCpuBackend::new(&pool);

        let mut x = [1.0f32, -2.0, 3.0, -4.0];
        let w = [1.0f32; 4];
        let mut norm_out = [0.0f32; 4];
        backend.rmsnorm_batch(&x, &w, 4, 1e-5, &mut norm_out);
        backend.rmsnorm_inplace(&mut x, &w, 1e-5);
        for (&a, &b) in x.iter().zip(norm_out.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        let gate = [0.5f32, -1.0, 2.0, 0.0];
        let up = [2.0f32, 3.0, -1.5, 4.0];
        let mut act = [0.0f32; 4];
        backend.silu_mul(&gate, &up, &mut act);
        for i in 0..4 {
            let expected = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
            assert!((act[i] - expected).abs() < 1e-6);
        }

        // sgemm_nt_f32 and sgemm_nt_f16
        let a = [1.0f32, 2.0, 3.0, 4.0]; // [2, 2]
        let b_f32 = [2.0f32, -1.0, 0.5, 3.0]; // [2, 2]
        let b_f16: Vec<u16> = b_f32.iter().map(|&v| f16_from_f32(v)).collect();
        let mut c_f32 = [0.0f32; 4];
        let mut c_f16 = [0.0f32; 4];
        backend.sgemm_nt_f32(2, 2, 2, &a, &b_f32, &mut c_f32);
        backend.sgemm_nt_f16(2, 2, 2, &a, &b_f16, &mut c_f16);
        let expected = [0.0f32, 6.5, 2.0, 13.5];
        for i in 0..4 {
            assert!((c_f32[i] - expected[i]).abs() < 1e-5);
            assert!((c_f16[i] - expected[i]).abs() < 1e-2);
        }

        // quantize_lhs_q8_g32 + matmul_q8_g32_prequant matches matmul_q8_g32
        let w_q8 = CanonicalQ8G32::quantize_from_f32(
            &(0..32 * 32).map(|i| ((i as f32) * 0.13).sin()).collect::<Vec<_>>(),
            32,
            32,
            DEFAULT_GROUP_SIZE,
        );
        let lhs: Vec<f32> = (0..2 * 32).map(|i| ((i as f32) * 0.17).cos()).collect();
        let mut out_direct = vec![0.0f32; 2 * 32];
        let mut out_prequant = vec![0.0f32; 2 * 32];
        backend.matmul_q8_g32(2, &lhs, w_q8.as_view(), &mut out_direct);
        let mut scratch = voice_hal::ops::Q8LhsScratch::with_capacity(2, 32, 32);
        backend.quantize_lhs_q8_g32(2, 32, 32, &lhs, &mut scratch);
        backend.matmul_q8_g32_prequant(&scratch, w_q8.as_view(), &mut out_prequant);
        for (&d, &p) in out_direct.iter().zip(out_prequant.iter()) {
            assert!((d - p).abs() < 1e-5);
        }
    }

    #[test]
    fn splitmix64_is_deterministic_and_bounded() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
            let u = a.next_uniform_open();
            let v = b.next_uniform_open();
            assert_eq!(u, v);
            assert!((1e-12..=1.0 - 1e-12).contains(&u));
        }
    }

    #[test]
    fn splitmix64_normal_f32_is_deterministic_finite_and_standard_normal() {
        const N: usize = 8192;
        let mut a = SplitMix64::new(12345);
        let mut b = SplitMix64::new(12345);
        let mut buf_a = vec![0.0f32; N];
        let mut buf_b = vec![0.0f32; N];
        a.fill_normal_f32(&mut buf_a);
        for pair in buf_b.as_chunks_mut::<2>().0 {
            *pair = b.next_normal_pair_f32();
        }
        assert_eq!(buf_a, buf_b);
        assert!(buf_a.iter().all(|v| v.is_finite()));

        // Verify odd-length fill matches the first element of the next pair.
        let mut c = SplitMix64::new(99);
        let mut d = SplitMix64::new(99);
        let mut odd = [0.0f32; 5];
        c.fill_normal_f32(&mut odd);
        let p0 = d.next_normal_pair_f32();
        let p1 = d.next_normal_pair_f32();
        let p2 = d.next_normal_pair_f32();
        assert_eq!(odd, [p0[0], p0[1], p1[0], p1[1], p2[0]]);

        let mean = buf_a.iter().map(|&v| v as f64).sum::<f64>() / (N as f64);
        let var = buf_a
            .iter()
            .map(|&v| {
                let diff = (v as f64) - mean;
                diff * diff
            })
            .sum::<f64>()
            / (N as f64);
        assert!(mean.abs() < 0.05, "unexpected mean {mean}");
        assert!((0.9..=1.1).contains(&var), "unexpected variance {var}");
    }
}
