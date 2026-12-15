use super::*;

#[test]
fn splits_audiobook_paragraph_cleanly() {
    let p = "夜色如墨，风穿过青石长街。远处的灯笼在雨雾里轻轻摇晃！他停下脚步，抬头望向黑沉沉的屋檐？片刻后，一阵急促的马蹄声从巷口传来。";
    let s = split_balanced_sentences(p);
    assert_eq!(s.len(), 4);
}

#[test]
fn curated_voice_mapping_resolves_official_speakers() {
    assert_eq!(
        resolve_voice_and_language("zh_narrator_calm", "夜色如墨"),
        ("uncle_fu", "chinese")
    );
    assert_eq!(
        resolve_voice_and_language("zh_story_warm", "那年秋天的风"),
        ("serena", "chinese")
    );
    assert_eq!(
        resolve_voice_and_language("zh_youth_clear", "少年抬起头"),
        ("vivian", "chinese")
    );
    assert_eq!(
        resolve_voice_and_language("en_narrator_studio", "Across the quiet harbor"),
        ("ryan", "english")
    );
    assert_eq!(
        resolve_voice_and_language("uncle_fu", "你好"),
        ("uncle_fu", "chinese")
    );
    assert_eq!(
        resolve_voice_and_language("ono_anna", "こんにちは"),
        ("ono_anna", "japanese")
    );
    assert_eq!(resolve_voice_and_language("nonexistent_voice", "hi").0, "");
}

#[test]
fn thermal_thread_selection_scales_down_under_pressure() {
    let profile = DeviceProfile::probe();
    let (ar_none, voc_none) = select_thermal_threads(&profile, ThermalLevel::None);
    let (ar_crit, voc_crit) = select_thermal_threads(&profile, ThermalLevel::Critical);
    assert!(ar_none >= ar_crit);
    assert!(voc_none >= voc_crit);
    assert_eq!(voc_crit, 1);

    // Verify SM8750 dual-cluster golden rule: B=1 uses 6 Perf cores, B=4 caps at 4 Perf cores!
    use voice_hal::{ClusterKind, CpuCluster, IsaFeatures};
    let sm8750_isa = IsaFeatures::from_arm64_hwcaps((1 << 10) | (1 << 20), 1 << 13);
    let sm8750 = DeviceProfile::from_discovered(
        "aarch64",
        sm8750_isa,
        8,
        vec![
            CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz: 3_532_800,
                l2_cache_kb: 12_288,
                core_ids: vec![0, 1, 2, 3, 4, 5],
            },
            CpuCluster {
                kind: ClusterKind::Uniform,
                max_freq_khz: 4_320_000,
                l2_cache_kb: 12_288,
                core_ids: vec![6, 7],
            },
        ],
    );
    assert_eq!(thermal_max_threads(ThermalLevel::None, false), 8);
    assert_eq!(thermal_max_threads(ThermalLevel::Light, false), 8);
    assert_eq!(thermal_max_threads(ThermalLevel::Moderate, false), 4);
    assert_eq!(thermal_max_threads(ThermalLevel::Severe, false), 2);
    assert_eq!(thermal_max_threads(ThermalLevel::Critical, false), 2);
    assert_eq!(thermal_max_threads(ThermalLevel::None, true), 2);

    assert_eq!(select_ar_threads_for_batch(&sm8750, ThermalLevel::None, 1), 6);
    assert_eq!(select_ar_threads_for_batch(&sm8750, ThermalLevel::None, 4), 4);
    assert_eq!(select_ar_threads_for_batch(&sm8750, ThermalLevel::Severe, 4), 2);
    assert_eq!(select_batch_size(&sm8750, ThermalLevel::None, 4), 4);
    assert_eq!(select_batch_size(&sm8750, ThermalLevel::Moderate, 4), 2);
    assert_eq!(select_batch_size(&sm8750, ThermalLevel::Severe, 4), 1);

    let status = AtomicU8::new(0);
    let pool = make_ar_pool(&sm8750, 1, 6);
    let mut limited = None;
    let mut voc = ClusterThreadPool::for_role(&sm8750, ClusterRole::VocoderAsync, Some(2));
    // `ClusterThreadPool::for_role` intersects synthetic cores with live host `Cpus_allowed`,
    // so cap the expected steady-perf thread count on small CI VMs (e.g. 4-vCPU runners).
    let expected_tail_none = sm8750.cooperative_mask(true).len().clamp(1, 6);
    let expected_tail_mod = expected_tail_none.min(2);
    for (level, ar_threads, tail_threads) in [
        (0, 6, expected_tail_none),
        (2, 4, expected_tail_mod),
        (4, 2, 1),
        (0, 6, expected_tail_none),
    ] {
        status.store(level, Ordering::Release);
        assert_eq!(
            frame_pool(&pool, &mut limited, Some(&status)).num_threads(),
            ar_threads
        );
        refresh_vocoder_pool(&mut voc, &sm8750, level.into(), true, true, None);
        assert_eq!(voc.num_threads(), tail_threads);
    }
}

#[test]
fn qwen3_pipeline_streams_pcm_with_sonic_and_fast_cancel() {
    use crate::qtts_format::{crc32_ieee, QTTS_HEADER_LEN, QTTS_MAGIC, QTTS_VERSION};
    use crate::qwen3_tokenizer::{
        build_gpt2_byte_tables, ORIG_ASSISTANT_ID, ORIG_IM_END_ID, ORIG_IM_START_ID,
        ORIG_NEWLINE_ID, ORIG_TTS_BOS_ID, ORIG_TTS_EOS_ID, ORIG_TTS_PAD_ID,
    };
    use std::io::Write;
    use voice_hal::arena::align_up;
    use voice_hal::quant::{f16_from_f32, CanonicalQ4G32, CanonicalQ8G32, QuantDType};

    let dir = std::env::temp_dir().join(format!(
        "voice_qwen3_pipeline_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    let qtts_path = dir.join("tiny_full.qtts");
    let cache_dir = dir.join("repack");

    // Build minimal combined AR (Talker 1L + CP 1L) + Code2Wav synthetic .qtts
    let th = 64usize;
    let ti = 128usize;
    let cph = 32usize;
    let cpi = 64usize;
    let hd = 16usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let qd = heads * hd;
    let kvd = kv_heads * hd;
    let codec_vocab = 2200usize;
    let cp_vocab = 32usize;

    let (b2c, _) = build_gpt2_byte_tables();
    let mut vocab_map = serde_json::Map::new();
    let mut remap: Vec<u32> = Vec::new();
    let mut next_orig = 0u32;
    for (b, &ch) in b2c.iter().enumerate() {
        let oid = if b == 0x0A {
            ORIG_NEWLINE_ID
        } else {
            if next_orig == ORIG_NEWLINE_ID {
                next_orig += 1;
            }
            let v = next_orig;
            next_orig += 1;
            v
        };
        let pid = remap.len() as u32;
        remap.push(oid);
        vocab_map.insert(ch.to_string(), serde_json::Value::from(pid));
    }
    for &(lbl, oid) in &[
        ("<assistant_token_id>", ORIG_ASSISTANT_ID),
        ("<|im_start|>", ORIG_IM_START_ID),
        ("<|im_end|>", ORIG_IM_END_ID),
        ("<tts_pad>", ORIG_TTS_PAD_ID),
        ("<tts_text_bos>", ORIG_TTS_BOS_ID),
        ("<tts_text_eod>", ORIG_TTS_EOS_ID),
    ] {
        let pid = remap.len() as u32;
        remap.push(oid);
        vocab_map.insert(lbl.to_string(), serde_json::Value::from(pid));
    }
    let text_vocab = remap.len();
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": { "type": "BPE", "vocab": vocab_map }
    })
    .to_string()
    .into_bytes();

    let mut seed = 0xCAFE_BABEu64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((seed >> 33) as f32) / ((1u64 << 31) as f32)) * 2.0 - 1.0
    };
    let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|_| next_f() * scale).collect()
    };

    struct Blob {
        name: String,
        module: u16,
        dtype: QuantDType,
        gs: u16,
        shape: Vec<u64>,
        data: Vec<u8>,
    }
    let mut blobs: Vec<Blob> = Vec::new();
    let push_f32 = |blobs: &mut Vec<Blob>, name: String, module: u16, shape: Vec<u64>, v: &[f32]| {
        let mut data = Vec::with_capacity(v.len() * 4);
        for &x in v {
            data.extend_from_slice(&x.to_le_bytes());
        }
        blobs.push(Blob { name, module, dtype: QuantDType::F32, gs: 0, shape, data });
    };
    let push_f16 = |blobs: &mut Vec<Blob>, name: String, module: u16, shape: Vec<u64>, v: &[f32]| {
        let mut data = Vec::with_capacity(v.len() * 2);
        for &x in v {
            data.extend_from_slice(&f16_from_f32(x).to_le_bytes());
        }
        blobs.push(Blob { name, module, dtype: QuantDType::F16, gs: 0, shape, data });
    };
    let push_q4 = |blobs: &mut Vec<Blob>, name: String, module: u16, w: &[f32], n: usize, k: usize| {
        let q4 = CanonicalQ4G32::quantize_from_f32(w, n, k, 32);
        blobs.push(Blob {
            name,
            module,
            dtype: QuantDType::Q4_0G32,
            gs: 32,
            shape: vec![n as u64, k as u64],
            data: q4.to_payload_bytes(),
        });
    };
    let push_q8 = |blobs: &mut Vec<Blob>, name: String, module: u16, w: &[f32], n: usize, k: usize| {
        let q8 = CanonicalQ8G32::quantize_from_f32(w, n, k, 32);
        blobs.push(Blob {
            name,
            module,
            dtype: QuantDType::Q8_0G32,
            gs: 32,
            shape: vec![n as u64, k as u64],
            data: q8.to_payload_bytes(),
        });
    };

    // --- AR weights ---
    let te = rand_vec(text_vocab * th, 0.1);
    push_f16(&mut blobs, "talker.model.text_embedding.weight".into(), 0, vec![text_vocab as u64, th as u64], &te);
    let ce = rand_vec(codec_vocab * th, 0.1);
    push_q8(&mut blobs, "talker.model.codec_embedding.weight".into(), 1, &ce, codec_vocab, th);
    let ch = rand_vec(codec_vocab * th, 0.05);
    push_q8(&mut blobs, "talker.codec_head.weight".into(), 1, &ch, codec_vocab, th);
    push_f32(&mut blobs, "talker.model.norm.weight".into(), 1, vec![th as u64], &vec![1.0; th]);
    let fc1 = rand_vec(th * th, 0.08);
    push_q8(&mut blobs, "talker.text_projection.linear_fc1.weight".into(), 1, &fc1, th, th);
    push_f32(&mut blobs, "talker.text_projection.linear_fc1.bias".into(), 1, vec![th as u64], &vec![0.0; th]);
    let fc2 = rand_vec(th * th, 0.08);
    push_q8(&mut blobs, "talker.text_projection.linear_fc2.weight".into(), 1, &fc2, th, th);
    push_f32(&mut blobs, "talker.text_projection.linear_fc2.bias".into(), 1, vec![th as u64], &vec![0.0; th]);

    // 1 Talker layer
    let p = "talker.model.layers.0";
    push_f32(&mut blobs, format!("{p}.input_layernorm.weight"), 1, vec![th as u64], &vec![1.0; th]);
    push_f32(&mut blobs, format!("{p}.post_attention_layernorm.weight"), 1, vec![th as u64], &vec![1.0; th]);
    push_f32(&mut blobs, format!("{p}.self_attn.q_norm.weight"), 1, vec![hd as u64], &vec![1.0; hd]);
    push_f32(&mut blobs, format!("{p}.self_attn.k_norm.weight"), 1, vec![hd as u64], &vec![1.0; hd]);
    push_q4(&mut blobs, format!("{p}.self_attn.q_proj.weight"), 1, &rand_vec(qd * th, 0.08), qd, th);
    push_q4(&mut blobs, format!("{p}.self_attn.k_proj.weight"), 1, &rand_vec(kvd * th, 0.08), kvd, th);
    push_q8(&mut blobs, format!("{p}.self_attn.v_proj.weight"), 1, &rand_vec(kvd * th, 0.08), kvd, th);
    push_q4(&mut blobs, format!("{p}.self_attn.o_proj.weight"), 1, &rand_vec(th * qd, 0.08), th, qd);
    push_q4(&mut blobs, format!("{p}.mlp.gate_proj.weight"), 1, &rand_vec(ti * th, 0.08), ti, th);
    push_q4(&mut blobs, format!("{p}.mlp.up_proj.weight"), 1, &rand_vec(ti * th, 0.08), ti, th);
    push_q8(&mut blobs, format!("{p}.mlp.down_proj.weight"), 1, &rand_vec(th * ti, 0.08), th, ti);

    // 1 Code Predictor layer + 15 heads
    push_q8(&mut blobs, "talker.code_predictor.small_to_mtp_projection.weight".into(), 2, &rand_vec(cph * th, 0.08), cph, th);
    push_f32(&mut blobs, "talker.code_predictor.small_to_mtp_projection.bias".into(), 2, vec![cph as u64], &vec![0.0; cph]);
    let cp = "talker.code_predictor.model.layers.0";
    let cp_hd = 8usize;
    let cp_qd = 4 * cp_hd;
    let cp_kvd = 2 * cp_hd;
    push_f32(&mut blobs, format!("{cp}.input_layernorm.weight"), 2, vec![cph as u64], &vec![1.0; cph]);
    push_f32(&mut blobs, format!("{cp}.post_attention_layernorm.weight"), 2, vec![cph as u64], &vec![1.0; cph]);
    push_f32(&mut blobs, format!("{cp}.self_attn.q_norm.weight"), 2, vec![cp_hd as u64], &vec![1.0; cp_hd]);
    push_f32(&mut blobs, format!("{cp}.self_attn.k_norm.weight"), 2, vec![cp_hd as u64], &vec![1.0; cp_hd]);
    push_q4(&mut blobs, format!("{cp}.self_attn.q_proj.weight"), 2, &rand_vec(cp_qd * cph, 0.08), cp_qd, cph);
    push_q4(&mut blobs, format!("{cp}.self_attn.k_proj.weight"), 2, &rand_vec(cp_kvd * cph, 0.08), cp_kvd, cph);
    push_q8(&mut blobs, format!("{cp}.self_attn.v_proj.weight"), 2, &rand_vec(cp_kvd * cph, 0.08), cp_kvd, cph);
    push_q4(&mut blobs, format!("{cp}.self_attn.o_proj.weight"), 2, &rand_vec(cph * cp_qd, 0.08), cph, cp_qd);
    push_q4(&mut blobs, format!("{cp}.mlp.gate_proj.weight"), 2, &rand_vec(cpi * cph, 0.08), cpi, cph);
    push_q4(&mut blobs, format!("{cp}.mlp.up_proj.weight"), 2, &rand_vec(cpi * cph, 0.08), cpi, cph);
    push_q8(&mut blobs, format!("{cp}.mlp.down_proj.weight"), 2, &rand_vec(cph * cpi, 0.08), cph, cpi);
    push_f32(&mut blobs, "talker.code_predictor.model.norm.weight".into(), 2, vec![cph as u64], &vec![1.0; cph]);
    for i in 0..15 {
        push_q8(&mut blobs, format!("talker.code_predictor.lm_head.{i}.weight"), 2, &rand_vec(cp_vocab * cph, 0.08), cp_vocab, cph);
        push_q8(&mut blobs, format!("talker.code_predictor.model.codec_embedding.{i}.weight"), 2, &rand_vec(cp_vocab * th, 0.08), cp_vocab, th);
    }

    // --- Code2Wav weights ---
    let r = "speech_tokenizer.decoder";
    let cb_size = 32usize;
    let cb_dim = 8usize;
    let vq_out = 16usize;
    let lat = 32usize;
    let pt_h = 16usize;
    let pt_q = 32usize;
    let pt_i = 32usize;
    let usage = vec![1.0f32; cb_size];
    push_f32(&mut blobs, format!("{r}.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage"), 3, vec![cb_size as u64], &usage);
    push_f16(&mut blobs, format!("{r}.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"), 3, vec![cb_size as u64, cb_dim as u64], &rand_vec(cb_size * cb_dim, 0.2));
    push_f16(&mut blobs, format!("{r}.quantizer.rvq_first.output_proj.weight"), 3, vec![vq_out as u64, cb_dim as u64, 1], &rand_vec(vq_out * cb_dim, 0.2));
    push_f16(&mut blobs, format!("{r}.quantizer.rvq_rest.output_proj.weight"), 3, vec![vq_out as u64, cb_dim as u64, 1], &rand_vec(vq_out * cb_dim, 0.2));
    for i in 0..15 {
        push_f32(&mut blobs, format!("{r}.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage"), 3, vec![cb_size as u64], &usage);
        push_f16(&mut blobs, format!("{r}.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum"), 3, vec![cb_size as u64, cb_dim as u64], &rand_vec(cb_size * cb_dim, 0.1));
    }
    push_f16(&mut blobs, format!("{r}.pre_conv.conv.weight"), 3, vec![lat as u64, vq_out as u64, 3], &rand_vec(lat * vq_out * 3, 0.1));
    push_f32(&mut blobs, format!("{r}.pre_conv.conv.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
    push_f16(&mut blobs, format!("{r}.pre_transformer.input_proj.weight"), 3, vec![pt_h as u64, lat as u64], &rand_vec(pt_h * lat, 0.1));
    push_f32(&mut blobs, format!("{r}.pre_transformer.input_proj.bias"), 3, vec![pt_h as u64], &vec![0.0; pt_h]);
    let lp = format!("{r}.pre_transformer.layers.0");
    push_f32(&mut blobs, format!("{lp}.input_layernorm.weight"), 3, vec![pt_h as u64], &vec![1.0; pt_h]);
    push_f32(&mut blobs, format!("{lp}.post_attention_layernorm.weight"), 3, vec![pt_h as u64], &vec![1.0; pt_h]);
    push_f32(&mut blobs, format!("{lp}.self_attn_layer_scale.scale"), 3, vec![pt_h as u64], &vec![0.1; pt_h]);
    push_f32(&mut blobs, format!("{lp}.mlp_layer_scale.scale"), 3, vec![pt_h as u64], &vec![0.1; pt_h]);
    for nm in ["q_proj", "k_proj", "v_proj"] {
        push_f16(&mut blobs, format!("{lp}.self_attn.{nm}.weight"), 3, vec![pt_q as u64, pt_h as u64], &rand_vec(pt_q * pt_h, 0.1));
    }
    push_f16(&mut blobs, format!("{lp}.self_attn.o_proj.weight"), 3, vec![pt_h as u64, pt_q as u64], &rand_vec(pt_h * pt_q, 0.1));
    for nm in ["gate_proj", "up_proj"] {
        push_f16(&mut blobs, format!("{lp}.mlp.{nm}.weight"), 3, vec![pt_i as u64, pt_h as u64], &rand_vec(pt_i * pt_h, 0.1));
    }
    push_f16(&mut blobs, format!("{lp}.mlp.down_proj.weight"), 3, vec![pt_h as u64, pt_i as u64], &rand_vec(pt_h * pt_i, 0.1));
    push_f32(&mut blobs, format!("{r}.pre_transformer.norm.weight"), 3, vec![pt_h as u64], &vec![1.0; pt_h]);
    push_f16(&mut blobs, format!("{r}.pre_transformer.output_proj.weight"), 3, vec![lat as u64, pt_h as u64], &rand_vec(lat * pt_h, 0.1));
    push_f32(&mut blobs, format!("{r}.pre_transformer.output_proj.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
    push_f16(&mut blobs, format!("{r}.upsample.0.0.conv.weight"), 3, vec![lat as u64, lat as u64, 2], &rand_vec(lat * lat * 2, 0.1));
    push_f32(&mut blobs, format!("{r}.upsample.0.0.conv.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
    push_f16(&mut blobs, format!("{r}.upsample.0.1.dwconv.conv.weight"), 3, vec![lat as u64, 1, 7], &rand_vec(lat * 7, 0.1));
    push_f32(&mut blobs, format!("{r}.upsample.0.1.dwconv.conv.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
    push_f32(&mut blobs, format!("{r}.upsample.0.1.norm.weight"), 3, vec![lat as u64], &vec![1.0; lat]);
    push_f32(&mut blobs, format!("{r}.upsample.0.1.norm.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
    push_f16(&mut blobs, format!("{r}.upsample.0.1.pwconv1.weight"), 3, vec![(4 * lat) as u64, lat as u64], &rand_vec(4 * lat * lat, 0.05));
    push_f32(&mut blobs, format!("{r}.upsample.0.1.pwconv1.bias"), 3, vec![(4 * lat) as u64], &vec![0.0; 4 * lat]);
    push_f16(&mut blobs, format!("{r}.upsample.0.1.pwconv2.weight"), 3, vec![lat as u64, (4 * lat) as u64], &rand_vec(4 * lat * lat, 0.05));
    push_f32(&mut blobs, format!("{r}.upsample.0.1.pwconv2.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
    push_f32(&mut blobs, format!("{r}.upsample.0.1.gamma"), 3, vec![lat as u64], &vec![0.1; lat]);
    push_f16(&mut blobs, format!("{r}.decoder.0.conv.weight"), 3, vec![lat as u64, lat as u64, 7], &rand_vec(lat * lat * 7, 0.05));
    push_f32(&mut blobs, format!("{r}.decoder.0.conv.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
    let bp = format!("{r}.decoder.1.block");
    push_f32(&mut blobs, format!("{bp}.0.alpha"), 3, vec![lat as u64], &vec![-0.2; lat]);
    push_f32(&mut blobs, format!("{bp}.0.beta"), 3, vec![lat as u64], &vec![0.2; lat]);
    push_f16(&mut blobs, format!("{bp}.1.conv.weight"), 3, vec![lat as u64, 8, 8], &rand_vec(lat * 8 * 8, 0.08));
    push_f32(&mut blobs, format!("{bp}.1.conv.bias"), 3, vec![8], &[0.0; 8]);
    for ru in 0..3 {
        let rp = format!("{bp}.{}", 2 + ru);
        push_f32(&mut blobs, format!("{rp}.act1.alpha"), 3, vec![8], &[-0.1; 8]);
        push_f32(&mut blobs, format!("{rp}.act1.beta"), 3, vec![8], &[0.1; 8]);
        push_f16(&mut blobs, format!("{rp}.conv1.conv.weight"), 3, vec![8, 8, 7], &rand_vec(8 * 8 * 7, 0.05));
        push_f32(&mut blobs, format!("{rp}.conv1.conv.bias"), 3, vec![8], &[0.0; 8]);
        push_f32(&mut blobs, format!("{rp}.act2.alpha"), 3, vec![8], &[-0.1; 8]);
        push_f32(&mut blobs, format!("{rp}.act2.beta"), 3, vec![8], &[0.1; 8]);
        push_f16(&mut blobs, format!("{rp}.conv2.conv.weight"), 3, vec![8, 8, 1], &rand_vec(8 * 8, 0.05));
        push_f32(&mut blobs, format!("{rp}.conv2.conv.bias"), 3, vec![8], &[0.0; 8]);
    }
    push_f32(&mut blobs, format!("{r}.decoder.2.alpha"), 3, vec![8], &[-0.2; 8]);
    push_f32(&mut blobs, format!("{r}.decoder.2.beta"), 3, vec![8], &[0.2; 8]);
    push_f16(&mut blobs, format!("{r}.decoder.3.conv.weight"), 3, vec![1, 8, 7], &rand_vec(8 * 7, 0.1));
    push_f32(&mut blobs, format!("{r}.decoder.3.conv.bias"), 3, vec![1], &[0.0]);

    // Serialize QTTS0001 with vocab section
    let meta = br#"{"model_id":"tiny-full","preset":"test","sample_rate":24000,"frame_rate_hz":12.5,"num_codebooks":16}"#;
    let meta_off = align_up(QTTS_HEADER_LEN, 64);
    let vocab_off = align_up(meta_off + meta.len(), 64);
    let vocab_len = 16 + remap.len() * 4 + tok_json.len();
    let idx_off = align_up(vocab_off + vocab_len, 64);
    let mut idx_size = 0usize;
    for b in &blobs {
        idx_size += 4 + b.name.len() + 56;
    }
    let mut cur = align_up(idx_off + idx_size, 64);
    let mut offsets = Vec::with_capacity(blobs.len());
    for b in &blobs {
        offsets.push(cur);
        cur = align_up(cur + b.data.len(), 64);
    }

    let mut file_buf = vec![0u8; cur];
    file_buf[0..8].copy_from_slice(QTTS_MAGIC);
    file_buf[8..12].copy_from_slice(&QTTS_VERSION.to_le_bytes());
    file_buf[16..32].copy_from_slice(&[7u8; 16]);
    file_buf[32..40].copy_from_slice(&(meta_off as u64).to_le_bytes());
    file_buf[40..48].copy_from_slice(&(meta.len() as u64).to_le_bytes());
    file_buf[48..56].copy_from_slice(&(vocab_off as u64).to_le_bytes());
    file_buf[56..64].copy_from_slice(&(vocab_len as u64).to_le_bytes());
    file_buf[80..88].copy_from_slice(&(idx_off as u64).to_le_bytes());
    file_buf[88..96].copy_from_slice(&(idx_size as u64).to_le_bytes());
    file_buf[96..100].copy_from_slice(&(blobs.len() as u32).to_le_bytes());
    let crc = crc32_ieee(&file_buf[0..100]);
    file_buf[100..104].copy_from_slice(&crc.to_le_bytes());
    file_buf[meta_off..meta_off + meta.len()].copy_from_slice(meta);

    // Vocab section
    file_buf[vocab_off..vocab_off + 4].copy_from_slice(&(remap.len() as u32).to_le_bytes());
    file_buf[vocab_off + 4..vocab_off + 8].copy_from_slice(&151936u32.to_le_bytes());
    file_buf[vocab_off + 8..vocab_off + 12].copy_from_slice(&(tok_json.len() as u32).to_le_bytes());
    let mut vp = vocab_off + 16;
    for &id in &remap {
        file_buf[vp..vp + 4].copy_from_slice(&id.to_le_bytes());
        vp += 4;
    }
    file_buf[vp..vp + tok_json.len()].copy_from_slice(&tok_json);

    let mut idx_p = idx_off;
    for (b, &doff) in blobs.iter().zip(offsets.iter()) {
        let nb = b.name.as_bytes();
        file_buf[idx_p..idx_p + 4].copy_from_slice(&(nb.len() as u32).to_le_bytes());
        idx_p += 4;
        file_buf[idx_p..idx_p + nb.len()].copy_from_slice(nb);
        idx_p += nb.len();
        file_buf[idx_p..idx_p + 2].copy_from_slice(&b.module.to_le_bytes());
        file_buf[idx_p + 2..idx_p + 4].copy_from_slice(&(b.dtype as u16).to_le_bytes());
        file_buf[idx_p + 4..idx_p + 6].copy_from_slice(&b.gs.to_le_bytes());
        file_buf[idx_p + 6..idx_p + 8].copy_from_slice(&(b.shape.len() as u16).to_le_bytes());
        for (d, &dim) in b.shape.iter().enumerate() {
            file_buf[idx_p + 8 + d * 8..idx_p + 16 + d * 8].copy_from_slice(&dim.to_le_bytes());
        }
        file_buf[idx_p + 40..idx_p + 48].copy_from_slice(&(doff as u64).to_le_bytes());
        file_buf[idx_p + 48..idx_p + 56].copy_from_slice(&(b.data.len() as u64).to_le_bytes());
        idx_p += 56;
        file_buf[doff..doff + b.data.len()].copy_from_slice(&b.data);
    }
    std::fs::File::create(&qtts_path).unwrap().write_all(&file_buf).unwrap();

    let profile = DeviceProfile::probe();
    let pipeline = Qwen3TtsPipeline::load(
        &ModelSource::FilePath(qtts_path.to_string_lossy().into_owned()),
        &cache_dir,
        profile,
    )
    .expect("load Qwen3TtsPipeline");
    assert_eq!(pipeline.list_voices().len(), 4);

    // Stream with Sonic time-scaler (1.25x)
    let mut stream = pipeline
        .synthesize_stream(
            SynthesisRequest {
                text: "你好".into(),
                voice_id: "zh_narrator_calm".into(),
                speech_rate: 1.25,
            },
            CancelToken::new(),
            ThermalLevel::None,
        )
        .expect("open stream");

    let mut buf = vec![0u8; 4096];
    let mut total_bytes = 0usize;
    while let Some(meta) = stream.read_pcm_into(&mut buf).expect("read ok") {
        total_bytes += meta.bytes_written as usize;
        if meta.is_final {
            break;
        }
    }
    assert!(total_bytes > 0, "expected non-zero PCM output");
    // Drop stream 1 so its worker thread joins and releases its WorkerPermit before
    // opening stream 2 under ThermalLevel::Moderate (concurrency limit = 1).
    drop(stream);

    // Verify <20ms cancellation latency
    let cancel_tok = CancelToken::new();
    let mut stream2 = pipeline
        .synthesize_stream(
            SynthesisRequest {
                text: "这是一段用于测试取消响应延迟的文本。".into(),
                voice_id: "uncle_fu".into(),
                speech_rate: 1.0,
            },
            cancel_tok.clone(),
            ThermalLevel::Moderate,
        )
        .expect("open stream 2");
    let t_cancel = Instant::now();
    cancel_tok.cancel();
    let err = stream2.read_pcm_into(&mut buf).unwrap_err();
    let cancel_ms = t_cancel.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(err, TtsError::Cancelled);
    assert!(
        cancel_ms < 20.0,
        "cancel latency exceeded 20ms SLA: {cancel_ms:.2}ms"
    );

    // Verify multi-sentence audiobook paragraph scheduler (S1 @ B=1 + S2..S5 @ Batch=4).
    // Expressive / paragraph boundaries keep 5 distinct scheduler lanes so B=4 is fully exercised.
    let para_text = "夜色如墨，风穿过青石长街。远处的灯笼在雨雾里轻轻摇晃！他停下脚步，抬头望向黑沉沉的屋檐？片刻后，一阵急促的马蹄声从巷口传来！门扉吱呀一声被推开了。";
    let ar = Qwen3ArEngine::load(pipeline.container(), pipeline.repack_cache(), pipeline.profile().isa_tier)
        .expect("load AR");
    let c2w = Code2WavDecoder::load(pipeline.container()).expect("load C2W");
    let (para_pcm, stats) = synthesize_paragraph_f32(
        &ar,
        &c2w,
        pipeline.profile(),
        &ParagraphSynthOptions {
            text: para_text.into(),
            speaker: "uncle_fu".into(),
            language: "chinese".into(),
            max_frames_per_sentence: Some(5),
            batch_size_override: Some(4),
            do_sample: false,
            subtalker_do_sample: false,
            ..Default::default()
        },
        &CancelToken::new(),
    )
    .expect("paragraph synth ok");
    assert_eq!(stats.sentences, 5);
    assert_eq!(stats.batch_size, 4);
    assert!(stats.s1_frames > 0 && stats.s1_frames <= 5);
    assert!(stats.batch_frames > 0 && stats.batch_frames <= 20);
    assert_eq!(stats.per_sentence_frames.len(), 5);
    assert!(!para_pcm.is_empty());
    assert!(para_pcm.iter().all(|v| v.is_finite()));

    // Also stream the 5-sentence paragraph through VoicePipeline::synthesize_stream
    let mut para_stream = pipeline
        .synthesize_stream(
            SynthesisRequest {
                text: para_text.into(),
                voice_id: "zh_narrator_calm".into(),
                speech_rate: 1.0,
            },
            CancelToken::new(),
            ThermalLevel::None,
        )
        .expect("open paragraph stream");
    let mut para_bytes = 0usize;
    while let Some(meta) = para_stream.read_pcm_into(&mut buf).expect("read para ok") {
        para_bytes += meta.bytes_written as usize;
        if meta.is_final {
            break;
        }
    }
    assert!(para_bytes > 0, "expected non-zero paragraph stream PCM");

    // Concurrent streams on the same pipeline safely share the single immutable `Arc<PreparedQwen>`
    // with zero rebinding and independent per-stream state.
    drop(para_stream);
    drop(stream2);
    let drain_i16 = |mut s: Box<dyn PcmStream>| -> Vec<i16> {
        let mut local = vec![0u8; 4096];
        let mut out = Vec::new();
        while let Some(meta) = s.read_pcm_into(&mut local).expect("concurrent read ok") {
            for &pair in local[..meta.bytes_written as usize].as_chunks::<2>().0 {
                out.push(i16::from_le_bytes(pair));
            }
            if meta.is_final {
                break;
            }
        }
        out
    };
    {
        let a = pipeline.synthesize_stream(
            SynthesisRequest { text: "你好".into(), voice_id: "zh_narrator_calm".into(), speech_rate: 1.0 },
            CancelToken::new(), ThermalLevel::None,
        ).expect("open concurrent stream A");
        let b = pipeline.synthesize_stream(
            SynthesisRequest { text: "再见".into(), voice_id: "zh_story_warm".into(), speech_rate: 1.25 },
            CancelToken::new(), ThermalLevel::Light,
        ).expect("open concurrent stream B");
        let (pcm_a, pcm_b) = std::thread::scope(|s| {
            let ha = s.spawn(|| drain_i16(a));
            let hb = s.spawn(|| drain_i16(b));
            (ha.join().unwrap(), hb.join().unwrap())
        });
        assert!(!pcm_a.is_empty() && !pcm_b.is_empty());
    }
    // Rendezvous barrier proves simultaneous execution on one `Arc<PreparedQwen>` (`strong_count == 4`)
    // with independent per-stream decoder state.
    {
        use std::sync::atomic::AtomicUsize;
        use std::sync::{Barrier, Weak};
        struct Rendezvous(usize, f32, Option<Arc<Barrier>>, Weak<PreparedQwen>, Arc<AtomicUsize>);
        impl crate::runtime::decoder::StreamingDecoder<CodeFrames> for Rendezvous {
            fn backend(&self) -> &'static str { "test_rendezvous" }
            fn reset(&mut self) {}
            fn decode(&mut self, codes: &CodeFrames, _: &ClusterThreadPool, _: &CancelToken)
                -> Result<Vec<f32>, TtsError> {
                if let Some(b) = self.2.take() {
                    b.wait();
                    self.4.fetch_max(self.3.strong_count(), Ordering::AcqRel);
                    b.wait();
                }
                Ok(vec![self.1; codes.len() * self.0])
            }
        }
        let hop = pipeline.load_stats.code2wav_dims.total_upsample_rate;
        let barrier = Arc::new(Barrier::new(2));
        let next_id = Arc::new(AtomicUsize::new(0));
        let observed = Arc::new(AtomicUsize::new(0));
        let weak = Arc::downgrade(&pipeline.prepared);
        let shared_pipe = Qwen3TtsPipeline {
            decoder_factory: Some(Arc::new({
                let (b, n, o, w) = (Arc::clone(&barrier), Arc::clone(&next_id), Arc::clone(&observed), weak);
                move || {
                    let s = if n.fetch_add(1, Ordering::AcqRel) == 0 { 0.25 } else { -0.25 };
                    Ok(Box::new(Rendezvous(hop, s, Some(Arc::clone(&b)), w.clone(), Arc::clone(&o))))
                }
            })),
            prepared: Arc::clone(&pipeline.prepared),
            thermal_status: pipeline.thermal_status.clone(),
            profile: pipeline.profile.clone(),
            voices: pipeline.voices.clone(),
            load_stats: pipeline.load_stats.clone(),
        };
        let sa = shared_pipe.synthesize_stream(
            SynthesisRequest { text: "你好".into(), voice_id: "zh_narrator_calm".into(), speech_rate: 1.0 },
            CancelToken::new(), ThermalLevel::None,
        ).unwrap();
        let sb = shared_pipe.synthesize_stream(
            SynthesisRequest { text: "你好".into(), voice_id: "zh_story_warm".into(), speech_rate: 1.0 },
            CancelToken::new(), ThermalLevel::None,
        ).unwrap();
        let (pa, pb) = std::thread::scope(|s| {
            let ha = s.spawn(|| drain_i16(sa));
            let hb = s.spawn(|| drain_i16(sb));
            (ha.join().unwrap(), hb.join().unwrap())
        });
        assert_eq!(observed.load(Ordering::Acquire), 4);
        assert!(!pa.is_empty() && pa.iter().all(|&v| v == pa[0]));
        assert!(!pb.is_empty() && pb.iter().all(|&v| v == pb[0]));
        assert_eq!(pa[0], -pb[0]);
        drop(shared_pipe);
        assert_eq!(Arc::strong_count(&pipeline.prepared), 1);
    }

    // A replacement must reach the real streaming path, including its terminal error.
    struct Silence(usize);
    impl crate::runtime::decoder::StreamingDecoder<CodeFrames> for Silence {
        fn backend(&self) -> &'static str { "test_silence" }
        fn reset(&mut self) {}
        fn decode(&mut self, codes: &CodeFrames, _: &ClusterThreadPool, _: &CancelToken)
            -> Result<Vec<f32>, TtsError> {
            Ok(vec![0.0; codes.len() * self.0])
        }
    }
    let hop = pipeline.load_stats.code2wav_dims.total_upsample_rate;
    let pipeline = pipeline.with_decoder_factory(Arc::new(move || Ok(Box::new(Silence(hop)))));
    let mut silent = pipeline.synthesize_stream(
        SynthesisRequest { text: "你好".into(), voice_id: "zh_narrator_calm".into(), speech_rate: 1.0 },
        CancelToken::new(), ThermalLevel::None,
    ).unwrap();
    let mut received = 0;
    while let Some(meta) = silent.read_pcm_into(&mut buf).unwrap() {
        let n = meta.bytes_written as usize;
        assert!(buf[..n].iter().all(|&byte| byte == 0));
        received += n;
        if meta.is_final { break; }
    }
    assert!(received > 0);
    drop(silent);

    let injected = TtsError::Internal("test decoder unavailable".into());
    let failure = injected.clone();
    let pipeline = pipeline.with_decoder_factory(Arc::new(move || Err(failure.clone())));
    let mut stream = pipeline.synthesize_stream(
        SynthesisRequest {text: "你好".into(),voice_id:"zh_narrator_calm".into(),speech_rate:1.0},
        CancelToken::new(),ThermalLevel::None
    ).unwrap();
    assert_eq!(stream.read_pcm_into(&mut buf),Err(injected));
    drop(stream);

    let _ = std::fs::remove_dir_all(&dir);
}
