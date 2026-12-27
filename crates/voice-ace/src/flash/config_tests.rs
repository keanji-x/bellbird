use super::*;

fn manifest_json(target: &str, cap: usize, frames: usize, prefill: usize, p: usize, l: usize, backend: &str) -> String {
    let fp = "0123456789abcdef0123456789abcdef";
    let text_budget = p + l;
    let dit_seq = text_budget + 2 + frames;
    format!(
        r#"{{"schema_version":1,"model_fp":"{fp}","target_tag":"qnn:{target}","compile_options":{{"htp_arch":"{target}","lm_max_seq":{cap}}},"ace_bundle":{{"varlen":true,"capacity":{cap},"frames":{frames},"prefill":{prefill},"prompt_max":{p},"lyrics_max":{l},"text_budget":{text_budget},"dit_seq":{dit_seq},"decoder_backend":"{backend}"}}}}"#
    )
}

#[test]
fn parses_v79_short_and_v75_long_accel_manifests_and_rejects_legacy_bundle_manifest() {
    let s = AceConfig::from_manifest_json(&manifest_json("v79", 328, 128, 16, 122, 27, "vulkan")).unwrap();
    assert_eq!((s.target_arch().unwrap(), s.ctrl_width().unwrap(), s.tokens), (79, 512, 128));
    assert_eq!(s.condition_floats().unwrap(), 6058 * 128);

    let l = AceConfig::from_manifest_json(&manifest_json("v75", 1104, 768, 8, 147, 91, "qnn")).unwrap();
    assert_eq!((l.target_arch().unwrap(), l.ctrl_width().unwrap(), l.dit_prefix()), (75, 1280, 240));
    assert_eq!(l.condition_floats().unwrap(), 768 * 4864 + 256 + 238 * 1024);

    // Retired legacy `bundle_manifest.json` format (without `ace_bundle`) must be rejected.
    let legacy = r#"{"target":"v79","capacity":328,"frames":128,"prefill":16,"prompt_len":122,"lyrics_len":27,"dit_seq":279,"decoder_backend":"vulkan"}"#;
    assert!(AceConfig::from_manifest_json(legacy).is_err());
}

#[test]
fn rejects_invalid_manifest_configs() {
    for json in [
        manifest_json("v0", 328, 128, 16, 122, 27, "vulkan"),
        manifest_json("sm8750", 328, 128, 16, 122, 27, "vulkan"),
        manifest_json("v79", 24577, 128, 16, 122, 27, "vulkan"),
        manifest_json("v79", 7, 4, 8, 1, 1, "vulkan"),
        manifest_json("v79", 12, 4, 16, 1, 1, "vulkan"),
        manifest_json("v79", 328, 0, 16, 122, 27, "vulkan"),
        manifest_json("v79", 328, 128, 16, 0, 27, "vulkan"),
        manifest_json("v79", 328, 128, 16, 122, 27, "metal"),
        r#"{"target":"v79","capacity":328,"frames":128,"prefill":16,"prompt_len":122,"lyrics_len":27,"dit_seq":280}"#.into(),
    ] {
        assert!(AceConfig::from_manifest_json(&json).is_err(), "expected err: {json}");
    }
    let c = AceConfig::from_manifest_json(&manifest_json("v79", 328, 128, 16, 122, 27, "vulkan")).unwrap();
    for f in [
        (|x: &mut AceConfig| x.loop_depth = 3) as fn(&mut AceConfig),
        |x| x.dit_steps = 0,
        |x| x.dit_cache = 1,
        |x| x.dit_cache = 2,
        |x| x.dit_cache = 5,
        |x| x.tokens = 329,
    ] {
        let mut bad = c.clone();
        f(&mut bad);
        assert!(bad.validate().is_err());
    }
    for mode in [0, 3, 4] {
        let mut ok = c.clone();
        ok.dit_cache = mode;
        assert!(ok.validate().is_ok(), "dit_cache={mode} should be valid");
    }
    let mut ok_max_steps = c.clone();
    ok_max_steps.dit_steps = crate::flow::MAX_DIT_STEPS;
    assert!(ok_max_steps.validate().is_ok());
    for bad_steps in [crate::flow::MAX_DIT_STEPS + 1, usize::MAX] {
        let mut bad = c.clone();
        bad.dit_steps = bad_steps;
        assert!(bad.validate().is_err(), "dit_steps={bad_steps} should be rejected");
    }
    assert!(c.validate().is_ok());
}

#[test]
fn pack_recurrent_seq_pos_boundaries() {
    assert_eq!(pack_recurrent_seq_pos(0, 0).unwrap(), 0);
    assert_eq!(pack_recurrent_seq_pos(0, 0x00FF_FFFF).unwrap(), 0x00FF_FFFF);
    assert_eq!(pack_recurrent_seq_pos(3, 0).unwrap(), 0x0300_0000);
    assert_eq!(pack_recurrent_seq_pos(3, 0x00FF_FFFF).unwrap(), 0x03FF_FFFF);
    assert!(pack_recurrent_seq_pos(4, 0).is_err());
    assert!(pack_recurrent_seq_pos(255, 0).is_err());
    assert!(pack_recurrent_seq_pos(0, 0x0100_0000).is_err());
    assert!(pack_recurrent_seq_pos(3, 0x0100_0000).is_err());
}

#[test]
fn ctrl_width_and_condition_floats_match_python() {
    assert_eq!((ctrl_width(328, 16).unwrap(), ctrl_width(1104, 16).unwrap(), ctrl_width(8, 8).unwrap()), (512, 1280, 128));
    assert!(ctrl_width(7, 8).is_err() && ctrl_width(24577, 16).is_err() && ctrl_width(328, 0).is_err());
    assert_eq!(expected_condition_floats(122, 27, 128).unwrap(), 6058 * 128);
    assert_eq!(expected_condition_floats(147, 91, 768).unwrap(), 768 * 4864 + 256 + 238 * 1024);
    assert!(expected_condition_floats(0, 27, 128).is_err() && expected_condition_floats(usize::MAX, 1, 1).is_err());
}

#[test]
fn parses_flat_varlen_manifest_and_dir_discovery() {
    let fp = "0123456789abcdef0123456789abcdef";
    let flat = format!(
        r#"{{"schema_version":1,"model_fp":"{fp}","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v79","lm_max_seq":2048}},"ace_bundle":{{"varlen":true,"capacity":2048,"frames":768,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":1280,"prefill":16,"dit_masked":true,"front_split":true,"decoder_backend":"vulkan"}}}}"#
    );
    let v = AceConfig::from_manifest_json(&flat).unwrap();
    assert!(v.varlen && v.flat_layout);
    assert_eq!((v.capacity, v.frames, v.prompt_max, v.lyrics_max, v.text_budget, v.dit_seq, v.dit_prefix()), (2048, 768, 256, 384, 510, 1280, 512));
    assert_eq!(v.model_fp.unwrap()[0], 0x01);
    for bad in [
        r#"{"target":"v79","capacity":768,"frames":768,"prefill":16,"dit_seq":1280,"varlen":true,"prompt_max":256,"lyrics_max":384,"text_budget":510}"#,
        r#"{"target":"v79","capacity":2048,"frames":768,"prefill":16,"dit_seq":1280,"varlen":true,"prompt_max":256,"lyrics_max":384,"text_budget":0}"#,
        r#"{"model_fp":"BAD","compile_options":{"htp_arch":"v79","lm_max_seq":2048},"ace_bundle":{"varlen":true,"capacity":2048,"frames":768,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":1280,"prefill":16}}"#,
        r#"{"model_fp":"0123456789abcdef0123456789abcdef","compile_options":{"htp_arch":"v79","lm_max_seq":1024},"ace_bundle":{"varlen":true,"capacity":2048,"frames":768,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":1280,"prefill":16}}"#,
    ] {
        assert!(AceConfig::from_manifest_json(bad).is_err(), "{bad}");
    }
    let tmp = crate::TempTestDir::new("cfg_dir");
    std::fs::write(
        tmp.0.join("bundle_manifest.json"),
        r#"{"target":"v75","capacity":328,"frames":128,"prefill":16,"prompt_len":122,"lyrics_len":27,"dit_seq":279,"decoder_backend":"vulkan"}"#,
    )
    .unwrap();
    assert!(AceConfig::from_bundle_dir(&tmp.0).is_err(), "legacy bundle_manifest.json must not be discovered");
    std::fs::write(tmp.0.join("accel_bundle_manifest.json"), &flat).unwrap();
    assert!(AceConfig::from_bundle_dir(&tmp.0).unwrap().flat_layout);

    // verify_against_assets enforces model_fp binding on flat bundles and all 5 varlen dims.
    let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("bind.qtts"), 8, 4, 16, 16, 24, [0xAB; 16]);
    let mut bind = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: 8, frames: 4, prefill: 8, prompt_len: 16, lyrics_len: 16,
        dit_seq: 30, loop_depth: 2, dit_steps: 15, dit_cache: 0, tokens: 4,
        varlen: true, prompt_max: 16, lyrics_max: 16, text_budget: 24,
        flat_layout: true, model_fp: Some([0xAB; 16]), dspark: None, short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: RenderProfiles::default(), solver_override: None,
    };
    assert!(bind.verify_against_assets(&assets).is_ok());
    for mutate in [
        (|c: &mut AceConfig| c.model_fp = None) as fn(&mut AceConfig),
        |c| c.model_fp = Some([0xCD; 16]),
        |c| { c.capacity = 9; },
        |c| { c.prompt_max = 15; },
        |c| { c.lyrics_max = 15; },
        |c| { c.text_budget = 23; c.dit_seq = 29; },
        |c| { c.frames = 3; c.dit_seq = 29; },
    ] {
        let mut bad = bind.clone();
        mutate(&mut bad);
        assert!(bad.verify_against_assets(&assets).is_err());
    }
    bind.capacity = 16;
    bind.prompt_max = 16;
    assert!(bind.verify_against_assets(&assets).is_err());
}

#[test]
fn parses_and_validates_dspark_and_short_dit_metadata() {
    let fp = "0123456789abcdef0123456789abcdef";
    let v1 = format!(
        r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":2048}},"ace_bundle":{{"varlen":true,"capacity":2048,"frames":768,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":1280,"prefill":16,"dit_masked":true,"front_split":true}}}}"#
    );
    let c1 = AceConfig::from_manifest_json(&v1).unwrap();
    assert!(c1.dspark.is_none() && c1.short_dit.is_none() && c1.dspark_ctrl_width().is_err());

    let v2 = format!(
        r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":2048}},"ace_bundle":{{"varlen":true,"capacity":2048,"frames":768,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":1280,"prefill":16,"dit_masked":true,"front_split":true,"dspark":{{"block_size":8,"verify_n":8,"append_seq":1,"markov_asset":"dspark_markov.bin"}},"short_dit":{{"frames":128,"dit_seq":640}}}}}}"#
    );
    let c2 = AceConfig::from_manifest_json(&v2).unwrap();
    assert_eq!((c2.dspark_ctrl_width().unwrap(), c2.short_dit.as_ref().unwrap().frames, c2.dspark.as_ref().unwrap().layers), (2432, 128, 5));
    assert_eq!(dspark_ctrl_width(1104, 8).unwrap(), 1408);
    assert!(dspark_ctrl_width(0, 8).is_err() && dspark_ctrl_width(usize::MAX, 8).is_err());

    for bad in [
        v2.replace("\"block_size\":8", "\"block_size\":4"),
        v2.replace("\"verify_n\":8", "\"verify_n\":9"),
        v2.replace("\"append_seq\":1", "\"append_seq\":16"),
        v2.replace("\"append_seq\":1", "\"append_seq\":0"),
        v2.replace("\"verify_n\":8", "\"verify_n\":8,\"layers\":4"),
        v2.replace("\"verify_n\":8", "\"verify_n\":8,\"kv_heads\":4"),
        v2.replace("\"verify_n\":8", "\"verify_n\":8,\"head_dim\":128"),
        v2.replace("\"verify_n\":8", "\"verify_n\":8,\"width\":1024"),
        v2.replace("\"markov_asset\":\"dspark_markov.bin\"", "\"markov_asset\":\"../evil.bin\""),
        v2.replace("\"frames\":128", "\"frames\":769"),
        v2.replace("\"dit_seq\":640", "\"dit_seq\":641"),
    ] {
        assert!(AceConfig::from_manifest_json(&bad).is_err(), "expected err: {bad}");
    }
    // Retired non-varlen legacy `bundle_manifest.json` with short_dit must fail closed.
    let legacy_fixed = r#"{"target":"v79","capacity":328,"frames":256,"prefill":16,"prompt_len":10,"lyrics_len":20,"dit_seq":288,"short_dit":{"frames":128,"dit_seq":160}}"#;
    assert!(AceConfig::from_manifest_json(legacy_fixed).is_err());
}

#[test]
fn parses_and_validates_ace_v3_dual_text_short_dit() {
    let fp = "0123456789abcdef0123456789abcdef";
    let v3 = format!(
        r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"dit_masked":true,"front_split":true,"short_dit":{{"frames":256,"text_budget":126,"dit_seq":384}}}}}}"#
    );
    let c3 = AceConfig::from_manifest_json(&v3).unwrap();
    let sd = c3.short_dit.as_ref().unwrap();
    assert_eq!((sd.frames, sd.text_budget, sd.effective_text_budget(&c3), sd.dit_seq), (256, Some(126), 126, 384));

    // ace-v2 without short_dit.text_budget inherits cfg.text_budget.
    let v2_sd = ShortDitMeta { frames: 128, dit_seq: 640, text_budget: None };
    assert_eq!(v2_sd.effective_text_budget(&c3), 510);

    for bad in [
        v3.replace("\"text_budget\":126,\"dit_seq\":384", "\"text_budget\":0,\"dit_seq\":258"),
        v3.replace("\"text_budget\":126,\"dit_seq\":384", "\"text_budget\":511,\"dit_seq\":769"),
        v3.replace("\"text_budget\":126,\"dit_seq\":384", "\"text_budget\":126,\"dit_seq\":385"),
        // Non-varlen bundle with short_dit.text_budget must fail validation.
        r#"{"target":"v79","capacity":328,"frames":256,"prefill":16,"prompt_len":10,"lyrics_len":20,"dit_seq":288,"short_dit":{"frames":128,"text_budget":12,"dit_seq":160}}"#.to_string(),
    ] {
        assert!(AceConfig::from_manifest_json(&bad).is_err(), "expected err: {bad}");
    }
}

#[test]
fn parses_validates_and_defaults_render_profiles_in_both_manifests() {
    use crate::flow::{FlowCachePolicy, QualityProfile, TimeGrid};

    // 1. Default recipes match PR #223 bit-for-bit when omitted.
    let fp = "0123456789abcdef0123456789abcdef";
    let old_accel = format!(
        r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16}}}}"#
    );
    let c_old = AceConfig::from_manifest_json(&old_accel).unwrap();
    let rp = &c_old.render_profiles;
    assert_eq!(rp.fast.loop_depth, 1);
    assert_eq!(rp.fast.dit_steps, 5);
    assert_eq!(rp.fast.grid, TimeGrid::Power { gamma: 1.4 });
    assert!(!rp.fast.rk2);
    assert_eq!(
        rp.fast.cache,
        FlowCachePolicy::TaylorSeerDit01 {
            min_steps: 4,
            skip_steps: vec![2],
            damp_d0: 0.75,
            damp_d1: 0.65,
        }
    );
    assert_eq!(rp.balanced.loop_depth, 2);
    assert_eq!(rp.balanced.dit_steps, 6);
    assert_eq!(rp.balanced.grid, TimeGrid::Power { gamma: 1.5 });
    assert!(!rp.balanced.rk2);
    assert_eq!(rp.balanced.cache, FlowCachePolicy::None {});
    assert_eq!(rp.studio.loop_depth, 2);
    assert_eq!(rp.studio.dit_steps, 15);
    assert_eq!(rp.studio.grid, TimeGrid::Uniform {});
    assert!(rp.studio.rk2);
    assert_eq!(rp.studio.cache, FlowCachePolicy::None {});

    // Round-trip serialization directly on domain types.
    let json = serde_json::to_string(rp).unwrap();
    let roundtrip: RenderProfiles = serde_json::from_str(&json).unwrap();
    assert_eq!(&roundtrip, rp);

    // 2. Partial override in accel_bundle_manifest.json keeps omitted tiers at default.
    let custom_accel = format!(
        r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"render_profiles":{{"fast":{{"loop_depth":1,"dit_steps":7,"grid":{{"type":"power","gamma":1.6}},"rk2":false,"cache":{{"type":"taylor_seer_dit01","min_steps":5,"skip_steps":[2,4],"damp_d0":0.8,"damp_d1":0.5}}}}}}}}}}"#
    );
    let c_accel = AceConfig::from_manifest_json(&custom_accel).unwrap();
    assert_eq!(c_accel.render_profiles.get(QualityProfile::Fast).dit_steps, 7);
    assert_eq!(
        c_accel.render_profiles.get(QualityProfile::Fast).grid,
        TimeGrid::Power { gamma: 1.6 }
    );
    assert_eq!(
        c_accel.render_profiles.get(QualityProfile::Fast).cache,
        FlowCachePolicy::TaylorSeerDit01 {
            min_steps: 5,
            skip_steps: vec![2, 4],
            damp_d0: 0.8,
            damp_d1: 0.5,
        }
    );
    assert_eq!(c_accel.render_profiles.balanced, RenderProfiles::default().balanced);
    assert_eq!(c_accel.render_profiles.studio, RenderProfiles::default().studio);

    // 3. accel_bundle_manifest.json supports custom render_profiles including TimeGrid::Explicit.
    let custom_explicit = format!(
        r#"{{"schema_version":1,"model_fp":"{fp}","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"render_profiles":{{"fast":{{"loop_depth":2,"dit_steps":4,"grid":{{"type":"power","gamma":1.2}},"rk2":false,"cache":{{"type":"none"}}}},"balanced":{{"loop_depth":1,"dit_steps":8,"grid":{{"type":"uniform"}},"rk2":true,"cache":{{"type":"taylor_seer_dit01","min_steps":4,"skip_steps":[2],"damp_d0":0.75,"damp_d1":0.65}}}},"studio":{{"loop_depth":2,"dit_steps":4,"grid":{{"type":"explicit","timesteps":[1.0,0.7,0.4,0.15,0.0]}},"rk2":true,"cache":{{"type":"none"}}}}}}}}}}"#
    );
    let c_nested = AceConfig::from_manifest_json(&custom_explicit).unwrap();
    let custom_nested = custom_explicit.as_str();
    assert_eq!(c_nested.render_profiles.fast.loop_depth, 2);
    assert_eq!(c_nested.render_profiles.fast.cache, FlowCachePolicy::None {});
    assert_eq!(c_nested.render_profiles.balanced.loop_depth, 1);
    assert!(matches!(c_nested.render_profiles.balanced.cache, FlowCachePolicy::TaylorSeerDit01 { .. }));
    assert_eq!(
        c_nested.render_profiles.studio.grid,
        TimeGrid::Explicit { timesteps: vec![1.0, 0.7, 0.4, 0.15, 0.0] }
    );

    // Explicit time grid rejects mismatched dit_steps override without dit_cache.
    let mut mismatch = c_nested.clone();
    let err = mismatch.apply_profile_and_overrides(Some(QualityProfile::Studio), None, Some(6), None).unwrap_err();
    assert!(matches!(err, TtsError::InvalidArgument(_)), "expected InvalidArgument, got {err:?}");
    let mut exact = c_nested.clone();
    exact.apply_profile_and_overrides(Some(QualityProfile::Studio), None, Some(4), None).unwrap();
    exact.validate().unwrap();
    let mut legacy = c_nested.clone();
    legacy.apply_profile_and_overrides(Some(QualityProfile::Studio), None, Some(6), Some(0)).unwrap();
    legacy.validate().unwrap();

    // 4. deny_unknown_fields and invalid hyperparameters rejected strictly.
    for bad in [
        // Unknown tier key
        custom_accel.replace(r#""fast":"#, r#""ultra":"#),
        // Unknown field inside RenderProfile
        custom_accel.replace(r#""rk2":false"#, r#""rk2":false,"extra":1"#),
        // Unknown field inside grid
        custom_accel.replace(r#""gamma":1.6"#, r#""gamma":1.6,"foo":2"#),
        // Unknown field inside cache
        custom_accel.replace(r#""damp_d1":0.5"#, r#""damp_d1":0.5,"bar":3"#),
        // Invalid loop_depth
        custom_accel.replace(r#""loop_depth":1"#, r#""loop_depth":3"#),
        // Invalid gamma
        custom_accel.replace(r#""gamma":1.6"#, r#""gamma":0.05"#),
        custom_accel.replace(r#""gamma":1.6"#, r#""gamma":8.5"#),
        // Invalid damp
        custom_accel.replace(r#""damp_d0":0.8"#, r#""damp_d0":-0.1"#),
        custom_accel.replace(r#""damp_d1":0.5"#, r#""damp_d1":2.1"#),
        // Invalid skip_steps (step < 2, duplicate, empty)
        custom_accel.replace(r#""skip_steps":[2,4]"#, r#""skip_steps":[1]"#),
        custom_accel.replace(r#""skip_steps":[2,4]"#, r#""skip_steps":[2,2]"#),
        custom_accel.replace(r#""skip_steps":[2,4]"#, r#""skip_steps":[]"#),
        // Invalid min_steps
        custom_accel.replace(r#""min_steps":5"#, r#""min_steps":2"#),
        // Extra fields inside internally-tagged empty struct variants MUST be rejected
        custom_nested.replace(r#"{"type":"uniform"}"#, r#"{"type":"uniform","gamma":1.5}"#),
        custom_nested.replace(r#"{"type":"none"}"#, r#"{"type":"none","damp_d0":0.5}"#),
        // Deleted legacy 0-order dit1 cache policies MUST be rejected
        custom_nested.replace(r#"{"type":"none"}"#, r#"{"type":"reuse_dit1_odd"}"#),
        custom_nested.replace(r#"{"type":"none"}"#, r#"{"type":"reuse_dit1_interior"}"#),
        // Extra field or invalid schedule inside explicit time grid
        custom_nested.replace(r#"[1.0,0.7,0.4,0.15,0.0]"#, r#"[1.0,0.7,0.4,0.15,0.0],"extra":1"#),
        custom_nested.replace(r#"[1.0,0.7,0.4,0.15,0.0]"#, r#"[1.0,0.5,0.0]"#),
        custom_nested.replace(r#"[1.0,0.7,0.4,0.15,0.0]"#, r#"[0.9,0.7,0.4,0.15,0.0]"#),
        custom_nested.replace(r#"[1.0,0.7,0.4,0.15,0.0]"#, r#"[1.0,0.7,0.4,0.15,0.05]"#),
        custom_nested.replace(r#"[1.0,0.7,0.4,0.15,0.0]"#, r#"[1.0,0.4,0.7,0.15,0.0]"#),
        // Unreachable skip_steps (>= declared steps) and min_steps > declared steps MUST be rejected
        custom_accel.replace(r#""dit_steps":7"#, r#""dit_steps":5"#).replace(r#""skip_steps":[2,4]"#, r#""skip_steps":[5]"#),
        custom_accel.replace(r#""dit_steps":7"#, r#""dit_steps":3"#).replace(r#""min_steps":5"#, r#""min_steps":4"#),
    ] {
        assert!(AceConfig::from_manifest_json(&bad).is_err(), "expected err: {bad}");
    }
}

#[test]
fn rejects_retired_ace_v5_monolithic_dec_tail_manifest() {
    let fp = "85fffbd4f55bbdce2072f2503d3c3b80";
    let npu_json = r#"{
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
    let full = format!(
        r#"{{"model_fp":"{fp}","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"dit_masked":true,"front_split":true,"decoder_backend":"vulkan","npu_decoder":{npu_json}}}}}"#
    );
    let err = AceConfig::from_manifest_json(&full).unwrap_err();
    assert!(err.to_string().contains("retired"), "expected retired error, got: {err}");
}

fn encode_b64_std(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = if chunk.len() > 1 { chunk[1] as usize } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as usize } else { 0 };
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((b1 & 0x0F) << 2) | (b2 >> 6)] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[b2 & 0x3F] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn encode_f32_le_b64(vals: &[f32]) -> String {
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    encode_b64_std(&raw)
}

#[test]
fn decode_base64_f32_le_strict_rejections() {
    let vals = [1.0f32, -2.5, 0.25, 3.125, 0.0];
    let b64 = encode_f32_le_b64(&vals);
    assert_eq!(decode_base64_f32_le(&b64).unwrap(), vals);

    // 1-pad case (8 raw bytes -> 12 chars with '=')
    let two = [1.5f32, -0.5];
    let b64_two = encode_f32_le_b64(&two);
    assert!(b64_two.ends_with('=') && !b64_two.ends_with("=="));
    assert_eq!(decode_base64_f32_le(&b64_two).unwrap(), two);
    // Flip a trailing pad bit inside the last non-'=' char -> must fail.
    let mut bad_pad = b64_two.clone().into_bytes();
    let idx = bad_pad.len() - 2;
    assert_eq!(bad_pad[idx], b'8'); // value 60 (bottom 2 bits == 00)
    bad_pad[idx] = b'9'; // value 61 (bottom 2 bits == 01 -> non-zero pad bit)
    assert!(decode_base64_f32_le(std::str::from_utf8(&bad_pad).unwrap()).is_err());

    // 2-pad case (4 raw bytes -> 8 chars with "==")
    let one = [42.0f32];
    let b64_one = encode_f32_le_b64(&one);
    assert!(b64_one.ends_with("=="));
    assert_eq!(decode_base64_f32_le(&b64_one).unwrap(), one);
    let mut bad_pad2 = b64_one.clone().into_bytes();
    let idx2 = bad_pad2.len() - 3;
    assert_eq!(bad_pad2[idx2], b'g'); // value 32 (bottom 4 bits == 0000)
    bad_pad2[idx2] = b'h'; // value 33 (bottom 4 bits == 0001 -> non-zero pad bit)
    assert!(decode_base64_f32_le(std::str::from_utf8(&bad_pad2).unwrap()).is_err());

    // Invalid chars, whitespace, bad length, misplaced '=', non-4-byte raw, NaN/Inf.
    assert!(decode_base64_f32_le("").is_err());
    assert!(decode_base64_f32_le("AAA").is_err());
    assert!(decode_base64_f32_le("AA A").is_err());
    assert!(decode_base64_f32_le("AA$A").is_err());
    assert!(decode_base64_f32_le("AA==").is_err()); // 1 raw byte (not divisible by 4)
    assert!(decode_base64_f32_le("A=AA").is_err());
    assert!(decode_base64_f32_le("AAAA==AA").is_err());
    assert!(decode_base64_f32_le(&encode_f32_le_b64(&[f32::NAN])).is_err());
    assert!(decode_base64_f32_le(&encode_f32_le_b64(&[f32::INFINITY])).is_err());
    assert!(decode_base64_f32_le(&encode_f32_le_b64(&[f32::NEG_INFINITY])).is_err());
}

#[test]
fn parses_validates_ace_v6_micro_kernel_and_dspark_append_seqs() {
    let fp = "0123456789abcdef0123456789abcdef";
    let snake_vals: Vec<f32> = (0..(14 * 2 * 238)).map(|i| (i as f32) * 0.001).collect();
    let snake_b64 = encode_f32_le_b64(&snake_vals);
    let mk_json = format!(
        r#"{{
            "lo_subgraph": "dec_tail_lo",
            "mid_subgraph": "dec_tail_mid",
            "hi_subgraph": "dec_tail_hi",
            "x_input": "x",
            "snake_table_shape": [14, 2, 238],
            "snake_inputs": [
                {{"name": "a5_in", "row": 0, "offset": 0, "len": 14}},
                {{"name": "b5_in", "row": 1, "offset": 0, "len": 14}},
                {{"name": "a5_c1", "row": 0, "offset": 14, "len": 12}},
                {{"name": "b5_c1", "row": 1, "offset": 14, "len": 12}},
                {{"name": "a6_in", "row": 0, "offset": 26, "len": 38}},
                {{"name": "b6_in", "row": 1, "offset": 26, "len": 38}},
                {{"name": "a6_c1", "row": 0, "offset": 64, "len": 36}},
                {{"name": "b6_c1", "row": 1, "offset": 64, "len": 36}},
                {{"name": "a7_in", "row": 0, "offset": 100, "len": 70}},
                {{"name": "b7_in", "row": 1, "offset": 100, "len": 70}},
                {{"name": "a7_c1", "row": 0, "offset": 170, "len": 68}},
                {{"name": "b7_c1", "row": 1, "offset": 170, "len": 68}}
            ],
            "mid_snake_f32_le_b64": "{snake_b64}"
        }}"#
    );
    let full = format!(
        r#"{{
            "model_fp": "{fp}",
            "target_tag": "qnn:v79",
            "compile_options": {{"htp_arch": "v79", "lm_max_seq": 1152}},
            "ace_bundle": {{
                "varlen": true, "capacity": 1152, "frames": 256,
                "prompt_max": 256, "lyrics_max": 384, "text_budget": 510,
                "dit_seq": 768, "prefill": 16,
                "dspark": {{"block_size": 8, "verify_n": 8, "append_seq": 1, "append_seqs": [1, 4, 16]}},
                "npu_decoder": {{
                    "schema_version": 1, "sample_rate": 48000, "stft_scale": 4, "freq_bins": 2048,
                    "pre": {{"subgraph": "dec_pre", "input": "latent", "output": "pre_out", "input_shape": [128, 128], "output_shape": [2, 1024, 128, 8], "frames": 128, "halo_frames": 2, "stride_frames": 124}},
                    "front": {{"subgraph": "dec_front", "input": "side_in", "output": "b4_out", "input_shape": [1, 1024, 64, 8], "output_shape": [1, 512, 256, 128], "frames": 64, "halo_frames": 5, "stride_frames": 54}},
                    "tail": {{
                        "subgraph": "dec_tail_mid", "output": "spectrum", "output_shape": [1, 2, 80, 128],
                        "stft_frames": 80, "halo_stft": 9, "stride_stft": 62, "num_strips": 16, "b4_freq_bins": 128,
                        "strips": [
                            {{"input": "x", "b4_lo": 0, "b4_hi": 11, "out_lo": 0, "out_hi": 128}},
                            {{"input": "x", "b4_lo": 5, "b4_hi": 19, "out_lo": 128, "out_hi": 256}},
                            {{"input": "x", "b4_lo": 13, "b4_hi": 27, "out_lo": 256, "out_hi": 384}},
                            {{"input": "x", "b4_lo": 21, "b4_hi": 35, "out_lo": 384, "out_hi": 512}},
                            {{"input": "x", "b4_lo": 29, "b4_hi": 43, "out_lo": 512, "out_hi": 640}},
                            {{"input": "x", "b4_lo": 37, "b4_hi": 51, "out_lo": 640, "out_hi": 768}},
                            {{"input": "x", "b4_lo": 45, "b4_hi": 59, "out_lo": 768, "out_hi": 896}},
                            {{"input": "x", "b4_lo": 53, "b4_hi": 67, "out_lo": 896, "out_hi": 1024}},
                            {{"input": "x", "b4_lo": 61, "b4_hi": 75, "out_lo": 1024, "out_hi": 1152}},
                            {{"input": "x", "b4_lo": 69, "b4_hi": 83, "out_lo": 1152, "out_hi": 1280}},
                            {{"input": "x", "b4_lo": 77, "b4_hi": 91, "out_lo": 1280, "out_hi": 1408}},
                            {{"input": "x", "b4_lo": 85, "b4_hi": 99, "out_lo": 1408, "out_hi": 1536}},
                            {{"input": "x", "b4_lo": 93, "b4_hi": 107, "out_lo": 1536, "out_hi": 1664}},
                            {{"input": "x", "b4_lo": 101, "b4_hi": 115, "out_lo": 1664, "out_hi": 1792}},
                            {{"input": "x", "b4_lo": 109, "b4_hi": 123, "out_lo": 1792, "out_hi": 1920}},
                            {{"input": "x", "b4_lo": 117, "b4_hi": 128, "out_lo": 1920, "out_hi": 2048}}
                        ],
                        "micro_kernel": {mk_json}
                    }}
                }}
            }}
        }}"#
    );
    let cfg = AceConfig::from_manifest_json(&full).unwrap();
    let meta = cfg.npu_decoder.as_ref().unwrap();
    assert_eq!(
        meta.subgraph_ids(),
        vec!["dec_pre", "dec_front", "dec_tail_lo", "dec_tail_mid", "dec_tail_hi"]
    );
    assert_eq!(cfg.dspark.as_ref().unwrap().supported_append_seqs(), vec![1, 4, 16]);
    let mut nan_snake = snake_vals.clone();
    nan_snake[0] = f32::NAN;
    let nan_b64 = encode_f32_le_b64(&nan_snake);

    // Micro-kernel and append_seqs negative cases.
    for bad in [
        full.replace(r#""lo_subgraph": "dec_tail_lo""#, r#""lo_subgraph": "dec_tail_mid""#),
        full.replace(r#""hi_subgraph": "dec_tail_hi""#, r#""hi_subgraph": "dec_pre""#),
        full.replace(r#""output_shape": [1, 2, 80, 128]"#, r#""output_shape": [1, 2, 80, 2048]"#),
        full.replace(r#""b4_lo": 13, "b4_hi": 27"#, r#""b4_lo": 14, "b4_hi": 27"#),
        // Repeated interior B4 range (strip 2 repeating strip 1's [5, 19)) MUST be rejected.
        full.replace(r#""b4_lo": 13, "b4_hi": 27"#, r#""b4_lo": 5, "b4_hi": 19"#),
        // Swapped interior B4 ranges (strip 1 <-> strip 2) MUST be rejected.
        full.replace(
            r#"{"input": "x", "b4_lo": 5, "b4_hi": 19, "out_lo": 128, "out_hi": 256},
                            {"input": "x", "b4_lo": 13, "b4_hi": 27, "out_lo": 256, "out_hi": 384}"#,
            r#"{"input": "x", "b4_lo": 13, "b4_hi": 27, "out_lo": 128, "out_hi": 256},
                            {"input": "x", "b4_lo": 5, "b4_hi": 19, "out_lo": 256, "out_hi": 384}"#,
        ),
        // Bad strip[0] b4_hi yielding b4_halo == 0 MUST be rejected.
        full.replace(r#""b4_lo": 0, "b4_hi": 11"#, r#""b4_lo": 0, "b4_hi": 8"#),
        // Saturated halo (b4_halo >= core_hi_0 collapsing all strips to [0, 128)) MUST be rejected.
        {
            let mut v: serde_json::Value = serde_json::from_str(&full).unwrap();
            for s in v["ace_bundle"]["npu_decoder"]["tail"]["strips"].as_array_mut().unwrap() {
                s["b4_lo"] = serde_json::json!(0);
                s["b4_hi"] = serde_json::json!(128);
            }
            v.to_string()
        },
        full.replace(r#""name": "a5_in""#, r#""name": "x""#),
        full.replace(r#""name": "b5_in""#, r#""name": "a5_in""#),
        full.replace(r#""row": 1, "offset": 0, "len": 14"#, r#""row": 2, "offset": 0, "len": 14"#),
        full.replace(r#""offset": 170, "len": 68"#, r#""offset": 171, "len": 68"#),
        full.replace(r#""snake_table_shape": [14, 2, 238]"#, r#""snake_table_shape": [13, 2, 238]"#),
        full.replace(&snake_b64, "AAAA"),
        full.replace(&snake_b64, &nan_b64),
        full.replace(r#""append_seqs": [1, 4, 16]"#, r#""append_seqs": []"#),
        full.replace(r#""append_seqs": [1, 4, 16]"#, r#""append_seqs": [4, 16]"#),
        full.replace(r#""append_seqs": [1, 4, 16]"#, r#""append_seqs": [1, 4, 4]"#),
        full.replace(r#""append_seqs": [1, 4, 16]"#, r#""append_seqs": [0, 1, 4]"#),
        full.replace(r#""append_seqs": [1, 4, 16]"#, r#""append_seqs": [1, 1153]"#),
    ] {
        assert!(AceConfig::from_manifest_json(&bad).is_err(), "expected err for mutation");
    }

    // Backend resolution rules (auto / npu / vulkan / invalid / missing files) on ace-v6 micro-kernel.
    let tmp = crate::TempTestDir::new("dec_choice");
    assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, None).unwrap(), DecoderBackendChoice::Vulkan);
    assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("auto")).unwrap(), DecoderBackendChoice::Vulkan);
    assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("vulkan")).unwrap(), DecoderBackendChoice::Vulkan);
    assert!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("npu")).is_err());
    assert!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("metal")).is_err());
    for id in meta.subgraph_ids() {
        std::fs::write(tmp.0.join(format!("{id}.audit.json")), "{}").unwrap();
        std::fs::write(tmp.0.join(format!("{id}.ctx.onnx")), b"ctx").unwrap();
    }
    assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, None).unwrap(), DecoderBackendChoice::Npu);
    assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("npu")).unwrap(), DecoderBackendChoice::Npu);
    assert_eq!(resolve_decoder_backend_with_env(&cfg, &tmp.0, Some("VULKAN")).unwrap(), DecoderBackendChoice::Vulkan);
    let mut v4_cfg = cfg;
    v4_cfg.npu_decoder = None;
    assert_eq!(resolve_decoder_backend_with_env(&v4_cfg, &tmp.0, None).unwrap(), DecoderBackendChoice::Vulkan);
    assert!(resolve_decoder_backend_with_env(&v4_cfg, &tmp.0, Some("npu")).is_err());
}

#[test]
fn parses_non_qnn_accel_bundle_generically_and_preserves_qnn_strict_gates() {
    let fp = "0123456789abcdef0123456789abcdef";
    let base_meta = r#""ace_bundle":{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"decoder_backend":"coreml_ane"}"#;

    // Valid non-QNN bundle with explicit backend_id + target_tag.
    let cm = format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"coreml","target_tag":"coreml:ane",{base_meta}}}"#);
    let cfg = AceConfig::from_manifest_json(&cm).expect("valid coreml bundle");
    assert_eq!((cfg.backend_id.as_str(), cfg.target.as_str()), ("coreml", "ane"));
    assert!(cfg.target_arch().is_err(), "non-qnn target must not parse as QNN arch");
    assert!(cfg.validate().is_ok());

    // Valid non-QNN bundle with same-backend prefixed decoder_backend or "vulkan", and matching lm_max_seq.
    for dec in ["coreml", "coreml_ane", "coreml_gpu", "vulkan"] {
        let json = format!(
            r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"coreml","target_tag":"coreml:ane","compile_options":{{"lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"decoder_backend":"{dec}"}}}}"#
        );
        assert!(AceConfig::from_manifest_json(&json).is_ok(), "decoder_backend={dec}");
    }

    // Valid third backend ("litert") works generically with zero hardcoded backend lists.
    let litert = format!(
        r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"litert","target_tag":"litert:npu","ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"decoder_backend":"litert_gpu"}}}}"#
    );
    let litert_cfg = AceConfig::from_manifest_json(&litert).expect("generic third backend");
    assert_eq!((litert_cfg.expected_backend_id(), litert_cfg.expected_target_tag().as_str()), ("litert", "litert:npu"));
    assert!(litert_cfg.validate().is_ok());

    // Valid non-QNN inferred from target_tag when backend_id is omitted.
    let inferred = format!(r#"{{"schema_version":1,"model_fp":"{fp}","target_tag":"coreml:ane",{base_meta}}}"#);
    let inf_cfg = AceConfig::from_manifest_json(&inferred).unwrap();
    assert_eq!((inf_cfg.backend_id.as_str(), inf_cfg.target.as_str()), ("coreml", "ane"));

    // Reject invalid combinations and preserve QNN htp_arch / target_tag gates.
    for bad in [
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"coreml","target_tag":"qnn:v79",{base_meta}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"coreml",{base_meta}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"coreml","target_tag":"coreml:ane","compile_options":{{"htp_arch":"v79"}},{base_meta}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"coreml","target_tag":"coreml:ane","compile_options":{{"lm_max_seq":512}},{base_meta}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"qnn",{base_meta}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"qnn","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v75"}},{base_meta}}}"#),
        // Cross-backend decoder_backend and invalid backend_id / suffix checks.
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"qnn","compile_options":{{"htp_arch":"ane"}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"decoder_backend":"vulkan"}}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"qnn","target_tag":"qnn:ane","compile_options":{{"htp_arch":"ane"}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"decoder_backend":"vulkan"}}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"qnn","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v79"}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"decoder_backend":"qnn_unknown"}}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"qnn","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v79"}},{base_meta}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"coreml","target_tag":"coreml:ane","ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"decoder_backend":"qnn"}}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"coreml","target_tag":"coreml:ane","ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"decoder_backend":"coreml_"}}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"coreml","target_tag":"coreml:ane","ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"decoder_backend":"coreml_Bad"}}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"litert","target_tag":"litert:npu","ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"decoder_backend":"coreml_ane"}}}}"#),
        manifest_json("ane", 328, 128, 16, 122, 27, "vulkan"),
        manifest_json("v79", 328, 128, 16, 122, 27, "coreml_ane"),
        // include_decoder: Some(true) MUST NOT bypass cross-backend decoder_backend check.
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"qnn","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v79"}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"include_decoder":true,"decoder_backend":"coreml_ane"}}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"coreml","target_tag":"coreml:ane","ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"include_decoder":true,"decoder_backend":"qnn"}}}}"#),
        r#"{"target":"v79","capacity":328,"frames":128,"prefill":16,"prompt_len":122,"lyrics_len":27,"dit_seq":279,"include_decoder":true,"decoder_backend":"coreml_ane"}"#.into(),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"INVALID",{base_meta}}}"#),
        format!(r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"coreml","target_tag":"coreml:ane","ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"decoder_backend":"metal"}}}}"#),
    ] {
        assert!(AceConfig::from_manifest_json(&bad).is_err(), "expected err: {bad}");
    }

    // Legacy include_decoder: Some(true) inside ace_bundle with decoder_backend omitted stays compatible.
    let fp = "0123456789abcdef0123456789abcdef";
    let legacy_inc_only = format!(
        r#"{{"schema_version":1,"model_fp":"{fp}","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v79","lm_max_seq":328}},"ace_bundle":{{"varlen":true,"capacity":328,"frames":128,"prefill":16,"prompt_max":122,"lyrics_max":27,"text_budget":149,"dit_seq":279,"include_decoder":true}}}}"#
    );
    assert!(AceConfig::from_manifest_json(&legacy_inc_only).is_ok());

    // Runtime verify_against_backend positive/negative checks.
    use std::sync::Arc;
    struct FixedBe { id: &'static str, tag: &'static str, health: Arc<voice_runtime::AccelBackendHealth> }
    impl voice_runtime::AccelBackend for FixedBe {
        fn backend_id(&self) -> &str { self.id }
        fn target(&self) -> voice_runtime::AccelTarget { voice_runtime::AccelTarget::from_tag(self.tag).unwrap() }
        fn health(&self) -> &Arc<voice_runtime::AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: voice_runtime::PerfHint) -> Result<Arc<dyn voice_runtime::CompiledSubgraph>, TtsError> {
            Err(invalid("must not open"))
        }
    }
    let h = Arc::new(voice_runtime::AccelBackendHealth::new());
    let qnn_v79_cfg = AceConfig::from_manifest_json(&manifest_json("v79", 328, 128, 16, 122, 27, "vulkan")).unwrap();
    assert_eq!((cfg.expected_backend_id(), cfg.expected_target_tag().as_str()), ("coreml", "coreml:ane"));
    assert_eq!((qnn_v79_cfg.expected_backend_id(), qnn_v79_cfg.expected_target_tag().as_str()), ("qnn", "qnn:v79"));
    assert!(cfg.verify_against_backend(&FixedBe { id: "coreml", tag: "coreml:ane", health: h.clone() }).is_ok());
    assert!(qnn_v79_cfg.verify_against_backend(&FixedBe { id: "qnn", tag: "qnn:v79", health: h.clone() }).is_ok());
    assert!(matches!(
        cfg.verify_against_backend(&FixedBe { id: "qnn", tag: "qnn:v79", health: h.clone() }),
        Err(TtsError::InvalidArgument(_))
    ));
    assert!(matches!(
        qnn_v79_cfg.verify_against_backend(&FixedBe { id: "coreml", tag: "coreml:ane", health: h.clone() }),
        Err(TtsError::InvalidArgument(_))
    ));
    assert!(matches!(
        qnn_v79_cfg.verify_against_backend(&FixedBe { id: "qnn", tag: "qnn:v73", health: h.clone() }),
        Err(TtsError::InvalidArgument(_))
    ));

    // Non-QNN backend using a Hexagon-looking target ("litert:v79") must never be treated as QNN.
    let litert_v79_json = format!(
        r#"{{"schema_version":1,"model_fp":"{fp}","backend_id":"litert","target_tag":"litert:v79","ace_bundle":{{"varlen":true,"capacity":640,"frames":72,"prompt_max":128,"lyrics_max":128,"text_budget":250,"dit_seq":324,"prefill":16}}}}"#
    );
    let litert_v79_cfg = AceConfig::from_manifest_json(&litert_v79_json).expect("litert:v79 parses");
    assert_eq!(litert_v79_cfg.expected_target_tag(), "litert:v79");
    assert!(litert_v79_cfg.verify_against_backend(&FixedBe { id: "litert", tag: "litert:v79", health: h }).is_ok());
    assert!(litert_v79_cfg.target_arch().is_err(), "litert:v79 must not expose QNN target_arch");
    let tmp = crate::TempTestDir::new("litert_v79_qnn_reject");
    let mut fp_bytes = [0u8; 16];
    for i in 0..16 {
        fp_bytes[i] = u8::from_str_radix(&fp[i * 2..i * 2 + 2], 16).unwrap();
    }
    let assets = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("m.qtts"), 640, 72, 128, 128, 250, fp_bytes,
    ));
    assert!(crate::Flash::open_with_dirs_perf(&tmp.0, &tmp.0, &[], &litert_v79_cfg, &assets, voice_runtime::PerfHint::Balanced).is_err());
    assert!(crate::pipeline::AceMusicPipeline::open_with_backend(assets, None, tmp.0.clone(), litert_v79_cfg, 0, None).is_err());
}

#[test]
fn parses_and_validates_align_attn_metadata() {
    let fp = "0123456789abcdef0123456789abcdef";
    let accel_none = format!(
        r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16}}}}"#
    );
    assert!(AceConfig::from_manifest_json(&accel_none).unwrap().align_attn.is_none());

    let accel_defaults = format!(
        r#"{{"model_fp":"{fp}","compile_options":{{"htp_arch":"v79","lm_max_seq":1152}},"ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16,"align_attn":{{"shard":"music4","prefix_cap":512}}}}}}"#
    );
    let aa = AceConfig::from_manifest_json(&accel_defaults).unwrap().align_attn.unwrap();
    assert_eq!(aa.shard, "music4");
    assert_eq!(aa.prefix_cap, 512);
    assert_eq!(aa.lookahead_ms, 700);
    assert_eq!(aa.blank_prob, 0.20);

    let legacy_ok = r#"{"target":"v79","capacity":328,"frames":128,"prefill":16,"prompt_len":122,"lyrics_len":27,"dit_seq":279,"decoder_backend":"vulkan","align_attn":{"shard":"music4","prefix_cap":256,"lookahead_ms":650,"blank_prob":0.25}}"#;
    let legacy_aa = AceConfig::from_manifest_json(legacy_ok).unwrap().align_attn.unwrap();
    assert_eq!((legacy_aa.shard.as_str(), legacy_aa.prefix_cap, legacy_aa.lookahead_ms), ("music4", 256, 650));
    assert_eq!(legacy_aa.blank_prob, 0.25);

    let subnormal_ok = accel_defaults.replace(r#""prefix_cap":512"#, r#""prefix_cap":512,"blank_prob":1e-45"#);
    let sub_aa = AceConfig::from_manifest_json(&subnormal_ok).unwrap().align_attn.unwrap();
    assert!(sub_aa.blank_prob > 0.0 && sub_aa.blank_prob < 1.0);

    for bad in [
        accel_defaults.replace(r#""music4""#, r#""music6""#),
        accel_defaults.replace(r#""music4""#, r#""dit0""#),
        accel_defaults.replace(r#""prefix_cap":512"#, r#""prefix_cap":0"#),
        accel_defaults.replace(r#""prefix_cap":512"#, r#""prefix_cap":1153"#),
        accel_defaults.replace(r#""prefix_cap":512"#, r#""prefix_cap":512,"lookahead_ms":5001"#),
        accel_defaults.replace(r#""prefix_cap":512"#, r#""prefix_cap":512,"blank_prob":0.0"#),
        accel_defaults.replace(r#""prefix_cap":512"#, r#""prefix_cap":512,"blank_prob":-0.0"#),
        accel_defaults.replace(r#""prefix_cap":512"#, r#""prefix_cap":512,"blank_prob":0.99999999"#),
        accel_defaults.replace(r#""prefix_cap":512"#, r#""prefix_cap":512,"blank_prob":1.0"#),
        accel_defaults.replace(r#""prefix_cap":512"#, r#""prefix_cap":512,"blank_prob":-0.1"#),
        accel_defaults.replace(r#""prefix_cap":512"#, r#""prefix_cap":512,"extra":1"#),
    ] {
        assert!(AceConfig::from_manifest_json(&bad).is_err(), "expected err: {bad}");
    }
}
