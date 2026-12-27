use super::*;

const ZERO_SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[test]
fn flat_bundle_uses_bundle_dir_and_requires_bound_model_fp() {
    struct CaptureSg { h: Arc<AccelBackendHealth>, info: voice_hal::plugin_abi::AccelInfo }
    impl CompiledSubgraph for CaptureSg {
        fn subgraph_id(&self) -> &str { "cap" }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, _: &[TensorIn<'_>], _: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> { Ok(()) }
    }
    struct CaptureBackend { health: Arc<AccelBackendHealth>, seen: Mutex<Vec<(PathBuf, [u8; 16])>> }
    impl AccelBackend for CaptureBackend {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, _: &str, graph_dir: &Path, fp: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.seen.lock().unwrap().push((graph_dir.to_owned(), fp));
            let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(CaptureSg { h: self.health.clone(), info }))
        }
    }
    let runtime_tmp = TempTestDir::new("rt");
    let bundle_tmp = TempTestDir::new("bundle");
    let audit = format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,4]}},"outputs":{{"y":[1,4]}}}}"#);
    std::fs::write(bundle_tmp.0.join("front.audit.json"), &audit).unwrap();

    let no_fp = Arc::new(CaptureBackend { health: Arc::new(AccelBackendHealth::new()), seen: Mutex::new(Vec::new()) });
    let f_no_fp = Flash::from_backend(no_fp, &bundle_tmp.0, &["front"], PerfHint::Sustained, None, true, None, None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    assert!(f_no_fp.activate_npu().is_err());

    let be = Arc::new(CaptureBackend { health: Arc::new(AccelBackendHealth::new()), seen: Mutex::new(Vec::new()) });
    let assets = assets::tests::open_synth_assets(&bundle_tmp.0.join("m.qtts"), 8, 4, 16, 16, 24, [0x7E; 16]);
    let other = assets::tests::open_synth_assets(&bundle_tmp.0.join("b.qtts"), 8, 4, 16, 16, 24, [0x5A; 16]);
    let f_ok = Flash::from_backend(be.clone(), &bundle_tmp.0, &["front"], PerfHint::Sustained, None, true, Some([0x7E; 16]), Some((assets.model_fp(), assets.dims_tuple()))).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    f_ok.activate_npu().unwrap();
    assert_eq!(*be.seen.lock().unwrap(), vec![(bundle_tmp.0.clone(), [0x7E; 16])]);

    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: 8, frames: 4, prefill: 8, prompt_len: 16, lyrics_len: 16,
        dit_seq: 30, loop_depth: 2, dit_steps: 15, dit_cache: 0, tokens: 4,
        varlen: true, prompt_max: 16, lyrics_max: 16, text_budget: 24,
        flat_layout: true, model_fp: Some([0x7E; 16]), dspark: None, short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: RenderProfiles::default(), solver_override: None,
    };
    assert!(f_ok.verify_bound_assets(&cfg, &assets).is_ok() && f_ok.verify_bound_assets(&cfg, &other).is_err() && f_no_fp.verify_bound_assets(&cfg, &assets).is_err());
    assert!(Flash::open_with_dirs(&runtime_tmp.0, &bundle_tmp.0, &["front"], &cfg, &assets).is_err());
}

#[test]
fn shape_parse_rejects_malformed_and_overflow() {
    for d in [vec![], vec![0], vec![1; 5], vec![u32::MAX; 4], vec![5000, 5000]] {
        assert!(Shape::parse(&BTreeMap::from([("x".into(), d)])).is_err());
    }
    assert!(Shape::parse(&BTreeMap::new()).is_err());
    let two = BTreeMap::from([("a".into(), vec![1]), ("b".into(), vec![1])]);
    assert!(Shape::parse(&two).is_err());
    let ok = Shape::parse(&BTreeMap::from([("spectrum".into(), vec![2, 2, 512, 2048])])).unwrap();
    assert_eq!((ok.len, ok.rank), (4_194_304, 4));
}

#[test]
fn validate_subgraph_id_rejects_traversal() {
    for bad in ["", "..", "a..b", "a/b", "../x", "a\\b", "a b", "a-b"] {
        assert!(validate_subgraph_id(bad).is_err(), "{bad:?}");
    }
    for ok in ["music0", "dit2", "ace.decoder", "head_raw", "lyrics0"] {
        assert!(validate_subgraph_id(ok).is_ok(), "{ok:?}");
    }
}

#[test]
fn resolve_prefill_chunk_matches_plugin_pf16_contract() {
    assert_eq!(resolve_prefill_chunk(true, Some(16), 16), 16);
    assert_eq!(resolve_prefill_chunk(false, Some(16), 16), 1);
    assert_eq!(resolve_prefill_chunk(true, Some(8), 8), 1);
    assert_eq!(resolve_prefill_chunk(true, Some(8), 16), 1);
    assert_eq!(resolve_prefill_chunk(true, None, 16), 1);
}

#[test]
fn recurrent_and_stateless_pf8_validation() {
    let rec_pf16: Spec = serde_json::from_str(&format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,2048],"ctrl_in":[1,512],"gdn_in":[6576,128],"k_in":[4,328,128],"v_in":[4,328,128]}},"outputs":{{"hidden_out":[1,2048]}},"pf_inputs":{{"hidden_in":[16,2048],"ctrl_in":[16,512],"gdn_in":[6576,128],"k_in":[4,328,128],"v_in":[4,328,128]}},"pf_outputs":{{"hidden_out":[16,2048]}}}}"#
    )).unwrap();
    let rec = validate_recurrent_spec(&rec_pf16, 328, 2048, 512, 16, false).unwrap();
    assert_eq!(rec.valid_ns, vec![1, 16]);
    assert_eq!(validate_recurrent_call(&rec, 16 * 2048, 16 * 512, 16 * 2048, 16, 312).unwrap(), (16, 2048, 512));
    assert!(validate_recurrent_call(&rec, 16 * 2048, 16 * 512, 16 * 2048, 16, 313).is_err());
    assert!(validate_recurrent_call(&rec, 8 * 2048, 8 * 512, 8 * 2048, 8, 0).is_err());
    assert!(validate_recurrent_call(&rec, 2047, 512, 2048, 1, 0).is_err());

    // Regression: manifest cap=328 vs graph k_in cap=344 share ctrl_width=512 and must fail fast.
    let cap_mismatch: Spec = serde_json::from_str(&format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,2048],"ctrl_in":[1,512],"gdn_in":[6576,128],"k_in":[4,344,128],"v_in":[4,344,128]}},"outputs":{{"hidden_out":[1,2048]}}}}"#
    )).unwrap();
    assert!(validate_recurrent_spec(&cap_mismatch, 328, 2048, 512, 1, false).is_err());
    assert!(validate_recurrent_spec(&rec_pf16, 328, 2048, 640, 1, false).is_err());
    assert!(validate_recurrent_spec(&rec_pf16, 328, 1024, 512, 1, false).is_err());
    assert!(validate_recurrent_spec(&cap_mismatch, 344, 2048, 512, 16, false).is_err());
    assert!(check_recurrent_match(&rec, 328, 2048, 512).is_ok());
    assert!(check_recurrent_match(&rec, 344, 2048, 512).is_err() && check_recurrent_match(&rec, 328, 1024, 512).is_err() && check_recurrent_match(&rec, 328, 2048, 640).is_err());

    let pf8: Spec = serde_json::from_str(&format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,2048]}},"outputs":{{"y":[1,2048]}},"pf_inputs":{{"x":[16,2048]}},"pf_outputs":{{"y":[16,2048]}},"v8_inputs":{{"x":[8,2048]}},"v8_outputs":{{"y":[8,2048]}}}}"#
    )).unwrap();
    assert_eq!(parse_stateless_pfs(&pf8, false, false).unwrap().len(), 0);
    assert_eq!(parse_stateless_pfs(&pf8, false, true).unwrap()[0].0.len, 8 * 2048);
    assert_eq!(parse_stateless_pfs(&pf8, true, true).unwrap().len(), 2);
    let half: Spec = serde_json::from_str(&format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,2048]}},"outputs":{{"y":[1,2048]}},"pf_inputs":{{"x":[16,2048]}}}}"#
    )).unwrap();
    assert!(parse_stateless_pfs(&half, false, false).is_err());

    // Recurrent .v8 verify + optional tap_out / gdn_trace + KvPairStateful wrapper tests.
    type TensorLog = Arc<Mutex<Vec<(String, Vec<u32>, usize)>>>;
    struct SpySg { h: Arc<AccelBackendHealth>, info: voice_hal::plugin_abi::AccelInfo, li: TensorLog, lo: TensorLog, sp: Arc<Mutex<u32>>, calls: Arc<Mutex<usize>> }
    impl CompiledSubgraph for SpySg {
        fn subgraph_id(&self) -> &str { "spy" }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, ins: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], p: &AccelRunParams) -> Result<(), String> {
            *self.calls.lock().unwrap() += 1;
            *self.li.lock().unwrap() = ins.iter().map(|t| (t.name.to_string_lossy().into(), t.dims[..t.rank as usize].to_vec(), t.data.len())).collect();
            *self.lo.lock().unwrap() = outs.iter().map(|t| (t.name.to_string_lossy().into(), t.dims[..t.rank as usize].to_vec(), t.data.len())).collect();
            *self.sp.lock().unwrap() = p.seq_pos;
            for o in outs.iter_mut() { o.data.fill(1.0); }
            Ok(())
        }
    }
    struct SpyBe { h: Arc<AccelBackendHealth>, li: TensorLog, lo: TensorLog, sp: Arc<Mutex<u32>>, calls: Arc<Mutex<usize>> }
    impl AccelBackend for SpyBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(SpySg { h: self.h.clone(), info, li: self.li.clone(), lo: self.lo.clone(), sp: self.sp.clone(), calls: self.calls.clone() }))
        }
    }
    let tmp = TempTestDir::new("ext_wrappers");
    let (rec_dir, kp_dir) = (tmp.0.join("music0"), tmp.0.join("dspark_draft"));
    std::fs::create_dir_all(&rec_dir).unwrap();
    std::fs::create_dir_all(&kp_dir).unwrap();
    std::fs::write(rec_dir.join("music0.v8.ctx.onnx"), b"stub").unwrap();
    std::fs::write(rec_dir.join("audit.json"), format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,4],"ctrl_in":[1,128],"gdn_in":[2,4],"k_in":[2,16,4],"v_in":[2,16,4]}},"outputs":{{"hidden_out":[1,4],"gdn_out":[2,4],"k_new":[2,1,4],"v_new":[2,1,4]}},"v8_inputs":{{"hidden_in":[8,4],"ctrl_in":[8,128],"gdn_in":[2,4],"k_in":[2,16,4],"v_in":[2,16,4]}},"v8_outputs":{{"hidden_out":[8,4],"gdn_out":[2,4],"k_new":[2,8,4],"v_new":[2,8,4],"tap_out":[8,4],"gdn_trace":[3,4]}}}}"#
    )).unwrap();
    let kp_audit = format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,4],"ctrl_in":[8,384],"k_in":[5,2,16,256],"v_in":[5,2,16,256]}},"outputs":{{"hidden_out":[8,4]}},"append_inputs":{{"taps_in":[1,8],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#
    );
    std::fs::write(kp_dir.join("audit.json"), &kp_audit).unwrap();
    std::fs::write(kp_dir.join("dspark_draft.append.ctx.onnx"), b"stub").unwrap();
    let (li, lo, sp, calls) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(0)), Arc::new(Mutex::new(0)));
    let mk = |c: &Arc<Mutex<usize>>| Arc::new(SpyBe { h: Arc::new(AccelBackendHealth::new()), li: li.clone(), lo: lo.clone(), sp: sp.clone(), calls: c.clone() });
    let exp = ExpectedRecurrent { capacity: 16, hidden: 4, ctrl_w: 128, prefill: 1 };
    let flash = Flash::from_backend(mk(&calls), &tmp.0, &["music0", "dspark_draft"], PerfHint::Burst, Some(exp), false, None, None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    flash.activate_npu().unwrap();
    assert_eq!(flash.recurrent_verify_info("music0").unwrap().unwrap(), RecurrentVerifyInfo { verify_n: 8, gdn_shape: (2, 4), tap_cols: Some(4), trace_shape: Some((3, 4)) });
    let (mut ho, mut tap, mut tr, mut go) = (vec![0.0; 32], vec![0.0; 32], vec![0.0; 12], vec![0.0; 8]);
    flash.run_recurrent_slot_ext("music0", &[0.0; 32], &[0.0; 8 * 128], 8, 1, 4, &mut ho, RecurrentExtArgs { gdn_override: Some(&[0.5; 8]), tap_out: Some(&mut tap), gdn_trace_out: Some(&mut tr), gdn_out: Some(&mut go), align_attn_out: None }, &CancelToken::new()).unwrap();
    assert_eq!(*sp.lock().unwrap(), config::pack_recurrent_seq_pos(1, 4).unwrap());
    assert_eq!(li.lock().unwrap().iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), vec!["hidden_in", "ctrl_in", "gdn_in"]);
    assert_eq!(lo.lock().unwrap().iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), vec!["hidden_out", "tap_out", "gdn_trace", "gdn_out"]);

    let mut dho = vec![0.0; 32];
    flash.run_kv_pair_draft("dspark_draft", &[0.0; 32], &[0.0; 8 * 384], 0, 5, &mut dho, &CancelToken::new()).unwrap();
    assert_eq!(lo.lock().unwrap().len(), 1);
    for m in 1..=8 {
        let c0 = *calls.lock().unwrap();
        let taps = vec![0.0f32; m * 8];
        flash.append_kv_pair_rows("dspark_draft", 0, 0, &taps, m, &CancelToken::new()).unwrap();
        assert!(lo.lock().unwrap().is_empty());
        assert_eq!((*calls.lock().unwrap() - c0, *sp.lock().unwrap()), (m, config::pack_recurrent_seq_pos(0, m - 1).unwrap()));
    }
    // Negative: bad append_seq/head_dim/extra I/O, missing/shadowed append, and capacity mismatch fail before FFI.
    let calls_before = *calls.lock().unwrap();
    assert!(flash.run_kv_pair_append("dspark_draft", &[0.0; 16], &[0.0; 512], 2, 0, 5, &CancelToken::new()).is_err());
    assert_eq!(*calls.lock().unwrap(), calls_before);
    for bad_kp in [
        kp_audit.replace(",256]", ",128]"),
        kp_audit.replace("[1,8]", "[8,8]").replace("[1,256]", "[8,256]").replace("[5,2,1,256]", "[5,2,8,256]"),
        kp_audit.replace(r#""rope_in":[1,256]"#, r#""rope_in":[1,256],"extra":[1,1]"#),
        kp_audit.replace(r#""v_new":[5,2,1,256]"#, r#""v_new":[5,2,1,256],"extra":[1,1]"#),
    ] {
        std::fs::write(kp_dir.join("audit.json"), &bad_kp).unwrap();
        let fb = Flash::from_backend(mk(&calls), &tmp.0, &["dspark_draft"], PerfHint::Burst, Some(exp), false, None, None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
        assert!(fb.activate_npu().is_err(), "expected reject: {bad_kp}");
    }
    assert_eq!(*calls.lock().unwrap(), calls_before);
    std::fs::write(kp_dir.join("audit.json"), &kp_audit).unwrap();
    std::fs::write(kp_dir.join("dspark_draft.v8.ctx.onnx"), b"shadow").unwrap();
    let f_sh = Flash::from_backend(mk(&calls), &tmp.0, &["dspark_draft"], PerfHint::Burst, Some(exp), false, None, None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    f_sh.activate_npu().unwrap();
    assert!(f_sh.append_kv_pair_rows("dspark_draft", 0, 0, &[0.0; 8], 1, &CancelToken::new()).is_err());
    assert_eq!(*calls.lock().unwrap(), calls_before);
    let _ = std::fs::remove_file(kp_dir.join("dspark_draft.v8.ctx.onnx"));
    let _ = std::fs::remove_file(kp_dir.join("dspark_draft.append.ctx.onnx"));
    let f_no = Flash::from_backend(mk(&calls), &tmp.0, &["dspark_draft"], PerfHint::Burst, Some(exp), false, None, None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    f_no.activate_npu().unwrap();
    assert!(f_no.run_kv_pair_append("dspark_draft", &[0.0; 8], &[0.0; 256], 1, 0, 0, &CancelToken::new()).is_err());
    assert_eq!(*calls.lock().unwrap(), calls_before);
    let f_cap = Flash::from_backend(mk(&calls), &tmp.0, &["dspark_draft"], PerfHint::Burst, Some(ExpectedRecurrent { capacity: 32, ..exp }), false, None, None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    assert!(f_cap.activate_npu().is_err());

    // Multi-input stateless matching (order-independent, rejects missing/extra/dup/bad len).
    let multi = BTreeMap::from([("x".into(), vec![4, 2]), ("valid_mask".into(), vec![4, 1])]);
    let shapes = Shape::parse_all(&multi).unwrap();
    let (x, m) = (vec![0.0f32; 8], vec![1.0f32; 4]);
    assert!(build_multi_tensor_ins(&shapes, &[("valid_mask", &m), ("x", &x)]).is_ok());
    assert!(build_multi_tensor_ins(&shapes, &[("x", &x)]).is_err());
    assert!(build_multi_tensor_ins(&shapes, &[("x", &x), ("x", &x)]).is_err());
    assert!(build_multi_tensor_ins(&shapes, &[("x", &x), ("other", &m)]).is_err());
    assert!(build_multi_tensor_ins(&shapes, &[("x", &x[..7]), ("valid_mask", &m)]).is_err());
}

#[test]
fn parse_perf_hint_defaults_to_burst_and_honors_overrides() {
    assert_eq!(parse_perf_hint(None), PerfHint::Burst);
    assert_eq!(parse_perf_hint(Some("burst")), PerfHint::Burst);
    assert_eq!(parse_perf_hint(Some("balanced")), PerfHint::Balanced);
    assert_eq!(parse_perf_hint(Some("sustained")), PerfHint::Sustained);
    assert_eq!(parse_perf_hint(Some("eco")), PerfHint::Eco);
    assert_eq!(parse_perf_hint(Some("low_balanced")), PerfHint::Eco);
    assert_eq!(parse_perf_hint(Some("  LOW_BALANCED ")), PerfHint::Eco);
    assert_eq!(parse_perf_hint(Some("unknown")), PerfHint::Burst);
    assert_eq!(parse_perf_hint(Some("")), PerfHint::Burst);
    if std::env::var_os("ACE_PERF_HINT").is_none() {
        assert_eq!(perf_hint_from_env(), PerfHint::Burst);
    }
}

#[test]
fn select_stage_perf_hints_policy_and_env_overrides() {
    // Default policy matrix (no env overrides).
    assert_eq!(
        select_stage_perf_hints_with_env(false, ThermalLevel::None, None, None),
        (PerfHint::Burst, PerfHint::Eco)
    );
    assert_eq!(
        select_stage_perf_hints_with_env(true, ThermalLevel::None, None, None),
        (PerfHint::Burst, PerfHint::Eco)
    );
    assert_eq!(
        select_stage_perf_hints_with_env(false, ThermalLevel::Light, None, None),
        (PerfHint::Burst, PerfHint::Eco)
    );
    assert_eq!(
        select_stage_perf_hints_with_env(true, ThermalLevel::Light, None, None),
        (PerfHint::Burst, PerfHint::Eco)
    );
    assert_eq!(
        select_stage_perf_hints_with_env(false, ThermalLevel::Moderate, None, None),
        (PerfHint::Sustained, PerfHint::Eco)
    );
    assert_eq!(
        select_stage_perf_hints_with_env(true, ThermalLevel::Moderate, None, None),
        (PerfHint::Sustained, PerfHint::Eco)
    );
    for level in [ThermalLevel::Severe, ThermalLevel::Critical] {
        assert_eq!(
            select_stage_perf_hints_with_env(false, level, None, None),
            (PerfHint::Balanced, PerfHint::Eco)
        );
        assert_eq!(
            select_stage_perf_hints_with_env(true, level, None, None),
            (PerfHint::Balanced, PerfHint::Eco)
        );
    }

    // Global ACE_PERF_HINT override applies to both stages; ACE_FLOW_PERF_HINT overrides flow.
    assert_eq!(
        select_stage_perf_hints_with_env(false, ThermalLevel::Critical, Some("burst"), None),
        (PerfHint::Burst, PerfHint::Burst)
    );
    assert_eq!(
        select_stage_perf_hints_with_env(false, ThermalLevel::None, Some("sustained"), Some("low_balanced")),
        (PerfHint::Sustained, PerfHint::Eco)
    );
    assert_eq!(
        select_stage_perf_hints_with_env(false, ThermalLevel::None, None, Some("eco")),
        (PerfHint::Burst, PerfHint::Eco)
    );
    assert_eq!(
        select_stage_perf_hints_with_env(false, ThermalLevel::None, None, Some("bogus")),
        (PerfHint::Burst, PerfHint::Eco)
    );

    // Text encoder defaults to Sustained and honors ACE_PERF_HINT.
    assert_eq!(select_text_perf_hint_with_env(None), PerfHint::Sustained);
    assert_eq!(select_text_perf_hint_with_env(Some("low_balanced")), PerfHint::Eco);
    assert_eq!(select_text_perf_hint_with_env(Some("burst")), PerfHint::Burst);
}

#[test]
fn flash_dynamic_perf_hint_updates_run_params_without_reopen() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct PerfSpySg {
        h: Arc<AccelBackendHealth>,
        info: voice_hal::plugin_abi::AccelInfo,
        seen_perfs: Arc<Mutex<Vec<u32>>>,
    }
    impl CompiledSubgraph for PerfSpySg {
        fn subgraph_id(&self) -> &str { "front" }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            self.seen_perfs.lock().unwrap().push(params.perf_hint);
            outs[0].data.fill(0.0);
            Ok(())
        }
    }
    struct PerfSpyBe {
        h: Arc<AccelBackendHealth>,
        opens: Arc<AtomicUsize>,
        seen_perfs: Arc<Mutex<Vec<u32>>>,
    }
    impl AccelBackend for PerfSpyBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.opens.fetch_add(1, Ordering::SeqCst);
            let info = voice_hal::plugin_abi::AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into(),
            };
            Ok(Arc::new(PerfSpySg { h: self.h.clone(), info, seen_perfs: self.seen_perfs.clone() }))
        }
    }

    let tmp = TempTestDir::new("dyn_perf");
    std::fs::write(
        tmp.0.join("front.audit.json"),
        format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,4]}},"outputs":{{"y":[1,4]}}}}"#),
    ).unwrap();
    let opens = Arc::new(AtomicUsize::new(0));
    let seen_perfs = Arc::new(Mutex::new(Vec::new()));
    let be = Arc::new(PerfSpyBe { h: Arc::new(AccelBackendHealth::new()), opens: opens.clone(), seen_perfs: seen_perfs.clone() });
    let flash = Flash::from_backend(be, &tmp.0, &["front"], PerfHint::Burst, None, true, Some([0x33; 16]), None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    flash.activate_npu().unwrap();

    let x = [0.0f32; 4];
    let cancel = CancelToken::new();
    flash.run("front", &x, &cancel).unwrap();
    flash.set_perf_hint(PerfHint::Sustained);
    flash.run("front", &x, &cancel).unwrap();
    flash.set_perf_hint(PerfHint::Eco);
    flash.run("front", &x, &cancel).unwrap();
    flash.set_perf_hint(PerfHint::Balanced);
    flash.run("front", &x, &cancel).unwrap();

    assert_eq!(opens.load(Ordering::SeqCst), 1);
    assert_eq!(
        *seen_perfs.lock().unwrap(),
        vec![
            voice_hal::plugin_abi::AccelPerfHint::Burst as u32,
            voice_hal::plugin_abi::AccelPerfHint::Sustained as u32,
            voice_hal::plugin_abi::AccelPerfHint::Eco as u32,
            voice_hal::plugin_abi::AccelPerfHint::Balanced as u32,
        ]
    );
}

#[test]
fn flash_short_locks_allow_park_during_run_and_activate() {
    use std::sync::{atomic::{AtomicBool, Ordering}, Condvar};

    struct BlockingSg {
        h: Arc<AccelBackendHealth>,
        info: voice_hal::plugin_abi::AccelInfo,
        entered: Arc<(Mutex<bool>, Condvar)>,
        release: Arc<(Mutex<bool>, Condvar)>,
        dropped: Arc<AtomicBool>,
    }
    impl Drop for BlockingSg {
        fn drop(&mut self) { self.dropped.store(true, Ordering::SeqCst); }
    }
    impl CompiledSubgraph for BlockingSg {
        fn subgraph_id(&self) -> &str { "blk" }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            {
                let (mu, cv) = &*self.entered;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            }
            let (mu, cv) = &*self.release;
            let mut g = mu.lock().unwrap();
            while !*g { g = cv.wait(g).unwrap(); }
            for o in outs { o.data.fill(1.0); }
            Ok(())
        }
    }
    struct BlockingBe {
        h: Arc<AccelBackendHealth>,
        open_entered: Arc<(Mutex<bool>, Condvar)>,
        open_release: Arc<(Mutex<bool>, Condvar)>,
        run_entered: Arc<(Mutex<bool>, Condvar)>,
        run_release: Arc<(Mutex<bool>, Condvar)>,
        sg_dropped: Arc<AtomicBool>,
        block_open: AtomicBool,
    }
    impl AccelBackend for BlockingBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            if self.block_open.load(Ordering::SeqCst) {
                {
                    let (mu, cv) = &*self.open_entered;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
                let (mu, cv) = &*self.open_release;
                let mut g = mu.lock().unwrap();
                while !*g { g = cv.wait(g).unwrap(); }
            }
            let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(BlockingSg { h: self.h.clone(), info, entered: self.run_entered.clone(), release: self.run_release.clone(), dropped: self.sg_dropped.clone() }))
        }
    }

    let tmp = TempTestDir::new("flash_short_lock");
    std::fs::write(tmp.0.join("front.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,4]}},"outputs":{{"y":[1,4]}}}}"#)).unwrap();
    let open_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let open_release = Arc::new((Mutex::new(false), Condvar::new()));
    let run_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let run_release = Arc::new((Mutex::new(false), Condvar::new()));
    let sg_dropped = Arc::new(AtomicBool::new(false));
    let be = Arc::new(BlockingBe {
        h: Arc::new(AccelBackendHealth::new()),
        open_entered: open_entered.clone(), open_release: open_release.clone(),
        run_entered: run_entered.clone(), run_release: run_release.clone(),
        sg_dropped: sg_dropped.clone(), block_open: AtomicBool::new(true),
    });
    let flash = Arc::new(Flash::from_backend(be.clone(), &tmp.0, &["front"], PerfHint::Burst, None, true, Some([0x11; 16]), None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true))));

    // 1. park_npu completes immediately while activate_npu is blocked in open_subgraph;
    //    the superseded activation returns Err(Cancelled) and drops the built subgraph.
    let f_act = flash.clone();
    let act_th = std::thread::spawn(move || f_act.activate_npu());
    {
        let (mu, cv) = &*open_entered;
        let mut g = mu.lock().unwrap();
        while !*g { g = cv.wait(g).unwrap(); }
    }
    flash.park_npu().unwrap();
    {
        let (mu, cv) = &*open_release;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    assert!(matches!(act_th.join().unwrap(), Err(TtsError::Cancelled)));
    assert_eq!(flash.residency(), ResidencyState::Parked);
    assert!(sg_dropped.load(Ordering::SeqCst));

    // 2. park_npu completes immediately while run_into is blocked inside run_guarded;
    //    run_into still finishes cleanly via its cloned Arc, then drops the subgraph.
    sg_dropped.store(false, Ordering::SeqCst);
    be.block_open.store(false, Ordering::SeqCst);
    flash.activate_npu().unwrap();
    let f_run = flash.clone();
    let run_th = std::thread::spawn(move || f_run.run("front", &[0.0; 4], &CancelToken::new()));
    {
        let (mu, cv) = &*run_entered;
        let mut g = mu.lock().unwrap();
        while !*g { g = cv.wait(g).unwrap(); }
    }
    flash.park_npu().unwrap();
    assert_eq!(flash.residency(), ResidencyState::Parked);
    assert!(!sg_dropped.load(Ordering::SeqCst), "in-flight run holds Arc until completion");
    {
        let (mu, cv) = &*run_release;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    assert_eq!(run_th.join().unwrap().unwrap(), vec![1.0; 4]);
    assert!(sg_dropped.load(Ordering::SeqCst));
}

#[test]
fn flash_concurrent_activate_no_lock_and_partial_failure_drops_outside_lock() {
    use std::sync::{atomic::{AtomicUsize, Ordering}, Condvar};

    struct CountSg { id: String, h: Arc<AccelBackendHealth>, info: voice_hal::plugin_abi::AccelInfo, drops: Arc<AtomicUsize> }
    impl Drop for CountSg { fn drop(&mut self) { self.drops.fetch_add(1, Ordering::SeqCst); } }
    impl CompiledSubgraph for CountSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            for o in outs { o.data.fill(1.0); }
            Ok(())
        }
    }
    struct RaceBe {
        h: Arc<AccelBackendHealth>,
        calls: AtomicUsize,
        drops: Arc<AtomicUsize>,
        first_entered: Arc<(Mutex<bool>, Condvar)>,
        first_release: Arc<(Mutex<bool>, Condvar)>,
        fail_second: std::sync::atomic::AtomicBool,
    }
    impl AccelBackend for RaceBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_second.load(Ordering::SeqCst) {
                if id == "b" {
                    return Err(TtsError::Internal("partial open failure".into()));
                }
            } else if n == 0 {
                {
                    let (mu, cv) = &*self.first_entered;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
                let (mu, cv) = &*self.first_release;
                let mut g = mu.lock().unwrap();
                while !*g { g = cv.wait(g).unwrap(); }
            }
            let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(CountSg { id: id.to_string(), h: self.h.clone(), info, drops: self.drops.clone() }))
        }
    }

    let tmp = TempTestDir::new("flash_concurrent_act");
    let audit = format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,4]}},"outputs":{{"y":[1,4]}}}}"#);
    std::fs::write(tmp.0.join("a.audit.json"), &audit).unwrap();
    std::fs::write(tmp.0.join("b.audit.json"), &audit).unwrap();

    let first_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let first_release = Arc::new((Mutex::new(false), Condvar::new()));
    let drops = Arc::new(AtomicUsize::new(0));
    let be = Arc::new(RaceBe {
        h: Arc::new(AccelBackendHealth::new()),
        calls: AtomicUsize::new(0),
        drops: drops.clone(),
        first_entered: first_entered.clone(),
        first_release: first_release.clone(),
        fail_second: std::sync::atomic::AtomicBool::new(true),
    });
    let flash = Arc::new(Flash::from_backend(be.clone(), &tmp.0, &["a", "b"], PerfHint::Burst, None, true, Some([0x22; 16]), None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true))));

    // 1. Failed partial activation drops partial subgraph outside lock and stays Parked.
    assert!(flash.activate_npu().is_err());
    assert_eq!(flash.residency(), ResidencyState::Parked);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    // 2. Concurrent activate_npu calls do not block each other; winner stays Active,
    //    duplicate build is discarded outside the lock.
    be.fail_second.store(false, Ordering::SeqCst);
    be.calls.store(0, Ordering::SeqCst);
    drops.store(0, Ordering::SeqCst);
    let f1 = flash.clone();
    let t1 = std::thread::spawn(move || f1.activate_npu());
    {
        let (mu, cv) = &*first_entered;
        let mut g = mu.lock().unwrap();
        while !*g { g = cv.wait(g).unwrap(); }
    }
    // Second caller must finish immediately without waiting on t1.
    flash.activate_npu().unwrap();
    assert_eq!(flash.residency(), ResidencyState::Active);
    {
        let (mu, cv) = &*first_release;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    t1.join().unwrap().unwrap();
    assert_eq!(flash.residency(), ResidencyState::Active);
    assert_eq!(drops.load(Ordering::SeqCst), 2, "duplicate activation's 2 subgraphs must be dropped");
}

#[test]
fn select_decoder_perf_hint_and_fallback_specs_contract() {
    assert_eq!(select_decoder_perf_hint_with_env(false, ThermalLevel::None, None, None), PerfHint::Balanced);
    assert_eq!(select_decoder_perf_hint_with_env(true, ThermalLevel::None, None, None), PerfHint::Balanced);
    assert_eq!(select_decoder_perf_hint_with_env(false, ThermalLevel::Light, None, None), PerfHint::Balanced);
    assert_eq!(select_decoder_perf_hint_with_env(true, ThermalLevel::Critical, None, None), PerfHint::Balanced);
    assert_eq!(select_decoder_perf_hint_with_env(false, ThermalLevel::None, Some("eco"), None), PerfHint::Eco);
    assert_eq!(select_decoder_perf_hint_with_env(true, ThermalLevel::Critical, Some("eco"), Some("burst")), PerfHint::Burst);
    assert_eq!(select_decoder_perf_hint_with_env(false, ThermalLevel::None, Some("sustained"), Some("bogus")), PerfHint::Sustained);

    // Verify Flash accepts real ace-v5 metrics-only dec_*.audit.json via fallback_specs
    // and rejects mismatched inputs/outputs if present.
    struct NoopSg { h: Arc<AccelBackendHealth>, info: voice_hal::plugin_abi::AccelInfo }
    impl CompiledSubgraph for NoopSg {
        fn subgraph_id(&self) -> &str { "dec_pre" }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            for o in outs { o.data.fill(0.0); }
            Ok(())
        }
    }
    struct NoopBe(Arc<AccelBackendHealth>);
    impl AccelBackend for NoopBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.0 }
        fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(NoopSg { h: self.0.clone(), info }))
        }
    }
    let meta_v5 = config::NpuDecoderMeta {
        schema_version: 1, sample_rate: 48_000, stft_scale: 4, freq_bins: 2048,
        pre: config::NpuDecoderPreMeta {
            subgraph: "dec_pre".into(), input: "latent".into(), output: "pre_out".into(),
            input_shape: [16, config::LATENT_DIM], output_shape: [2, 2, 16, 4],
            frames: 16, halo_frames: 2, stride_frames: 12,
        },
        front: config::NpuDecoderFrontMeta {
            subgraph: "dec_front".into(), input: "side_in".into(), output: "b4_out".into(),
            input_shape: [1, 2, 8, 4], output_shape: [1, 2, 32, 8],
            frames: 8, halo_frames: 1, stride_frames: 6,
        },
        tail: config::NpuDecoderTailMeta {
            subgraph: "dec_tail".into(), output: "spectrum".into(), output_shape: [1, 2, 16, 2048],
            stft_frames: 16, halo_stft: 2, stride_stft: 12, num_strips: 1, b4_freq_bins: 8,
            strips: vec![config::NpuDecoderStripMeta { input: "x_0".into(), b4_lo: 0, b4_hi: 8, out_lo: 0, out_hi: 2048 }],
            micro_kernel: None,
        },
    };
    assert!(npu_decoder_fallback_specs(&meta_v5).is_err(), "retired ace-v5 monolithic dec_tail must fail");
    let snake_raw = [0u8; 2 * 2 * 4 * 4];
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64 = String::new();
    for ch in snake_raw.chunks(3) {
        let (a, b, c) = (ch[0] as usize, *ch.get(1).unwrap_or(&0) as usize, *ch.get(2).unwrap_or(&0) as usize);
        b64.push(TBL[a >> 2] as char);
        b64.push(TBL[((a & 3) << 4) | (b >> 4)] as char);
        b64.push(if ch.len() > 1 { TBL[((b & 15) << 2) | (c >> 6)] as char } else { '=' });
        b64.push(if ch.len() > 2 { TBL[c & 63] as char } else { '=' });
    }
    let meta = config::NpuDecoderMeta {
        tail: config::NpuDecoderTailMeta {
            subgraph: "dec_tail_mid".into(), output: "spectrum".into(), output_shape: [1, 2, 16, 512],
            stft_frames: 16, halo_stft: 2, stride_stft: 12, num_strips: 4, b4_freq_bins: 8,
            strips: vec![
                config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 0, b4_hi: 2, out_lo: 0, out_hi: 512 },
                config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 2, b4_hi: 4, out_lo: 512, out_hi: 1024 },
                config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 4, b4_hi: 6, out_lo: 1024, out_hi: 1536 },
                config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 6, b4_hi: 8, out_lo: 1536, out_hi: 2048 },
            ],
            micro_kernel: Some(config::NpuDecoderMicroKernelMeta {
                lo_subgraph: "dec_tail_lo".into(),
                mid_subgraph: "dec_tail_mid".into(),
                hi_subgraph: "dec_tail_hi".into(),
                x_input: "x".into(),
                snake_table_shape: [2, 2, 4],
                snake_inputs: vec![config::NpuDecoderSnakeInputMeta { name: "a".into(), row: 0, offset: 0, len: 4 }],
                mid_snake_f32_le_b64: b64,
            }),
        },
        ..meta_v5
    };
    let fb: BTreeMap<String, FallbackSpec> = npu_decoder_fallback_specs(&meta)
        .unwrap()
        .into_iter()
        .map(|(k, v)| (k, FallbackSpec::Strict(v)))
        .collect();
    let tmp = TempTestDir::new("npu_audit_fb");
    // Metrics-only audit.json (exact ace-v5 format, no inputs/outputs/source_sha256).
    std::fs::write(tmp.0.join("dec_pre.audit.json"), r#"{"subgraph":"dec_pre","vtcm_mb":8,"opt_mode":"3"}"#).unwrap();
    let be = Arc::new(NoopBe(Arc::new(AccelBackendHealth::new())));
    let flash = Flash::from_backend_with_specs(be.clone(), &tmp.0, &["dec_pre"], PerfHint::Balanced, None, true, Some([0x11; 16]), None, Some(&fb)).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    flash.activate_npu().unwrap();
    let out = flash.run_multi("dec_pre", &[("latent", &vec![0.0; 16 * config::LATENT_DIM])], &CancelToken::new()).unwrap();
    assert_eq!(out.len(), 2 * 2 * 16 * 4);

    // Mismatched inputs in audit.json must fail closed.
    std::fs::write(tmp.0.join("dec_pre.audit.json"), r#"{"inputs":{"latent":[8,128]}}"#).unwrap();
    assert!(Flash::from_backend_with_specs(be, &tmp.0, &["dec_pre"], PerfHint::Balanced, None, true, Some([0x11; 16]), None, Some(&fb)).is_err());
}

#[test]
fn select_decoder_tail_perf_hint_and_micro_kernel_fallback_specs() {
    // Micro-kernel (ace-v6): Burst on Normal/Light (0/1), Balanced on Moderate+ (2..=4).
    assert_eq!(select_decoder_tail_perf_hint_with_env(true, 0, None, None), PerfHint::Burst);
    assert_eq!(select_decoder_tail_perf_hint_with_env(true, 1, None, None), PerfHint::Burst);
    assert_eq!(select_decoder_tail_perf_hint_with_env(true, 2, None, None), PerfHint::Balanced);
    assert_eq!(select_decoder_tail_perf_hint_with_env(true, 3, None, None), PerfHint::Balanced);
    assert_eq!(select_decoder_tail_perf_hint_with_env(true, 4, None, None), PerfHint::Balanced);
    assert_eq!(select_decoder_tail_perf_hint_with_env(true, 0, Some("eco"), None), PerfHint::Eco);
    assert_eq!(select_decoder_tail_perf_hint_with_env(true, 3, Some("eco"), Some("burst")), PerfHint::Burst);
    // Monolithic (ace-v5): delegates to select_decoder_perf_hint_with_env (Balanced).
    assert_eq!(select_decoder_tail_perf_hint_with_env(false, 0, None, None), PerfHint::Balanced);
    assert_eq!(select_decoder_tail_perf_hint_with_env(false, 1, None, None), PerfHint::Balanced);
    assert_eq!(select_decoder_tail_perf_hint_with_env(false, 3, None, None), PerfHint::Balanced);

    // Build a 4-strip micro-kernel metadata and verify 5 fallback specs + 12 [1,1,1,len] snake inputs.
    let snake_table = vec![0.25f32; 2 * 2 * 238];
    let mut raw = Vec::with_capacity(snake_table.len() * 4);
    for &v in &snake_table {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64 = String::new();
    for ch in raw.chunks(3) {
        let (a, b, c) = (ch[0] as usize, *ch.get(1).unwrap_or(&0) as usize, *ch.get(2).unwrap_or(&0) as usize);
        b64.push(TBL[a >> 2] as char);
        b64.push(TBL[((a & 3) << 4) | (b >> 4)] as char);
        b64.push(if ch.len() > 1 { TBL[((b & 15) << 2) | (c >> 6)] as char } else { '=' });
        b64.push(if ch.len() > 2 { TBL[c & 63] as char } else { '=' });
    }
    let meta = config::NpuDecoderMeta {
        schema_version: 1, sample_rate: 48_000, stft_scale: 4, freq_bins: 2048,
        pre: config::NpuDecoderPreMeta {
            subgraph: "dec_pre".into(), input: "latent".into(), output: "pre_out".into(),
            input_shape: [16, config::LATENT_DIM], output_shape: [2, 2, 16, 4],
            frames: 16, halo_frames: 2, stride_frames: 12,
        },
        front: config::NpuDecoderFrontMeta {
            subgraph: "dec_front".into(), input: "side_in".into(), output: "b4_out".into(),
            input_shape: [1, 2, 8, 4], output_shape: [1, 2, 32, 16],
            frames: 8, halo_frames: 1, stride_frames: 6,
        },
        tail: config::NpuDecoderTailMeta {
            subgraph: "dec_tail_mid".into(), output: "spectrum".into(), output_shape: [1, 2, 20, 512],
            stft_frames: 20, halo_stft: 2, stride_stft: 16, num_strips: 4, b4_freq_bins: 16,
            strips: vec![
                config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 0, b4_hi: 5, out_lo: 0, out_hi: 512 },
                config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 3, b4_hi: 9, out_lo: 512, out_hi: 1024 },
                config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 7, b4_hi: 13, out_lo: 1024, out_hi: 1536 },
                config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 11, b4_hi: 16, out_lo: 1536, out_hi: 2048 },
            ],
            micro_kernel: Some(config::NpuDecoderMicroKernelMeta {
                lo_subgraph: "dec_tail_lo".into(),
                mid_subgraph: "dec_tail_mid".into(),
                hi_subgraph: "dec_tail_hi".into(),
                x_input: "x".into(),
                snake_table_shape: [2, 2, 238],
                snake_inputs: vec![
                    config::NpuDecoderSnakeInputMeta { name: "a5_in".into(), row: 0, offset: 0, len: 14 },
                    config::NpuDecoderSnakeInputMeta { name: "b5_in".into(), row: 1, offset: 0, len: 14 },
                    config::NpuDecoderSnakeInputMeta { name: "a5_c1".into(), row: 0, offset: 14, len: 12 },
                    config::NpuDecoderSnakeInputMeta { name: "b5_c1".into(), row: 1, offset: 14, len: 12 },
                    config::NpuDecoderSnakeInputMeta { name: "a6_in".into(), row: 0, offset: 26, len: 38 },
                    config::NpuDecoderSnakeInputMeta { name: "b6_in".into(), row: 1, offset: 26, len: 38 },
                    config::NpuDecoderSnakeInputMeta { name: "a6_c1".into(), row: 0, offset: 64, len: 36 },
                    config::NpuDecoderSnakeInputMeta { name: "b6_c1".into(), row: 1, offset: 64, len: 36 },
                    config::NpuDecoderSnakeInputMeta { name: "a7_in".into(), row: 0, offset: 100, len: 70 },
                    config::NpuDecoderSnakeInputMeta { name: "b7_in".into(), row: 1, offset: 100, len: 70 },
                    config::NpuDecoderSnakeInputMeta { name: "a7_c1".into(), row: 0, offset: 170, len: 68 },
                    config::NpuDecoderSnakeInputMeta { name: "b7_c1".into(), row: 1, offset: 170, len: 68 },
                ],
                mid_snake_f32_le_b64: b64,
            }),
        },
    };
    meta.validate_structural().unwrap();
    let fb = npu_decoder_fallback_specs(&meta).unwrap();
    assert_eq!(fb.len(), 5);
    assert_eq!(fb["dec_tail_lo"].inputs["x"], vec![1, 2, 20, 5]);
    assert_eq!(fb["dec_tail_lo"].inputs.len(), 1);
    assert_eq!(fb["dec_tail_mid"].inputs["x"], vec![1, 2, 20, 6]);
    assert_eq!(fb["dec_tail_mid"].inputs.len(), 13);
    assert_eq!(fb["dec_tail_mid"].inputs["a5_in"], vec![1, 1, 1, 14]);
    assert_eq!(fb["dec_tail_mid"].inputs["b7_c1"], vec![1, 1, 1, 68]);
    assert_eq!(fb["dec_tail_hi"].inputs["x"], vec![1, 2, 20, 5]);
    assert_eq!(fb["dec_tail_hi"].inputs.len(), 1);
    assert_eq!(fb["dec_tail_mid"].outputs["spectrum"], vec![1, 2, 20, 512]);

    // Per-subgraph init_perf overrides for ace-v6 micro-kernel vs ace-v5 monolithic decoder.
    let base_cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: 64, frames: 256, prefill: 16, prompt_len: 16, lyrics_len: 16,
        dit_seq: 384, loop_depth: 1, dit_steps: 5, dit_cache: 4, tokens: 64,
        varlen: true, prompt_max: 16, lyrics_max: 16, text_budget: 126,
        flat_layout: true, model_fp: Some([0x42; 16]),
        dspark: None, short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: RenderProfiles::default(), solver_override: None,
    };
    assert!(bundle_init_perf_overrides_with_env(&base_cfg, None, None).is_empty());

    let mut v5_meta = meta.clone();
    v5_meta.tail.micro_kernel = None;
    let v5_cfg = AceConfig { npu_decoder: Some(v5_meta), ..base_cfg.clone() };
    assert!(bundle_init_perf_overrides_with_env(&v5_cfg, None, None).is_empty());

    let v6_cfg = AceConfig { npu_decoder: Some(meta.clone()), ..base_cfg };
    let default_ov = bundle_init_perf_overrides_with_env(&v6_cfg, None, None);
    assert_eq!(default_ov.len(), 3);
    assert_eq!(default_ov["dec_tail_lo"], PerfHint::Burst);
    assert_eq!(default_ov["dec_tail_mid"], PerfHint::Burst);
    assert_eq!(default_ov["dec_tail_hi"], PerfHint::Burst);

    let env_dec_ov = bundle_init_perf_overrides_with_env(&v6_cfg, Some("eco"), Some("balanced"));
    assert_eq!(env_dec_ov["dec_tail_lo"], PerfHint::Balanced);
    assert_eq!(env_dec_ov["dec_tail_mid"], PerfHint::Balanced);
    assert_eq!(env_dec_ov["dec_tail_hi"], PerfHint::Balanced);

    let env_global_ov = bundle_init_perf_overrides_with_env(&v6_cfg, Some("sustained"), None);
    assert_eq!(env_global_ov["dec_tail_lo"], PerfHint::Sustained);
    assert_eq!(env_global_ov["dec_tail_mid"], PerfHint::Sustained);
    assert_eq!(env_global_ov["dec_tail_hi"], PerfHint::Sustained);

    let env_bogus_dec_ov = bundle_init_perf_overrides_with_env(&v6_cfg, Some("eco"), Some("bogus"));
    assert_eq!(env_bogus_dec_ov["dec_tail_lo"], PerfHint::Eco);
    assert_eq!(env_bogus_dec_ov["dec_tail_mid"], PerfHint::Eco);
    assert_eq!(env_bogus_dec_ov["dec_tail_hi"], PerfHint::Eco);

    // Flash::activate_npu opens dec_pre/dec_front at Balanced and dec_tail_{lo,mid,hi} at Burst.
    struct OpenPerfSg { id: String, h: Arc<AccelBackendHealth>, info: voice_hal::plugin_abi::AccelInfo }
    impl CompiledSubgraph for OpenPerfSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            for o in outs { o.data.fill(0.0); }
            Ok(())
        }
    }
    struct OpenPerfBe { h: Arc<AccelBackendHealth>, opened: Arc<Mutex<BTreeMap<String, PerfHint>>> }
    impl AccelBackend for OpenPerfBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], perf: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.opened.lock().unwrap().insert(id.to_string(), perf);
            let info = voice_hal::plugin_abi::AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into(),
            };
            Ok(Arc::new(OpenPerfSg { id: id.to_string(), h: self.h.clone(), info }))
        }
    }

    let tmp = TempTestDir::new("dec_tail_init_perf");
    let dec_ids = ["dec_pre", "dec_front", "dec_tail_lo", "dec_tail_mid", "dec_tail_hi"];
    for id in dec_ids {
        std::fs::write(tmp.0.join(format!("{id}.audit.json")), format!(r#"{{"subgraph":"{id}","vtcm_mb":8}}"#)).unwrap();
    }
    let fb_strict: BTreeMap<String, FallbackSpec> = fb
        .into_iter()
        .map(|(k, v)| (k, FallbackSpec::Strict(v)))
        .collect();
    let opened = Arc::new(Mutex::new(BTreeMap::new()));
    let be = Arc::new(OpenPerfBe { h: Arc::new(AccelBackendHealth::new()), opened: opened.clone() });
    let flash = Flash::from_backend_with_specs(
        be, &tmp.0, &dec_ids, PerfHint::Balanced, None, true, Some([0x42; 16]), None, Some(&fb_strict),
    )
    .unwrap()
    .with_subgraph_init_perf(default_ov)
    .with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    flash.activate_npu().unwrap();

    let got = opened.lock().unwrap();
    assert_eq!(got.len(), 5);
    assert_eq!(got["dec_pre"], PerfHint::Balanced);
    assert_eq!(got["dec_front"], PerfHint::Balanced);
    assert_eq!(got["dec_tail_lo"], PerfHint::Burst);
    assert_eq!(got["dec_tail_mid"], PerfHint::Burst);
    assert_eq!(got["dec_tail_hi"], PerfHint::Burst);
}

#[test]
fn append_kv_pair_rows_batches_with_max_seq_len_16_vs_v5_step_1() {
    struct RecSg {
        h: Arc<AccelBackendHealth>,
        info: voice_hal::plugin_abi::AccelInfo,
        chunks: Arc<Mutex<Vec<(u32, u32)>>>,
    }
    impl CompiledSubgraph for RecSg {
        fn subgraph_id(&self) -> &str { "dspark_draft" }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, ins: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], p: &AccelRunParams) -> Result<(), String> {
            assert!(outs.is_empty());
            self.chunks.lock().unwrap().push((p.seq_pos & 0x00FF_FFFF, ins[0].dims[0]));
            Ok(())
        }
    }
    struct RecBe { h: Arc<AccelBackendHealth>, chunks: Arc<Mutex<Vec<(u32, u32)>>> }
    impl AccelBackend for RecBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(RecSg { h: self.h.clone(), info, chunks: self.chunks.clone() }))
        }
    }

    let tmp = TempTestDir::new("batch_append");
    let kp_dir = tmp.0.join("dspark_draft");
    std::fs::create_dir_all(&kp_dir).unwrap();
    std::fs::write(kp_dir.join("audit.json"), format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,4],"ctrl_in":[8,384],"k_in":[5,2,64,256],"v_in":[5,2,64,256]}},"outputs":{{"hidden_out":[8,4]}},"append_inputs":{{"taps_in":[1,8],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#
    )).unwrap();
    std::fs::write(kp_dir.join("dspark_draft.append.ctx.onnx"), b"a1").unwrap();
    let exp = ExpectedRecurrent { capacity: 64, hidden: 4, ctrl_w: 128, prefill: 1 };

    // ace-v5: only .append.ctx.onnx -> max_seq_len == 1.
    let chunks_v5 = Arc::new(Mutex::new(Vec::new()));
    let be_v5 = Arc::new(RecBe { h: Arc::new(AccelBackendHealth::new()), chunks: chunks_v5.clone() });
    let f_v5 = Flash::from_backend(be_v5, &tmp.0, &["dspark_draft"], PerfHint::Burst, Some(exp), false, None, None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    f_v5.activate_npu().unwrap();
    assert_eq!(f_v5.kv_pair_max_append_seq("dspark_draft").unwrap(), Some(1));
    f_v5.append_kv_pair_rows("dspark_draft", 0, 2, &[0.0; 5 * 8], 5, &CancelToken::new()).unwrap();
    assert_eq!(*chunks_v5.lock().unwrap(), vec![(2, 1), (3, 1), (4, 1), (5, 1), (6, 1)]);

    // ace-v6: .append + .append4 + .append16 -> max_seq_len == 16.
    std::fs::write(kp_dir.join("dspark_draft.append4.ctx.onnx"), b"a4").unwrap();
    std::fs::write(kp_dir.join("dspark_draft.append16.ctx.onnx"), b"a16").unwrap();
    let chunks_v6 = Arc::new(Mutex::new(Vec::new()));
    let be_v6 = Arc::new(RecBe { h: Arc::new(AccelBackendHealth::new()), chunks: chunks_v6.clone() });
    let f_v6 = Flash::from_backend(be_v6, &tmp.0, &["dspark_draft"], PerfHint::Burst, Some(exp), false, None, None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    f_v6.activate_npu().unwrap();
    assert_eq!(f_v6.kv_pair_max_append_seq("dspark_draft").unwrap(), Some(16));

    for (m, expected_chunks) in [
        (1usize, vec![(0, 1)]),
        (3, vec![(0, 3)]),
        (4, vec![(0, 4)]),
        (5, vec![(0, 5)]),
        (8, vec![(0, 8)]),
        (16, vec![(0, 16)]),
        (20, vec![(0, 16), (16, 4)]),
    ] {
        chunks_v6.lock().unwrap().clear();
        f_v6.append_kv_pair_rows("dspark_draft", 0, 0, &vec![0.0; m * 8], m, &CancelToken::new()).unwrap();
        assert_eq!(*chunks_v6.lock().unwrap(), expected_chunks, "m={m}");
    }
    assert!(f_v6.run_kv_pair_append("dspark_draft", &[0.0; 17 * 8], &[0.0; 17 * 256], 17, 0, 0, &CancelToken::new()).is_err());
    assert!(f_v6.append_kv_pair_rows("dspark_draft", 0, 50, &[0.0; 15 * 8], 15, &CancelToken::new()).is_err());
}

#[test]
fn head_raw_metadata_only_audit_fallback_and_fail_closed() {
    type IoLog = Arc<Mutex<Vec<(String, Vec<u32>, String, Vec<u32>)>>>;
    struct IoSpySg {
        h: Arc<AccelBackendHealth>,
        info: voice_hal::plugin_abi::AccelInfo,
        io_log: IoLog,
    }
    impl CompiledSubgraph for IoSpySg {
        fn subgraph_id(&self) -> &str { "head_raw" }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, ins: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            self.io_log.lock().unwrap().push((
                ins[0].name.to_string_lossy().into_owned(),
                ins[0].dims[..ins[0].rank as usize].to_vec(),
                outs[0].name.to_string_lossy().into_owned(),
                outs[0].dims[..outs[0].rank as usize].to_vec(),
            ));
            outs[0].data.fill(0.0);
            Ok(())
        }
    }
    struct IoSpyBe { h: Arc<AccelBackendHealth>, io_log: IoLog }
    impl AccelBackend for IoSpyBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = voice_hal::plugin_abi::AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into(),
            };
            Ok(Arc::new(IoSpySg { h: self.h.clone(), info, io_log: self.io_log.clone() }))
        }
    }

    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: 64, frames: 256, prefill: 16, prompt_len: 16, lyrics_len: 16,
        dit_seq: 384, loop_depth: 1, dit_steps: 6, dit_cache: 1, tokens: 64,
        varlen: true, prompt_max: 16, lyrics_max: 16, text_budget: 126,
        flat_layout: true, model_fp: Some([0x42; 16]),
        dspark: Some(config::DsparkMeta {
            block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: config::LM_WIDTH,
            append_seq: Some(1), append_seqs: Some(vec![1, 4, 16]), markov_asset: None,
        }),
        short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: RenderProfiles::default(), solver_override: None,
    };
    let fb = bundle_fallback_specs(&cfg).unwrap();
    assert!(matches!(fb.get("head_raw"), Some(FallbackSpec::MetadataOnly(_))));
    let io_log = Arc::new(Mutex::new(Vec::new()));
    let be = Arc::new(IoSpyBe { h: Arc::new(AccelBackendHealth::new()), io_log: io_log.clone() });
    let cancel = CancelToken::new();

    // 1. Metadata-only head_raw.audit.json + head_raw.v8.ctx.onnx supports n=1 and n=8 with "x" -> "y".
    let tmp_v6 = TempTestDir::new("head_raw_v6");
    let v6_audit = r#"{
        "subgraph": "head_raw",
        "target": "v79",
        "soc_model": 69,
        "vtcm_mb": 8,
        "quant": "w4a16",
        "opt_mode": "3",
        "fp16_precision": true,
        "ir_version": 10,
        "ep_context_nodes": 1,
        "shared_bin": "head_raw.v8.ctx_qnn.bin",
        "bin_bytes": 38490112,
        "compile_s": 6.33,
        "peak_rss_mib": 2259.5
    }"#;
    std::fs::write(tmp_v6.0.join("head_raw.audit.json"), v6_audit).unwrap();
    std::fs::write(tmp_v6.0.join("head_raw.v8.ctx.onnx"), b"stub").unwrap();
    let f_v6 = Flash::from_backend_with_specs(
        be.clone(), &tmp_v6.0, &["head_raw"], PerfHint::Burst, None, true, Some([0x42; 16]), None, Some(&fb),
    ).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    f_v6.activate_npu().unwrap();
    assert!(f_v6.supports_input_len("head_raw", config::LM_WIDTH));
    assert!(f_v6.supports_input_len("head_raw", 8 * config::LM_WIDTH));
    let out1 = f_v6.run("head_raw", &vec![0.0; config::LM_WIDTH], &cancel).unwrap();
    let out8 = f_v6.run("head_raw", &vec![0.0; 8 * config::LM_WIDTH], &cancel).unwrap();
    assert_eq!(out1.len(), config::LM_VOCAB);
    assert_eq!(out8.len(), 8 * config::LM_VOCAB);
    assert_eq!(
        *io_log.lock().unwrap(),
        vec![
            ("x".into(), vec![1, config::LM_WIDTH as u32], "y".into(), vec![1, config::LM_VOCAB as u32]),
            ("x".into(), vec![8, config::LM_WIDTH as u32], "y".into(), vec![8, config::LM_VOCAB as u32]),
        ]
    );

    // 2. Metadata-only head_raw.audit.json WITHOUT head_raw.v8.ctx.onnx must NOT advertise 8 * LM_WIDTH.
    let tmp_n1 = TempTestDir::new("head_raw_v6_n1");
    std::fs::write(tmp_n1.0.join("head_raw.audit.json"), v6_audit).unwrap();
    let f_n1 = Flash::from_backend_with_specs(
        be.clone(), &tmp_n1.0, &["head_raw"], PerfHint::Burst, None, true, Some([0x42; 16]), None, Some(&fb),
    ).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    f_n1.activate_npu().unwrap();
    assert!(f_n1.supports_input_len("head_raw", config::LM_WIDTH));
    assert!(!f_n1.supports_input_len("head_raw", 8 * config::LM_WIDTH));
    assert!(f_n1.run("head_raw", &vec![0.0; 8 * config::LM_WIDTH], &cancel).is_err());

    // 3. Full ace-v5 head_raw.audit.json with qout_4_dq_4 preserves its exact output tensor names.
    io_log.lock().unwrap().clear();
    let tmp_v5 = TempTestDir::new("head_raw_v5");
    let v5_audit = format!(
        r#"{{"target":"v79","source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,2048]}},"outputs":{{"qout_4_dq_4":[1,32768]}},"v8_inputs":{{"x":[8,2048]}},"v8_outputs":{{"qout_4_dq_4":[8,32768]}}}}"#
    );
    std::fs::write(tmp_v5.0.join("head_raw.audit.json"), &v5_audit).unwrap();
    std::fs::write(tmp_v5.0.join("head_raw.v8.ctx.onnx"), b"stub").unwrap();
    let f_v5 = Flash::from_backend_with_specs(
        be.clone(), &tmp_v5.0, &["head_raw"], PerfHint::Burst, None, true, Some([0x42; 16]), None, Some(&fb),
    ).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    f_v5.activate_npu().unwrap();
    assert_eq!(f_v5.run("head_raw", &vec![0.0; config::LM_WIDTH], &cancel).unwrap().len(), config::LM_VOCAB);
    assert_eq!(f_v5.run("head_raw", &vec![0.0; 8 * config::LM_WIDTH], &cancel).unwrap().len(), 8 * config::LM_VOCAB);
    assert_eq!(
        *io_log.lock().unwrap(),
        vec![
            ("x".into(), vec![1, 2048], "qout_4_dq_4".into(), vec![1, 32768]),
            ("x".into(), vec![8, 2048], "qout_4_dq_4".into(), vec![8, 32768]),
        ]
    );

    // 4. Optional valid source_sha256 string is preserved on metadata-only audits; non-flat with model_fp succeeds.
    let tmp_nonflat = TempTestDir::new("head_raw_nonflat");
    let nf_dir = tmp_nonflat.0.join("head_raw");
    std::fs::create_dir_all(&nf_dir).unwrap();
    let sha_audit = format!(r#"{{"subgraph":"head_raw","source_sha256":"{ZERO_SHA}","quant":"w4a16"}}"#);
    std::fs::write(nf_dir.join("audit.json"), &sha_audit).unwrap();
    let f_nf = Flash::from_backend_with_specs(
        be.clone(), &tmp_nonflat.0, &["head_raw"], PerfHint::Burst, None, false, Some([0x42; 16]), None, Some(&fb),
    ).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    assert_eq!(f_nf.catalog["head_raw"].source_sha256, ZERO_SHA);

    // 5. Fail-closed negative cases: partial I/O, wrong/non-string subgraph, non-object JSON, non-string sha, unbound non-flat.
    let tmp_bad = TempTestDir::new("head_raw_bad");
    for bad in [
        r#"{"subgraph":"head_raw","inputs":{"x":[1,2048]}}"#,
        r#"{"subgraph":"head_raw","v8_inputs":{"x":[8,2048]}}"#,
        r#"{"subgraph":"head_raw","inputs":null}"#,
        r#"{"subgraph":"music0","quant":"w4a16"}"#,
        r#"{"subgraph":123,"quant":"w4a16"}"#,
        r#"{"subgraph":"head_raw","source_sha256":123}"#,
        r#"[]"#,
        r#""head_raw""#,
        r#"42"#,
    ] {
        std::fs::write(tmp_bad.0.join("head_raw.audit.json"), bad).unwrap();
        let res = Flash::from_backend_with_specs(
            be.clone(), &tmp_bad.0, &["head_raw"], PerfHint::Burst, None, true, Some([0x42; 16]), None, Some(&fb),
        );
        assert!(matches!(res, Err(TtsError::InvalidModel(_))), "expected InvalidModel for {bad}");
    }

    // Unbound non-flat metadata-only audit must fail closed even with a valid source_sha256 string.
    let res_unbound = Flash::from_backend_with_specs(
        be, &tmp_nonflat.0, &["head_raw"], PerfHint::Burst, None, false, None, None, Some(&fb),
    );
    assert!(matches!(res_unbound, Err(TtsError::InvalidModel(_))));
}

#[test]
fn check_bundle_manifest_requirements_enforces_fp16_vtcm_and_invalid() {
    let npu_for_soc = |model: &str, soc_id: Option<&str>| {
        let sigs = voice_hal::soc_registry::SocSignals { soc_manufacturer: Some("Qualcomm"), soc_model: Some(model), soc_id, ..Default::default() };
        let voice_hal::soc_registry::SocIdentityResolution::Matched(e) = voice_hal::soc_registry::resolve_soc_identity(&sigs) else { panic!("no match for {model}"); };
        voice_hal::NpuCapability {
            vendor: voice_hal::NpuVendor::QualcommHexagon { arch: e.hexagon_arch },
            fast_rpc_accessible: true,
            auth_policy: voice_hal::AccelAuthPolicy::Authoritative { soc_id: e.id, backend_id: e.backend, target_tag: e.target_tag, hexagon_arch: e.hexagon_arch, native_w4a16: true, native_fp16: e.native_fp16, physical_vtcm_mb: e.physical_vtcm_mb },
        }
    };
    let tmp = TempTestDir::new("ace_caps");
    let (sm7675, sm8550) = (npu_for_soc("SM7675", Some("632")), npu_for_soc("SM8550", Some("519")));
    let (sm8950, sm8975) = (npu_for_soc("SM8950", Some("735")), npu_for_soc("SM8975", Some("707")));
    assert!(check_bundle_manifest_requirements(&tmp.0, &sm7675).is_ok());

    let m = tmp.0.join("accel_bundle_manifest.json");
    std::fs::write(&m, r#"{"schema_version":1,"backend_id":"qnn","target_tag":"qnn:v73","subgraphs":{"music0":{}}}"#).unwrap();
    assert!(check_bundle_manifest_requirements(&tmp.0, &sm7675).is_err());
    assert!(check_bundle_manifest_requirements(&tmp.0, &sm8550).is_ok());
    std::fs::write(&m, r#"{"schema_version":1,"backend_id":"qnn","target_tag":"qnn:v85","requires":{"fp16":true,"min_vtcm_mb":12},"subgraphs":{"music0":{}}}"#).unwrap();
    assert!(check_bundle_manifest_requirements(&tmp.0, &sm8950).is_err());
    assert!(check_bundle_manifest_requirements(&tmp.0, &sm8975).is_ok());
    std::fs::write(&m, r#"{"broken":true}"#).unwrap();
    assert!(check_bundle_manifest_requirements(&tmp.0, &sm8550).is_err());

    // Flash::activate_npu enforces capability checks on both root and nested subgraph dirs.
    struct NoOpenBackend(Arc<AccelBackendHealth>, std::sync::atomic::AtomicBool);
    impl AccelBackend for NoOpenBackend {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v73").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.0 }
        fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.1.store(true, Ordering::SeqCst);
            Err(invalid("must not open"))
        }
    }
    let sg_dir = tmp.0.join("music0");
    std::fs::create_dir_all(&sg_dir).unwrap();
    let _ = std::fs::remove_file(&m);
    std::fs::write(sg_dir.join("audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,4]}},"outputs":{{"y":[1,4]}}}}"#)).unwrap();
    std::fs::write(sg_dir.join("accel_bundle_manifest.json"), r#"{"schema_version":1,"backend_id":"qnn","target_tag":"qnn:v85","requires":{"fp16":true,"min_vtcm_mb":12},"subgraphs":{"music0":{}}}"#).unwrap();
    let be = Arc::new(NoOpenBackend(Arc::new(AccelBackendHealth::new()), std::sync::atomic::AtomicBool::new(false)));
    let nested_flash = Flash::from_backend(be.clone(), &tmp.0, &["music0"], PerfHint::Balanced, None, false, None, None).unwrap().with_npu(Some(sm8950));
    assert!(nested_flash.activate_npu().is_err());
    assert!(!be.1.load(Ordering::SeqCst));
}

#[test]
fn coreml_activate_npu_derives_siblings_declaratively_without_filename_sniffing() {
    use voice_hal::plugin_abi::AccelInfo;
    struct CoreMlMockSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo }
    impl CompiledSubgraph for CoreMlMockSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "coreml-mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], _: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> { Ok(()) }
    }
    struct CoreMlMockBe(Arc<AccelBackendHealth>);
    impl AccelBackend for CoreMlMockBe {
        fn backend_id(&self) -> &str { "coreml" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("coreml:ane").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.0 }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "coreml".into(), target_tag: "coreml:ane".into(), backend_name: "coreml-mock".into(),
            };
            Ok(Arc::new(CoreMlMockSg { id: id.to_string(), health: self.0.clone(), info }))
        }
    }

    let tmp = TempTestDir::new("coreml_decl_siblings");
    let (cap, h, cw, dcw, gr, tr) = (
        640usize,
        crate::config::LM_WIDTH,
        crate::config::ctrl_width(640, 16).unwrap(),
        crate::config::dspark_ctrl_width(640, 8).unwrap(),
        crate::dspark::DSPARK_GDN_ROWS_PER_SHARD,
        crate::dspark::DSPARK_TRACE_ROWS_PER_SHARD,
    );
    let taps_dim = crate::dspark_flash::DSPARK_TAP_TOTAL_DIM;

    // Deliberately create ZERO .mlmodelc / .ctx.onnx files on disk to prove metadata-only resolution.
    std::fs::write(
        tmp.0.join("music0.audit.json"),
        format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{h}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{h}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256]}},"pf_inputs":{{"hidden_in":[16,{h}],"ctrl_in":[16,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"pf_outputs":{{"hidden_out":[16,{h}],"gdn_out":[{gr},128],"k_new":[2,16,256],"v_new":[2,16,256]}},"v8_inputs":{{"hidden_in":[8,{h}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{h}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256],"tap_out":[8,{h}],"gdn_trace":[{tr},128]}}}}"#
        ),
    )
    .unwrap();
    std::fs::write(
        tmp.0.join("dspark_draft.audit.json"),
        format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{h}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{h}]}},"append_inputs":{{"taps_in":[1,{taps_dim}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}},"append_seqs":[1,4,16]}}"#
        ),
    )
    .unwrap();
    let be: Arc<dyn AccelBackend> = Arc::new(CoreMlMockBe(Arc::new(AccelBackendHealth::new())));
    let exp = ExpectedRecurrent { capacity: cap, hidden: h, ctrl_w: cw, prefill: 16 };
    let flash = Flash::from_backend(
        be.clone(), &tmp.0, &["music0", "dspark_draft"], PerfHint::Balanced, Some(exp), true, Some([0x11; 16]), None,
    )
    .unwrap()
    .with_npu(Some(voice_hal::NpuCapability::apple_ane()));
    flash.activate_npu().unwrap();
    assert_eq!(flash.effective_prefill_chunk("music0").unwrap(), 16);
    assert_eq!(flash.recurrent_verify_info("music0").unwrap().map(|v| v.verify_n), Some(8));
    assert_eq!(flash.kv_pair_max_append_seq("dspark_draft").unwrap(), Some(16));

    // Explicit max_append_seq=4 works and max_append_seq=0 fails closed.
    std::fs::write(
        tmp.0.join("dspark_draft.audit.json"),
        format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{h}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{h}]}},"append_inputs":{{"taps_in":[1,{taps_dim}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}},"max_append_seq":4}}"#
        ),
    )
    .unwrap();
    let f4 = Flash::from_backend(be.clone(), &tmp.0, &["dspark_draft"], PerfHint::Balanced, Some(exp), true, Some([0x11; 16]), None)
        .unwrap()
        .with_npu(Some(voice_hal::NpuCapability::apple_ane()));
    f4.activate_npu().unwrap();
    assert_eq!(f4.kv_pair_max_append_seq("dspark_draft").unwrap(), Some(4));

    // Default (no append_seqs / max_append_seq) falls back conservatively to 1.
    std::fs::write(
        tmp.0.join("dspark_draft.audit.json"),
        format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{h}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{h}]}},"append_inputs":{{"taps_in":[1,{taps_dim}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#
        ),
    )
    .unwrap();
    let f1 = Flash::from_backend(be.clone(), &tmp.0, &["dspark_draft"], PerfHint::Balanced, Some(exp), true, Some([0x11; 16]), None)
        .unwrap()
        .with_npu(Some(voice_hal::NpuCapability::apple_ane()));
    f1.activate_npu().unwrap();
    assert_eq!(f1.kv_pair_max_append_seq("dspark_draft").unwrap(), Some(1));

    // Invalid max_append_seq=0 fails closed.
    std::fs::write(
        tmp.0.join("dspark_draft.audit.json"),
        format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{h}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{h}]}},"append_inputs":{{"taps_in":[1,{taps_dim}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}},"max_append_seq":0}}"#
        ),
    )
    .unwrap();
    let f0 = Flash::from_backend(be.clone(), &tmp.0, &["dspark_draft"], PerfHint::Balanced, Some(exp), true, Some([0x11; 16]), None)
        .unwrap()
        .with_npu(Some(voice_hal::NpuCapability::apple_ane()));
    assert!(f0.activate_npu().is_err());

    // Conflicting v8 + append declarations, orphan append_seqs, and mismatched max_append_seq fail closed.
    for bad_audit in [
        format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{h}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{h}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256]}},"v8_inputs":{{"hidden_in":[8,{h}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{h}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256]}},"append_inputs":{{"taps_in":[1,{taps_dim}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#
        ),
        format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{h}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{h}]}},"append_seqs":[1,4,16]}}"#
        ),
        format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{h}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{h}]}},"append_inputs":{{"taps_in":[1,{taps_dim}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}},"append_seqs":[1,4,16],"max_append_seq":4}}"#
        ),
    ] {
        std::fs::write(tmp.0.join("dspark_draft.audit.json"), bad_audit).unwrap();
        let fb = Flash::from_backend(be.clone(), &tmp.0, &["dspark_draft"], PerfHint::Balanced, Some(exp), true, Some([0x11; 16]), None)
            .unwrap()
            .with_npu(Some(voice_hal::NpuCapability::apple_ane()));
        assert!(fb.activate_npu().is_err());
    }

    // Non-QNN backend ("litert") uses declarative metadata + HAL policy without sniffing `.ctx.onnx`.
    struct GenericMockBe(Arc<AccelBackendHealth>);
    impl AccelBackend for GenericMockBe {
        fn backend_id(&self) -> &str { "litert" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("litert:npu").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.0 }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "litert".into(), target_tag: "litert:npu".into(), backend_name: "litert-mock".into(),
            };
            Ok(Arc::new(CoreMlMockSg { id: id.to_string(), health: self.0.clone(), info }))
        }
    }
    std::fs::write(
        tmp.0.join("music0.audit.json"),
        format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,4]}},"outputs":{{"y":[1,4]}}}}"#),
    )
    .unwrap();
    let generic_flash = Flash::from_backend(
        Arc::new(GenericMockBe(Arc::new(AccelBackendHealth::new()))),
        &tmp.0, &["music0"], PerfHint::Balanced, None, true, Some([0x11; 16]), None,
    )
    .unwrap()
    .with_npu(Some(voice_hal::NpuCapability::allow_self_probe("other")));
    assert!(generic_flash.activate_npu().is_ok());

    // HAL policy check rejects Denied and Qualcomm Authoritative for non-QNN backend BEFORE calling open_subgraph.
    struct CountingCoreMlBe {
        health: Arc<AccelBackendHealth>,
        tag: &'static str,
        opens: std::sync::atomic::AtomicUsize,
    }
    impl AccelBackend for CountingCoreMlBe {
        fn backend_id(&self) -> &str { "coreml" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag(self.tag).unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.opens.fetch_add(1, Ordering::SeqCst);
            let info = AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "coreml".into(), target_tag: self.tag.into(), backend_name: "coreml-mock".into(),
            };
            Ok(Arc::new(CoreMlMockSg { id: id.to_string(), health: self.health.clone(), info }))
        }
    }
    for (tag, npu_cap) in [
        ("coreml:ane", voice_hal::NpuCapability::denied("apple_simulator_no_ane")),
        ("coreml:ane", voice_hal::NpuCapability::qualcomm(79, true)),
    ] {
        let be_c = Arc::new(CountingCoreMlBe {
            health: Arc::new(AccelBackendHealth::new()),
            tag,
            opens: std::sync::atomic::AtomicUsize::new(0),
        });
        let f_bad = Flash::from_backend(
            be_c.clone(), &tmp.0, &["music0"], PerfHint::Balanced, None, true, Some([0x11; 16]), None,
        )
        .unwrap()
        .with_npu(Some(npu_cap));
        assert!(f_bad.activate_npu().is_err(), "expected err for tag={tag} npu={npu_cap:?}");
        assert_eq!(be_c.opens.load(Ordering::SeqCst), 0, "must not open any subgraph on denied policy");
    }

    // Positive: AllowSelfProbe { vendor: "apple" } + coreml:ane activates cleanly.
    let be_ok = Arc::new(CountingCoreMlBe {
        health: Arc::new(AccelBackendHealth::new()),
        tag: "coreml:ane",
        opens: std::sync::atomic::AtomicUsize::new(0),
    });
    let f_ok = Flash::from_backend(
        be_ok.clone(), &tmp.0, &["music0"], PerfHint::Balanced, None, true, Some([0x11; 16]), None,
    )
    .unwrap()
    .with_npu(Some(voice_hal::NpuCapability::allow_self_probe("apple")));
    f_ok.activate_npu().expect("apple self-probe candidate should activate coreml:ane");
    assert_eq!(be_ok.opens.load(Ordering::SeqCst), 1);
}

#[test]
fn qnn_activate_npu_denies_before_probe_and_open_without_bypass() {
    struct CountingQnnBe {
        health: Arc<AccelBackendHealth>,
        probes: std::sync::atomic::AtomicUsize,
        opens: std::sync::atomic::AtomicUsize,
    }
    impl AccelBackend for CountingQnnBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, _: &str, _: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            self.probes.fetch_add(1, Ordering::SeqCst);
            None
        }
        fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.opens.fetch_add(1, Ordering::SeqCst);
            Err(invalid("must not open"))
        }
    }

    let tmp = TempTestDir::new("qnn_auth_before_probe");
    std::fs::write(
        tmp.0.join("music0.audit.json"),
        format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,4]}},"outputs":{{"y":[1,4]}}}}"#),
    )
    .unwrap();

    // Explicit Denied policy blocks QNN before probe_subgraph_variants and open_subgraph.
    let be_denied = Arc::new(CountingQnnBe {
        health: Arc::new(AccelBackendHealth::new()),
        probes: std::sync::atomic::AtomicUsize::new(0),
        opens: std::sync::atomic::AtomicUsize::new(0),
    });
    let f_denied = Flash::from_backend(
        be_denied.clone(), &tmp.0, &["music0"], PerfHint::Balanced, None, true, Some([0x11; 16]), None,
    )
    .unwrap()
    .with_npu(Some(voice_hal::NpuCapability::denied("unclassified_soc")));
    assert!(f_denied.activate_npu().is_err());
    assert_eq!(be_denied.probes.load(Ordering::SeqCst), 0);
    assert_eq!(be_denied.opens.load(Ordering::SeqCst), 0);

    // Unset self.npu (None) must NOT bypass HAL auth for QNN when host DeviceProfile denies QNN.
    let host_npu = voice_hal::DeviceProfile::probe().npu;
    if host_npu.auth_policy.authorize_backend("qnn", host_npu.fast_rpc_accessible, Some("qnn:v79")).is_err() {
        let be_none = Arc::new(CountingQnnBe {
            health: Arc::new(AccelBackendHealth::new()),
            probes: std::sync::atomic::AtomicUsize::new(0),
            opens: std::sync::atomic::AtomicUsize::new(0),
        });
        let f_none = Flash::from_backend(
            be_none.clone(), &tmp.0, &["music0"], PerfHint::Balanced, None, true, Some([0x11; 16]), None,
        )
        .unwrap();
        assert!(f_none.activate_npu().is_err());
        assert_eq!(be_none.probes.load(Ordering::SeqCst), 0);
        assert_eq!(be_none.opens.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn recurrent_align_attn_validates_decode_prefill_verify_and_backward_compat() {
    type OutShapeLog = Arc<Mutex<Vec<(String, Vec<u32>)>>>;
    struct AlignSpySg { h: Arc<AccelBackendHealth>, info: voice_hal::plugin_abi::AccelInfo, last_out: OutShapeLog }
    impl CompiledSubgraph for AlignSpySg {
        fn subgraph_id(&self) -> &str { "music4" }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            *self.last_out.lock().unwrap() = outs.iter().map(|o| (o.name.to_string_lossy().into(), o.dims[..o.rank as usize].to_vec())).collect();
            for o in outs { o.data.fill(0.5); }
            Ok(())
        }
    }
    struct AlignSpyBe { h: Arc<AccelBackendHealth>, last_out: OutShapeLog }
    impl AccelBackend for AlignSpyBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, _: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = voice_hal::plugin_abi::AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(AlignSpySg { h: self.h.clone(), info, last_out: self.last_out.clone() }))
        }
    }

    let tmp = TempTestDir::new("align_attn");
    let rec_dir = tmp.0.join("music4");
    std::fs::create_dir_all(&rec_dir).unwrap();
    std::fs::write(rec_dir.join("music4.pf16.ctx.onnx"), b"stub").unwrap();
    std::fs::write(rec_dir.join("music4.v8.ctx.onnx"), b"stub").unwrap();
    let exp = ExpectedRecurrent { capacity: 32, hidden: 4, ctrl_w: 128, prefill: 16 };
    let last_out = Arc::new(Mutex::new(Vec::new()));
    let mk = || Arc::new(AlignSpyBe { h: Arc::new(AccelBackendHealth::new()), last_out: last_out.clone() });

    let mk_audit = |base_a: &str, pf_a: &str, v8_a: &str| format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,4],"ctrl_in":[1,128],"gdn_in":[2,4],"k_in":[2,32,4],"v_in":[2,32,4]}},"outputs":{{"hidden_out":[1,4],"gdn_out":[2,4],"k_new":[2,1,4],"v_new":[2,1,4]{base_a}}},"pf_inputs":{{"hidden_in":[16,4],"ctrl_in":[16,128],"gdn_in":[2,4],"k_in":[2,32,4],"v_in":[2,32,4]}},"pf_outputs":{{"hidden_out":[16,4],"gdn_out":[2,4],"k_new":[2,16,4],"v_new":[2,16,4]{pf_a}}},"v8_inputs":{{"hidden_in":[8,4],"ctrl_in":[8,128],"gdn_in":[2,4],"k_in":[2,32,4],"v_in":[2,32,4]}},"v8_outputs":{{"hidden_out":[8,4],"gdn_out":[2,4],"k_new":[2,8,4],"v_new":[2,8,4]{v8_a}}}}}"#
    );

    // 1. Consistent align_attn across decode (n=1), prefill (n=16), and verify (n=8).
    std::fs::write(rec_dir.join("audit.json"), mk_audit(r#","align_attn":[1,12]"#, r#","align_attn":[16,12]"#, r#","align_attn":[8,12]"#)).unwrap();
    let flash = Flash::from_backend(mk(), &tmp.0, &["music4"], PerfHint::Burst, Some(exp), false, None, None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    flash.activate_npu().unwrap();
    assert_eq!(flash.recurrent_align_attn_cap("music4").unwrap(), Some(12));
    for n in [1usize, 16, 8] {
        let (mut ho, mut al) = (vec![0.0; n * 4], vec![0.0; n * 12]);
        flash.run_recurrent_slot_ext("music4", &vec![0.0; n * 4], &vec![0.0; n * 128], n, 0, 0, &mut ho, RecurrentExtArgs { align_attn_out: Some(&mut al), ..RecurrentExtArgs::default() }, &CancelToken::new()).unwrap();
        assert_eq!(*last_out.lock().unwrap(), vec![("hidden_out".into(), vec![n as u32, 4]), ("align_attn".into(), vec![n as u32, 12])]);
        assert!(al.iter().all(|&v| v == 0.5));
    }
    // Wrong buffer len rejected.
    let mut bad_al = vec![0.0; 11];
    assert!(flash.run_recurrent_slot_ext("music4", &[0.0; 4], &[0.0; 128], 1, 0, 0, &mut [0.0; 4], RecurrentExtArgs { align_attn_out: Some(&mut bad_al), ..RecurrentExtArgs::default() }, &CancelToken::new()).is_err());

    // 2. Sibling mismatches and out-of-range caps rejected.
    for (ba, pa, va) in [
        (r#","align_attn":[1,12]"#, r#","align_attn":[16,10]"#, r#","align_attn":[8,12]"#),
        (r#","align_attn":[1,12]"#, "", r#","align_attn":[8,12]"#),
        (r#","align_attn":[1,12]"#, r#","align_attn":[16,12]"#, ""),
        ("", r#","align_attn":[16,12]"#, ""),
        ("", "", r#","align_attn":[8,12]"#),
        (r#","align_attn":[1,33]"#, r#","align_attn":[16,33]"#, r#","align_attn":[8,33]"#),
    ] {
        std::fs::write(rec_dir.join("audit.json"), mk_audit(ba, pa, va)).unwrap();
        let f_bad = Flash::from_backend(mk(), &tmp.0, &["music4"], PerfHint::Burst, Some(exp), false, None, None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
        assert!(f_bad.activate_npu().is_err(), "expected mismatch reject for ({ba}, {pa}, {va})");
    }

    // 3. Backward compatibility: absent align_attn parses as None and rejects callers asking for it.
    std::fs::write(rec_dir.join("audit.json"), mk_audit("", "", "")).unwrap();
    let f_none = Flash::from_backend(mk(), &tmp.0, &["music4"], PerfHint::Burst, Some(exp), false, None, None).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    f_none.activate_npu().unwrap();
    assert_eq!(f_none.recurrent_align_attn_cap("music4").unwrap(), None);
    let mut al = vec![0.0; 12];
    assert!(f_none.run_recurrent_slot_ext("music4", &[0.0; 4], &[0.0; 128], 1, 0, 0, &mut [0.0; 4], RecurrentExtArgs { align_attn_out: Some(&mut al), ..RecurrentExtArgs::default() }, &CancelToken::new()).is_err());
}
