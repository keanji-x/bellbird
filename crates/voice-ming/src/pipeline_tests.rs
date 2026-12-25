use super::*;
use voice_runtime::package::QttsVoiceMeta;

fn voice(id: &str, name: &str) -> QttsVoiceMeta {
    QttsVoiceMeta {
        voice_id: id.into(),
        display_name: name.into(),
        language_tag: "zh".into(),
        preview_text: "预览".into(),
    }
}

#[test]
fn ming_pipeline_implements_diagnostics_trait() {
    fn assert_diag<T: VoicePipeline + PipelineDiagnostics>(
        _: fn(&T) -> Option<&dyn PipelineDiagnostics>,
    ) {
    }
    assert_diag::<MingPipeline>(<MingPipeline as VoicePipeline>::diagnostics);
}

#[test]
fn htp_active_requires_active_residency_and_healthy_backend() {
    assert!(is_htp_active_for_state(ResidencyState::Active, true));
    assert!(!is_htp_active_for_state(ResidencyState::Active, false));
    assert!(!is_htp_active_for_state(ResidencyState::Parked, true));
    assert!(!is_htp_active_for_state(ResidencyState::Parked, false));
}

#[test]
fn public_self_check_request_uses_fixed_phrase_and_first_voice() {
    let voices = vec![voice("lingxiaorou", "灵小柔"), voice("lingkai", "灵楷")];
    let req = build_public_self_check_request(&voices).expect("valid first voice");
    assert_eq!(req.text, voice_models::PUBLIC_SELF_CHECK_TEXT);
    assert_eq!(req.voice_id, "lingxiaorou");
    assert!((req.speech_rate - 1.0).abs() < f32::EPSILON);
}

#[test]
fn public_self_check_request_rejects_empty_or_nameless_voices() {
    assert!(matches!(
        build_public_self_check_request(&[]),
        Err(TtsError::InvalidModel(_))
    ));
    assert!(matches!(
        build_public_self_check_request(&[voice("", "空")]),
        Err(TtsError::InvalidModel(_))
    ));
}

#[test]
fn decode_perf_hint_selects_eco_for_default_modes() {
    assert_eq!(decode_perf_hint(PerfHint::Balanced), PerfHint::Eco);
    assert_eq!(decode_perf_hint(PerfHint::Sustained), PerfHint::Eco);
    assert_eq!(decode_perf_hint(PerfHint::Eco), PerfHint::Eco);
    assert_eq!(decode_perf_hint(PerfHint::Burst), PerfHint::Burst);
}

struct MockBackend {
    health: Arc<AccelBackendHealth>,
    opened: Mutex<Vec<(String, PerfHint)>>,
}

struct DummySubgraph {
    id: String,
    health: Arc<AccelBackendHealth>,
}

impl CompiledSubgraph for DummySubgraph {
    fn subgraph_id(&self) -> &str {
        &self.id
    }
    fn backend_name(&self) -> &str {
        "mock"
    }
    fn info(&self) -> &voice_hal::plugin_abi::AccelInfo {
        unreachable!()
    }
    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }
    fn run_raw(
        &self,
        _inputs: &[TensorIn],
        _outputs: &mut [TensorOut],
        _params: &AccelRunParams,
    ) -> Result<(), String> {
        Ok(())
    }
}

impl AccelBackend for MockBackend {
    fn backend_id(&self) -> &str {
        "qnn"
    }
    fn target(&self) -> AccelTarget {
        AccelTarget::from_tag("qnn:v79").unwrap()
    }
    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }
    fn open_subgraph(
        &self,
        subgraph_id: &str,
        _graph_dir: &Path,
        _model_fp: [u8; 16],
        initial_perf_hint: PerfHint,
    ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
        self.opened
            .lock()
            .unwrap()
            .push((subgraph_id.to_string(), initial_perf_hint));
        Ok(Arc::new(DummySubgraph {
            id: subgraph_id.to_string(),
            health: self.health.clone(),
        }))
    }
}

#[test]
fn canonical_20_graph_open_rejects_partial_manifests_and_tracks_scratch_bytes() {
    let base = std::env::temp_dir().join(format!("ming-open-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let write_manifest = |names: &[String]| {
        let obj = serde_json::json!({ "subgraphs": names });
        std::fs::write(base.join("accel_bundle_manifest.json"), obj.to_string()).unwrap();
    };

    let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
    full.extend((0..6).map(|i| format!("ming.wave{i}")));
    full.extend((0..6).map(|i| format!("ming.prefill{i}")));
    full.extend((0..6).map(|i| format!("ming.dec{i}")));
    assert_eq!(full.len(), 20);

    let backend = MockBackend {
        health: Arc::new(AccelBackendHealth::new()),
        opened: Mutex::default(),
    };

    // Missing prefill shard fails closed.
    let no_prefill: Vec<String> = full
        .iter()
        .filter(|s| *s != "ming.prefill5")
        .cloned()
        .collect();
    write_manifest(&no_prefill);
    assert!(matches!(
        prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced),
        Err(TtsError::InvalidModel(msg)) if msg.contains("ming.prefill5")
    ));

    // Missing decode shard fails closed.
    let no_decode: Vec<String> = full.iter().filter(|s| *s != "ming.dec3").cloned().collect();
    write_manifest(&no_decode);
    assert!(matches!(
        decode::Decode::open(&backend, &base, [0; 16], PerfHint::Eco),
        Err(TtsError::InvalidModel(msg)) if msg.contains("ming.dec3")
    ));

    // Full 20-graph manifest opens prefill (Balanced) and decode (Eco).
    write_manifest(&full);
    backend.opened.lock().unwrap().clear();
    let _pre = prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
    let dec =
        decode::Decode::open(&backend, &base, [0; 16], decode_perf_hint(PerfHint::Balanced))
            .unwrap();
    assert_eq!(dec.capacity(), decode::CAPACITY);
    let opened = backend.opened.lock().unwrap();
    assert_eq!(opened.len(), 12);
    assert!(opened[..6]
        .iter()
        .all(|(n, h)| n.starts_with("ming.prefill") && *h == PerfHint::Balanced));
    assert!(opened[6..]
        .iter()
        .all(|(n, h)| n.starts_with("ming.dec") && *h == PerfHint::Eco));

    // State::heap_bytes includes DecodeScratch past buffer (~9 MiB for cap=383).
    let st = State::default();
    assert!(st.heap_bytes() >= (6 * 16 * decode::CAPACITY * 64 * 4) as u64);
    assert!(st.decode.heap_bytes() >= (6 * 16 * decode::CAPACITY * 64 * 4) as u64);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn resident_tracks_active_leased_scratch_bytes_and_growth() {
    let base = std::env::temp_dir().join(format!("ming-lease-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
    full.extend((0..6).map(|i| format!("ming.wave{i}")));
    full.extend((0..6).map(|i| format!("ming.prefill{i}")));
    full.extend((0..6).map(|i| format!("ming.dec{i}")));
    std::fs::write(
        base.join("accel_bundle_manifest.json"),
        serde_json::json!({ "subgraphs": full }).to_string(),
    )
    .unwrap();

    let backend = MockBackend {
        health: Arc::new(AccelBackendHealth::new()),
        opened: Mutex::default(),
    };
    let step = AcousticStep::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
    let prefill = prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
    let decode = decode::Decode::open(&backend, &base, [0; 16], PerfHint::Eco).unwrap();
    let wave_dir = base.join("wave");
    std::fs::create_dir_all(&wave_dir).unwrap();
    let qtts_path = wave_dir.join("ming.qtts");
    write_minimal_ming_qtts(&qtts_path);
    let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        qtts_path.to_str().unwrap().into(),
    ))
    .unwrap();
    let wave = Arc::new(Wave::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap());
    let resident = Resident {
        step,
        prefill,
        decode,
        wave,
        lm_health: Arc::new(AccelBackendHealth::new()),
        scratch: Mutex::new(ScratchSlot::new()),
    };

    assert_eq!(resident.scratch_heap_bytes(), 0);
    let min_expected = (6 * 16 * decode::CAPACITY * 64 * 4) as u64;
    let initial_bytes;
    let grown_bytes;
    {
        let mut lease = ScratchLease::acquire(&resident);
        initial_bytes = lease.state_mut().heap_bytes();
        assert!(initial_bytes >= min_expected);
        assert_eq!(resident.scratch_heap_bytes(), initial_bytes);
        assert_eq!(resident.scratch.lock().unwrap().leased_bytes, initial_bytes);

        grown_bytes = resident.mutate_scratch(lease.state_mut(), |s| {
            s.decode.ensure_capacity(decode::CAPACITY + 16);
            s.heap_bytes()
        });
        assert!(grown_bytes > initial_bytes);
        assert_eq!(resident.scratch_heap_bytes(), grown_bytes);
    }
    assert_eq!(resident.scratch.lock().unwrap().leased_bytes, 0);
    assert_eq!(resident.scratch_heap_bytes(), grown_bytes);

    let _ = std::fs::remove_dir_all(&base);
}

#[derive(Default)]
struct RecordedCalls {
    prefill_ids: Vec<String>,
    dec_calls: Vec<(String, usize)>,
}

struct RecordingBackend {
    health: Arc<AccelBackendHealth>,
    calls: Arc<Mutex<RecordedCalls>>,
}

struct RecordingSubgraph {
    id: String,
    health: Arc<AccelBackendHealth>,
    calls: Arc<Mutex<RecordedCalls>>,
}

impl CompiledSubgraph for RecordingSubgraph {
    fn subgraph_id(&self) -> &str {
        &self.id
    }
    fn backend_name(&self) -> &str {
        "mock-rec"
    }
    fn info(&self) -> &voice_hal::plugin_abi::AccelInfo {
        unreachable!()
    }
    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }
    fn run_raw(
        &self,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        _params: &AccelRunParams,
    ) -> Result<(), String> {
        if self.id.starts_with("ming.prefill") {
            self.calls.lock().unwrap().prefill_ids.push(self.id.clone());
            outputs[0].data.fill(0.0);
            outputs[1].data.fill(0.0);
        } else if self.id.starts_with("ming.dec") {
            let mask = inputs[4].data;
            let cap = mask.len() - 1;
            let pos = mask[..cap].iter().take_while(|&&v| v == 0.0).count();
            assert!(mask[pos..cap].iter().all(|&v| v == -10_000.0));
            assert_eq!(mask[cap], 0.0);
            self.calls
                .lock()
                .unwrap()
                .dec_calls
                .push((self.id.clone(), pos));
            outputs[0].data.fill(0.0);
            outputs[1].data.fill(0.0);
        } else {
            for out in outputs {
                out.data.fill(0.0);
            }
        }
        Ok(())
    }
}

impl AccelBackend for RecordingBackend {
    fn backend_id(&self) -> &str {
        "qnn"
    }
    fn target(&self) -> AccelTarget {
        AccelTarget::from_tag("qnn:v79").unwrap()
    }
    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }
    fn open_subgraph(
        &self,
        subgraph_id: &str,
        _graph_dir: &Path,
        _model_fp: [u8; 16],
        _initial_perf_hint: PerfHint,
    ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
        Ok(Arc::new(RecordingSubgraph {
            id: subgraph_id.to_string(),
            health: self.health.clone(),
            calls: self.calls.clone(),
        }))
    }
}

fn write_minimal_ming_qtts(qtts_path: &Path) {
    let fc1_w = vec![0u8; 896 * 64 * 4];
    let fc1_b = vec![0u8; 896 * 4];
    let meta = serde_json::json!({
        "model_arch": "ming_dense",
        "model_id": "test",
        "preset": "ming_dense",
        "sample_rate": 44100,
        "frame_rate_hz": 12.5,
        "voices": [{ "voice_id": "v", "display_name": "V", "language_tag": "zh", "preview_text": "p" }]
    });
    let meta_bytes = meta.to_string().into_bytes();
    let align = |n: usize| (n + 63) & !63;
    let meta_off = 128usize;
    let tidx_off = align(meta_off + meta_bytes.len());
    let name_w = b"audio.decoder.fc1.weight";
    let name_b = b"audio.decoder.fc1.bias";
    let tidx_len = (4 + name_w.len() + 56) + (4 + name_b.len() + 56);
    let w_off = align(tidx_off + tidx_len);
    let b_off = align(w_off + fc1_w.len());
    let mut buf = vec![0u8; b_off + fc1_b.len()];
    let mut hdr = Vec::with_capacity(100);
    hdr.extend_from_slice(b"QTTS0001");
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&0u32.to_le_bytes());
    hdr.extend_from_slice(&[0u8; 16]);
    for v in [
        meta_off as u64,
        meta_bytes.len() as u64,
        0,
        0,
        0,
        0,
        tidx_off as u64,
        tidx_len as u64,
    ] {
        hdr.extend_from_slice(&v.to_le_bytes());
    }
    hdr.extend_from_slice(&2u32.to_le_bytes());
    let crc = voice_runtime::package::crc32_ieee(&hdr);
    buf[..100].copy_from_slice(&hdr);
    buf[100..104].copy_from_slice(&crc.to_le_bytes());
    buf[meta_off..meta_off + meta_bytes.len()].copy_from_slice(&meta_bytes);
    let mut cur = tidx_off;
    for (name, shape0, shape1, off, len) in [
        (name_w.as_slice(), 896u64, 64u64, w_off as u64, fc1_w.len() as u64),
        (name_b.as_slice(), 896u64, 0u64, b_off as u64, fc1_b.len() as u64),
    ] {
        buf[cur..cur + 4].copy_from_slice(&(name.len() as u32).to_le_bytes());
        cur += 4;
        buf[cur..cur + name.len()].copy_from_slice(name);
        cur += name.len();
        let ndim: u16 = if shape1 == 0 { 1 } else { 2 };
        for h in [1u16, 0u16, 0u16, ndim] {
            buf[cur..cur + 2].copy_from_slice(&h.to_le_bytes());
            cur += 2;
        }
        for q in [shape0, shape1, 0u64, 0u64, off, len] {
            buf[cur..cur + 8].copy_from_slice(&q.to_le_bytes());
            cur += 8;
        }
    }
    buf[w_off..w_off + fc1_w.len()].copy_from_slice(&fc1_w);
    buf[b_off..b_off + fc1_b.len()].copy_from_slice(&fc1_b);
    std::fs::write(qtts_path, buf).unwrap();
}

#[test]
fn long_prompt_tail_stays_on_cpu_and_tracks_scratch_reservations() {
    let base = std::env::temp_dir().join(format!("ming-tail-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
    full.extend((0..6).map(|i| format!("ming.wave{i}")));
    full.extend((0..6).map(|i| format!("ming.prefill{i}")));
    full.extend((0..6).map(|i| format!("ming.dec{i}")));
    std::fs::write(
        base.join("accel_bundle_manifest.json"),
        serde_json::json!({ "subgraphs": full }).to_string(),
    )
    .unwrap();
    let qtts_path = base.join("ming.qtts");
    write_minimal_ming_qtts(&qtts_path);
    let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        qtts_path.to_str().unwrap().into(),
    ))
    .unwrap();

    let calls = Arc::new(Mutex::new(RecordedCalls::default()));
    let backend = RecordingBackend {
        health: Arc::new(AccelBackendHealth::new()),
        calls: calls.clone(),
    };
    let payloads = super::backbone::tests::make_zero_row_q8_payloads();
    let embed_bytes = vec![0u8; 256 * 896 * 2];
    // prefix(40) + 134 ASCII bytes + suffix(1) = 175 tokens (> 168 prefill window).
    let lm = super::backbone::tests::make_synthetic_backbone_shared(
        24,
        &payloads,
        &embed_bytes,
        "v",
        prefill::PREFIX_LEN,
        1,
        [0.0, 1.0],
    );
    let text = "a".repeat(134);
    assert_eq!(lm.prompt_for("v", &text).unwrap().len(), 175);

    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
    let cpu = PoolCpuBackend::new(&pool);
    let cancel = CancelToken::new();

    // Case 1: prompt.len() == 175 <= cap == 383.
    // Tokens 168..175 must run on CPU prefill_batch, NOT ming.dec*; first dec call is at pos=175.
    {
        let step = AcousticStep::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        let prefill =
            prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        assert!(!prefill.has_cached_prefix("v"));
        prefill.seed_prefix_for_test("v", vec![0.0; 6 * 16 * prefill::PREFIX_LEN * 64]);
        assert!(prefill.has_cached_prefix("v"));
        let decode = decode::Decode::open(&backend, &base, [0; 16], PerfHint::Eco).unwrap();
        let wave = Arc::new(Wave::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap());
        let resident = Resident {
            step,
            prefill,
            decode,
            wave: wave.clone(),
            lm_health: Arc::new(AccelBackendHealth::new()),
            scratch: Mutex::new(ScratchSlot::new()),
        };
        let mut lease = ScratchLease::acquire(&resident);
        let before = resident.scratch_heap_bytes();
        let mut frag = Fragment::new(wave, PerfHint::Balanced);
        let mut rng = SplitMix64::new(1);
        resident
            .generate_streaming(
                &lm,
                &cpu,
                lease.state_mut(),
                &mut frag,
                "v",
                &text,
                &mut rng,
                PerfHint::Balanced,
                PerfHint::Eco,
                &cancel,
                &mut |_| Ok(()),
            )
            .unwrap();
        // Prefill + tail batch reservations increased tracked leased scratch bytes immediately.
        assert!(resident.scratch_heap_bytes() > before);
        assert_eq!(resident.scratch_heap_bytes(), lease.state_mut().heap_bytes());
        assert_eq!(lease.state_mut().cache.len(), 175);
        // stop_head bias [0.0, 1.0] stops at i=4 -> 4 autoregressive step_lm calls (pos 175..=178).
        assert_eq!(lease.state_mut().decode.len(), 179);

        let rec = calls.lock().unwrap();
        assert_eq!(rec.prefill_ids.len(), 6);
        assert_eq!(rec.dec_calls.len(), 4 * 6);
        let positions: Vec<usize> = rec.dec_calls.iter().map(|(_, p)| *p).collect();
        for (step_idx, pos) in (175..=178).enumerate() {
            assert_eq!(&positions[step_idx * 6..(step_idx + 1) * 6], &[pos; 6]);
        }
    }

    // Case 2: prompt.len() == 175 > cap == 174 -> ming.dec* is NEVER called; CPU handles everything.
    {
        calls.lock().unwrap().prefill_ids.clear();
        calls.lock().unwrap().dec_calls.clear();
        let step = AcousticStep::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        let prefill =
            prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        prefill.seed_prefix_for_test("v", vec![0.0; 6 * 16 * prefill::PREFIX_LEN * 64]);
        let decode =
            decode::Decode::open_with_capacity(&backend, &base, [0; 16], PerfHint::Eco, 174)
                .unwrap();
        let wave = Arc::new(Wave::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap());
        let resident = Resident {
            step,
            prefill,
            decode,
            wave: wave.clone(),
            lm_health: Arc::new(AccelBackendHealth::new()),
            scratch: Mutex::new(ScratchSlot::new()),
        };
        let mut lease = ScratchLease::acquire(&resident);
        let mut frag = Fragment::new(wave, PerfHint::Balanced);
        let mut rng = SplitMix64::new(1);
        resident
            .generate_streaming(
                &lm,
                &cpu,
                lease.state_mut(),
                &mut frag,
                "v",
                &text,
                &mut rng,
                PerfHint::Balanced,
                PerfHint::Eco,
                &cancel,
                &mut |_| Ok(()),
            )
            .unwrap();
        assert_eq!(lease.state_mut().cache.len(), 179);
        assert_eq!(lease.state_mut().decode.len(), 0);
        assert_eq!(resident.scratch_heap_bytes(), lease.state_mut().heap_bytes());

        let rec = calls.lock().unwrap();
        assert_eq!(rec.prefill_ids.len(), 6);
        assert!(
            rec.dec_calls.is_empty(),
            "ming.dec* must not run when prompt.len() > cap"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn scratch_lease_tracks_prefill_batch_and_cpu_fallback_kv_doubling() {
    let base = std::env::temp_dir().join(format!("ming-kvgrow-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
    full.extend((0..6).map(|i| format!("ming.wave{i}")));
    full.extend((0..6).map(|i| format!("ming.prefill{i}")));
    full.extend((0..6).map(|i| format!("ming.dec{i}")));
    std::fs::write(
        base.join("accel_bundle_manifest.json"),
        serde_json::json!({ "subgraphs": full }).to_string(),
    )
    .unwrap();
    let qtts_path = base.join("ming.qtts");
    write_minimal_ming_qtts(&qtts_path);
    let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        qtts_path.to_str().unwrap().into(),
    ))
    .unwrap();

    let backend = MockBackend {
        health: Arc::new(AccelBackendHealth::new()),
        opened: Mutex::default(),
    };
    let step = AcousticStep::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
    let prefill = prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
    let decode =
        decode::Decode::open_with_capacity(&backend, &base, [0; 16], PerfHint::Eco, 256)
            .unwrap();
    let wave = Arc::new(Wave::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap());
    let resident = Resident {
        step,
        prefill,
        decode,
        wave,
        lm_health: Arc::new(AccelBackendHealth::new()),
        scratch: Mutex::new(ScratchSlot::new()),
    };

    let payloads = super::backbone::tests::make_zero_row_q8_payloads();
    let embed_bytes = vec![0u8; 896 * 2];
    let lm = super::backbone::tests::make_synthetic_backbone_shared(
        24,
        &payloads,
        &embed_bytes,
        "v",
        prefill::PREFIX_LEN,
        1,
        [0.0, 1.0],
    );
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
    let cpu = PoolCpuBackend::new(&pool);

    let mut lease = ScratchLease::acquire(&resident);
    let bytes_init = lease.state_mut().heap_bytes();
    assert_eq!(lease.state_mut().cache.capacity(), 256);

    // Reservation helpers grow State before prefill/batch execution.
    let bytes_reserved = resident.mutate_scratch(lease.state_mut(), |s| {
        s.reserve_prefill(prefill::PREFIX_LEN, prefill::WINDOW_LEN);
        s.reserve_batch(prefill::PREFIX_LEN);
        s.heap_bytes()
    });
    assert!(bytes_reserved > bytes_init);
    assert_eq!(resident.scratch_heap_bytes(), bytes_reserved);

    // Simulate pos == cap transition (256 -> 512) with a pre-cancelled token so we prove
    // leased_bytes updates BEFORE lm.step returns.
    let bytes_before_256_to_512 = resident.mutate_scratch(lease.state_mut(), |s| {
        s.cache.set_len(256);
        s.decode.ensure_capacity(256);
        s.decode.import_from_cache(&s.cache, 256).unwrap();
        s.heap_bytes()
    });
    let mut on_npu = true;
    let cancel_now = CancelToken::new();
    cancel_now.cancel();
    let err = resident.step_lm(
        &lm,
        &cpu,
        lease.state_mut(),
        [0.0; 896],
        &mut on_npu,
        PerfHint::Eco,
        &cancel_now,
    );
    assert!(matches!(err, Err(TtsError::Cancelled)));
    assert!(!on_npu);
    assert_eq!(lease.state_mut().cache.capacity(), 512);
    let bytes_512 = lease.state_mut().heap_bytes();
    assert_eq!(resident.scratch_heap_bytes(), bytes_512);
    assert_eq!(
        bytes_512 - bytes_before_256_to_512,
        (24 * 256 * 128 * 2 * std::mem::size_of::<f32>()) as u64
    );

    // CPU fallback step crossing 512 -> 1024 also updates leased_bytes BEFORE lm.step.
    lease.state_mut().cache.set_len(512);
    let err2 = resident.step_lm(
        &lm,
        &cpu,
        lease.state_mut(),
        [0.0; 896],
        &mut on_npu,
        PerfHint::Eco,
        &cancel_now,
    );
    assert!(matches!(err2, Err(TtsError::Cancelled)));
    assert_eq!(lease.state_mut().cache.capacity(), 1024);
    let bytes_1024 = lease.state_mut().heap_bytes();
    assert_eq!(resident.scratch_heap_bytes(), bytes_1024);
    assert_eq!(
        bytes_1024 - bytes_512,
        (24 * 512 * 128 * 2 * std::mem::size_of::<f32>()) as u64
    );

    // Normal (non-cancelled) CPU fallback step completes and keeps leased bytes exact.
    lease.state_mut().cache.set_len(512);
    resident
        .step_lm(
            &lm,
            &cpu,
            lease.state_mut(),
            [0.0; 896],
            &mut on_npu,
            PerfHint::Eco,
            &CancelToken::new(),
        )
        .unwrap();
    assert_eq!(lease.state_mut().cache.len(), 513);
    assert_eq!(resident.scratch_heap_bytes(), lease.state_mut().heap_bytes());

    // Dropping the lease preserves the tracked grown heap size on Resident.
    drop(lease);
    assert_eq!(resident.scratch.lock().unwrap().leased_bytes, 0);
    assert_eq!(resident.scratch_heap_bytes(), bytes_1024);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn scratch_heap_bytes_blocks_during_concurrent_mutate_scratch_growth() {
    let base = std::env::temp_dir().join(format!("ming-scratch-race-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
    full.extend((0..6).map(|i| format!("ming.wave{i}")));
    full.extend((0..6).map(|i| format!("ming.prefill{i}")));
    full.extend((0..6).map(|i| format!("ming.dec{i}")));
    std::fs::write(
        base.join("accel_bundle_manifest.json"),
        serde_json::json!({ "subgraphs": full }).to_string(),
    )
    .unwrap();
    let qtts_path = base.join("ming.qtts");
    write_minimal_ming_qtts(&qtts_path);
    let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        qtts_path.to_str().unwrap().into(),
    ))
    .unwrap();

    let backend = MockBackend {
        health: Arc::new(AccelBackendHealth::new()),
        opened: Mutex::default(),
    };
    let step = AcousticStep::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
    let prefill = prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
    let decode = decode::Decode::open(&backend, &base, [0; 16], PerfHint::Eco).unwrap();
    let wave = Arc::new(Wave::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap());
    let resident = Arc::new(Resident {
        step,
        prefill,
        decode,
        wave,
        lm_health: Arc::new(AccelBackendHealth::new()),
        scratch: Mutex::new(ScratchSlot::new()),
    });

    let mut lease = ScratchLease::acquire(&resident);
    let pre_growth = lease.state_mut().heap_bytes();
    assert_eq!(lease.state_mut().cache.capacity(), 256);
    let expected_post_growth =
        pre_growth + (24 * 256 * 128 * 2 * std::mem::size_of::<f32>()) as u64;

    let (entered_tx, entered_rx) = mpsc::channel();
    let (blocked_tx, blocked_rx) = mpsc::channel();
    let growth_published = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let growth_published_reader = growth_published.clone();
    let resident_reader = resident.clone();

    let reader = std::thread::spawn(move || {
        entered_rx.recv().unwrap();
        // Deterministically verify that the exact ScratchSlot mutex read by
        // `scratch_heap_bytes()` is exclusively held while KV growth is in flight.
        assert!(
            matches!(
                resident_reader.scratch.try_lock(),
                Err(std::sync::TryLockError::WouldBlock)
            ),
            "ScratchSlot mutex was not held during mutate_scratch KV growth"
        );
        blocked_tx.send(()).unwrap();
        let observed = resident_reader.scratch_heap_bytes();
        let published = growth_published_reader.load(Ordering::Acquire);
        (observed, published)
    });

    resident.mutate_scratch(lease.state_mut(), |s| {
        s.cache.ensure_capacity(512);
        assert_eq!(s.cache.capacity(), 512);
        assert!(s.heap_bytes() >= expected_post_growth);
        // Signal reader after KV capacity has grown but before `mutate_scratch`
        // publishes `guard.leased_bytes` and drops the lock.
        entered_tx.send(()).unwrap();
        blocked_rx.recv().unwrap();
        growth_published.store(true, Ordering::Release);
    });

    let (observed, published) = reader.join().unwrap();
    assert!(
        published,
        "concurrent reader bypassed ScratchSlot mutex before mutate_scratch finished"
    );
    assert!(
        observed >= expected_post_growth,
        "observed stale pre-growth scratch bytes: {observed} < {expected_post_growth}"
    );

    drop(lease);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn waveform_anomaly_detector_and_env_overrides() {
    assert_eq!(detect_ming_waveform_anomaly(11, 40_000, 0.0, 0), None);
    assert_eq!(
        detect_ming_waveform_anomaly(12, 44_100, 0.0, 0),
        Some("silent_output")
    );
    assert_eq!(
        detect_ming_waveform_anomaly(40, 140_000, 1e-5, 0),
        Some("silent_output")
    );
    // Normal bright speech (e.g. sibilants/plosives) with sporadic |delta|>=0.5 must NOT kill NPU LM.
    assert_eq!(detect_ming_waveform_anomaly(40, 140_000, 0.95, 25), None);
    assert_eq!(detect_ming_waveform_anomaly(80, 280_000, 1.25, 100), None);
    // Catastrophic peak overflow or high-density rail-to-rail static trips waveform_explosion.
    assert_eq!(
        detect_ming_waveform_anomaly(40, 140_000, 4.5, 0),
        Some("waveform_explosion")
    );
    assert_eq!(
        detect_ming_waveform_anomaly(40, 10_000, 0.95, 64),
        Some("waveform_explosion")
    );

    assert_eq!(parse_bool_flag(None), None);
    assert_eq!(parse_bool_flag(Some("")), None);
    assert_eq!(parse_bool_flag(Some("maybe")), None);
    for t in ["1", "true", "TRUE", "on", "Yes"] {
        assert_eq!(parse_bool_flag(Some(t)), Some(true));
    }
    for f in ["0", "false", "FALSE", "off", "No"] {
        assert_eq!(parse_bool_flag(Some(f)), Some(false));
    }

    assert_eq!(
        resolve_ming_decode_perf_hint(PerfHint::Balanced, false, None),
        PerfHint::Eco
    );
    assert_eq!(
        resolve_ming_decode_perf_hint(PerfHint::Balanced, false, Some("balanced")),
        PerfHint::Balanced
    );
    assert_eq!(
        resolve_ming_decode_perf_hint(PerfHint::Balanced, false, Some("sustained")),
        PerfHint::Sustained
    );
    // Thermal Eco always overrides env preference.
    assert_eq!(
        resolve_ming_decode_perf_hint(PerfHint::Balanced, true, Some("burst")),
        PerfHint::Eco
    );
    // Unknown override falls back safely to default decode_perf_hint.
    assert_eq!(
        resolve_ming_decode_perf_hint(PerfHint::Balanced, false, Some("invalid")),
        PerfHint::Eco
    );
}

struct FailingShardBackend {
    health: Arc<AccelBackendHealth>,
    fail_id: String,
    fail_at_pos: Option<usize>,
}

struct FailingShardSubgraph {
    id: String,
    health: Arc<AccelBackendHealth>,
    fail_id: String,
    fail_at_pos: Option<usize>,
}

impl CompiledSubgraph for FailingShardSubgraph {
    fn subgraph_id(&self) -> &str {
        &self.id
    }
    fn backend_name(&self) -> &str {
        "mock-fail"
    }
    fn info(&self) -> &voice_hal::plugin_abi::AccelInfo {
        unreachable!()
    }
    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }
    fn run_raw(
        &self,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        _params: &AccelRunParams,
    ) -> Result<(), String> {
        if self.id == self.fail_id {
            let should_fail = match self.fail_at_pos {
                None => true,
                Some(target_pos) if self.id.starts_with("ming.dec") => {
                    let mask = inputs[4].data;
                    let cap = mask.len() - 1;
                    let pos = mask[..cap].iter().take_while(|&&v| v == 0.0).count();
                    pos == target_pos
                }
                Some(_) => false,
            };
            if should_fail {
                return Err(format!("simulated failure on {}", self.id));
            }
        }
        for out in outputs {
            out.data.fill(0.0);
        }
        Ok(())
    }
}

impl AccelBackend for FailingShardBackend {
    fn backend_id(&self) -> &str {
        "qnn"
    }
    fn target(&self) -> AccelTarget {
        AccelTarget::from_tag("qnn:v85").unwrap()
    }
    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }
    fn open_subgraph(
        &self,
        subgraph_id: &str,
        _graph_dir: &Path,
        _model_fp: [u8; 16],
        _initial_perf_hint: PerfHint,
    ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
        Ok(Arc::new(FailingShardSubgraph {
            id: subgraph_id.to_string(),
            health: self.health.clone(),
            fail_id: self.fail_id.clone(),
            fail_at_pos: self.fail_at_pos,
        }))
    }
}

fn write_full_ming_manifest(base: &Path) {
    let mut full: Vec<String> = vec!["ming.dit".into(), "ming.feedback".into()];
    full.extend((0..6).map(|i| format!("ming.wave{i}")));
    full.extend((0..6).map(|i| format!("ming.prefill{i}")));
    full.extend((0..6).map(|i| format!("ming.dec{i}")));
    std::fs::write(
        base.join("accel_bundle_manifest.json"),
        serde_json::json!({ "subgraphs": full }).to_string(),
    )
    .unwrap();
}

#[test]
fn prefill_failure_falls_back_to_cpu_without_poisoning_backend() {
    let base =
        std::env::temp_dir().join(format!("ming-prefill-fb-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    write_full_ming_manifest(&base);
    let qtts_path = base.join("ming.qtts");
    write_minimal_ming_qtts(&qtts_path);
    let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        qtts_path.to_str().unwrap().into(),
    ))
    .unwrap();

    let shared_health = Arc::new(AccelBackendHealth::new());
    let backend = FailingShardBackend {
        health: shared_health.clone(),
        fail_id: "ming.prefill2".into(),
        fail_at_pos: None,
    };
    let resident = Resident::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap();
    resident
        .prefill
        .seed_prefix_for_test("v", vec![0.0; 6 * 16 * prefill::PREFIX_LEN * 64]);

    let payloads = super::backbone::tests::make_zero_row_q8_payloads();
    let embed_bytes = vec![0u8; 256 * 896 * 2];
    let lm = super::backbone::tests::make_synthetic_backbone_shared(
        24,
        &payloads,
        &embed_bytes,
        "v",
        prefill::PREFIX_LEN,
        1,
        [0.0, 1.0],
    );
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
    let cpu = PoolCpuBackend::new(&pool);
    let mut lease = ScratchLease::acquire(&resident);
    let mut frag = Fragment::new(resident.wave.clone(), PerfHint::Balanced);
    let mut rng = SplitMix64::new(7);
    let mut stats = PieceStats::default();

    resident
        .generate_streaming_with_stats(
            &lm,
            &cpu,
            lease.state_mut(),
            &mut frag,
            "v",
            "a",
            &mut rng,
            PerfHint::Balanced,
            PerfHint::Eco,
            false,
            &CancelToken::new(),
            &mut stats,
            &mut || {},
            &mut |_| Ok(()),
        )
        .expect("prefill failure must fall back cleanly to CPU LM");

    assert!(resident.lm_health.is_poisoned());
    assert!(stats.fallback_triggered);
    assert!(!stats.used_npu_lm);
    assert!(stats.stopped_by_head);
    assert!(!shared_health.is_poisoned(), "shared dit/wave health must stay unpoisoned");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn decode_failure_exports_kv_and_falls_back_to_cpu_without_poisoning_backend() {
    let base =
        std::env::temp_dir().join(format!("ming-decode-fb-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    write_full_ming_manifest(&base);
    let qtts_path = base.join("ming.qtts");
    write_minimal_ming_qtts(&qtts_path);
    let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        qtts_path.to_str().unwrap().into(),
    ))
    .unwrap();

    let text = "hi";
    let payloads = super::backbone::tests::make_zero_row_q8_payloads();
    let embed_bytes = vec![0u8; 256 * 896 * 2];
    let lm = super::backbone::tests::make_synthetic_backbone_shared(
        24,
        &payloads,
        &embed_bytes,
        "v",
        prefill::PREFIX_LEN,
        1,
        [0.0, 1.0],
    );
    let prompt_len = lm.prompt_for("v", text).unwrap().len();
    let fail_pos = prompt_len + 1;

    let shared_health = Arc::new(AccelBackendHealth::new());
    let backend = FailingShardBackend {
        health: shared_health.clone(),
        fail_id: "ming.dec3".into(),
        fail_at_pos: Some(fail_pos),
    };
    let resident = Resident::open(&pkg, &backend, &base, PerfHint::Balanced).unwrap();
    resident
        .prefill
        .seed_prefix_for_test("v", vec![0.0; 6 * 16 * prefill::PREFIX_LEN * 64]);

    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
    let cpu = PoolCpuBackend::new(&pool);
    let mut lease = ScratchLease::acquire(&resident);
    let mut frag = Fragment::new(resident.wave.clone(), PerfHint::Balanced);
    let mut rng = SplitMix64::new(7);
    let mut stats = PieceStats::default();

    resident
        .generate_streaming_with_stats(
            &lm,
            &cpu,
            lease.state_mut(),
            &mut frag,
            "v",
            text,
            &mut rng,
            PerfHint::Balanced,
            PerfHint::Eco,
            false,
            &CancelToken::new(),
            &mut stats,
            &mut || {},
            &mut |_| Ok(()),
        )
        .expect("decode shard failure must export KV and fall back cleanly to CPU LM");

    assert!(resident.lm_health.is_poisoned());
    assert!(stats.fallback_triggered);
    assert!(stats.stopped_by_head);
    assert_eq!(lease.state_mut().cache.len(), prompt_len + 4);
    assert!(!shared_health.is_poisoned(), "shared dit/wave health must stay unpoisoned");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn ming_supported_languages_are_all_registered_and_exclude_thai() {
    use std::collections::BTreeSet;

    assert_eq!(MING_SUPPORTED_LANGUAGES.len(), 7);
    assert!(!MING_SUPPORTED_LANGUAGES.contains(&"th"));
    let mut seen = BTreeSet::new();
    for &code in MING_SUPPORTED_LANGUAGES {
        assert!(seen.insert(code), "duplicate Ming language `{code}`");
        assert!(
            voice_models::language_registry::is_registered_language(code),
            "Ming declares unregistered language `{code}`"
        );
    }
}

#[test]
fn ming_validates_pcm_before_delivery_without_rejecting_short_pauses() {
    assert!(check_ming_pcm(&[0.0, 0.0, 0.0]).is_ok());
    for s in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(check_ming_pcm(&[0.01, s]).is_err());
    }
}

#[test]
fn ming_activate_npu_rechecks_bundle_capabilities() {
    let dir = std::env::temp_dir().join(format!("ming_caps_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let npu = |model: &str, soc_id: Option<&str>| {
        let sigs = voice_hal::soc_registry::SocSignals { soc_manufacturer: Some("Qualcomm"), soc_model: Some(model), soc_id, ..Default::default() };
        let voice_hal::soc_registry::SocIdentityResolution::Matched(e) = voice_hal::soc_registry::resolve_soc_identity(&sigs) else { panic!("no match"); };
        voice_hal::NpuCapability {
            vendor: voice_hal::NpuVendor::QualcommHexagon { arch: e.hexagon_arch },
            fast_rpc_accessible: true,
            auth_policy: voice_hal::AccelAuthPolicy::Authoritative { soc_id: e.id, backend_id: e.backend, target_tag: e.target_tag, hexagon_arch: e.hexagon_arch, native_w4a16: true, native_fp16: e.native_fp16, physical_vtcm_mb: e.physical_vtcm_mb },
        }
    };
    let (sm7675, sm8550) = (npu("SM7675", Some("632")), npu("SM8550", Some("519")));
    assert!(check_ming_bundle_caps(&dir, &sm7675).is_ok());
    let m = dir.join("accel_bundle_manifest.json");
    std::fs::write(&m, r#"{"schema_version":1,"backend_id":"qnn","target_tag":"qnn:v73","subgraphs":["ming.dit"]}"#).unwrap();
    assert!(check_ming_bundle_caps(&dir, &sm7675).is_err());
    assert!(check_ming_bundle_caps(&dir, &sm8550).is_ok());
    std::fs::write(&m, r#"{"broken":true}"#).unwrap();
    assert!(check_ming_bundle_caps(&dir, &sm8550).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ming_thermal_governor_hysteresis_and_native_rtf() {
    use std::time::{Duration, Instant};
    use voice_hal::adpf::ThermalHeadroom;
    use voice_runtime::thermal::{compute_rtf, native_audio_ms, thermal_max_threads, ThermalGovernor};

    let t0 = Instant::now();
    let mut gov = ThermalGovernor::new();
    // 0.80 early warning shifts Ming to Eco without cutting thread cap via headroom_hot.
    let warn = gov.update(ThermalLevel::Light, Some(ThermalHeadroom { value: 0.80 }), t0);
    assert!(warn.prefer_eco && !warn.hot_eco && !warn.headroom_hot);
    assert_eq!(thermal_max_threads(warn.level, warn.headroom_hot).min(MING_LM_MAX_THREADS), 4);

    // First piece with floor=Moderate, live=None, headroom=None enables Eco while keeping 4 threads.
    let hot = gov.update(ThermalLevel::Moderate, None, t0 + Duration::from_secs(1));
    assert!(hot.hot_eco && hot.prefer_eco && !hot.headroom_hot);
    assert_eq!(thermal_max_threads(hot.level, hot.headroom_hot), 4);
    assert_eq!(thermal_max_threads(hot.level, hot.headroom_hot).min(MING_LM_MAX_THREADS), 4);
    // Subsequent piece 2s later with Light + no headroom stays Eco with 4-thread Ming cap.
    let hold = gov.update(ThermalLevel::Light, None, t0 + Duration::from_secs(3));
    assert!(hold.hot_eco && hold.prefer_eco && !hold.headroom_hot);
    assert_eq!(thermal_max_threads(hold.level, hold.headroom_hot).min(MING_LM_MAX_THREADS), 4);
    // Severe or headroom >= 0.95 drops Ming to 2 threads.
    let severe = gov.update(ThermalLevel::Severe, None, t0 + Duration::from_secs(4));
    assert_eq!(thermal_max_threads(severe.level, severe.headroom_hot), 2);
    let hr_hot = gov.update(ThermalLevel::Light, Some(ThermalHeadroom { value: 0.95 }), t0 + Duration::from_secs(5));
    assert!(hr_hot.headroom_hot);
    assert_eq!(thermal_max_threads(hr_hot.level, hr_hot.headroom_hot), 2);
    let done = gov.update(ThermalLevel::None, None, t0 + Duration::from_secs(15));
    assert!(!done.hot_eco && !done.prefer_eco && !done.headroom_hot);

    assert_eq!(native_audio_ms(88_200, 44_100), 2000.0);
    assert_eq!(compute_rtf(500.0, native_audio_ms(88_200, 44_100)), 0.25);
}
