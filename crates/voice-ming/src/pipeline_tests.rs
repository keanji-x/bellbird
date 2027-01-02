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
    prefill0_past: Vec<Vec<f32>>,
    dec_calls: Vec<(String, usize)>,
    dit_previous: Vec<Vec<f32>>,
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
            let mut calls = self.calls.lock().unwrap();
            calls.prefill_ids.push(self.id.clone());
            if self.id == "ming.prefill0" {
                if let Some(past) = inputs.iter().find(|t| t.name.to_str() == Ok("past")) {
                    calls.prefill0_past.push(past.data.to_vec());
                }
            }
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
        } else if self.id == "ming.dit" {
            if let Some(prev) = inputs.iter().find(|t| t.name.to_str() == Ok("previous")) {
                self.calls.lock().unwrap().dit_previous.push(prev.data.to_vec());
            }
            for out in outputs {
                out.data.fill(0.0);
            }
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
    let resident =
        Resident::open(&pkg, &backend, &base, PerfHint::Balanced, DEFAULT_FLOW_STEPS).unwrap();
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
    let resident =
        Resident::open(&pkg, &backend, &base, PerfHint::Balanced, DEFAULT_FLOW_STEPS).unwrap();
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

struct TaggedMockBackend {
    target_tag: &'static str,
    health: Arc<AccelBackendHealth>,
    opened: Mutex<Vec<String>>,
}

impl AccelBackend for TaggedMockBackend {
    fn backend_id(&self) -> &str {
        self.target_tag
            .split_once(':')
            .map_or(self.target_tag, |(id, _)| id)
    }
    fn target(&self) -> AccelTarget {
        AccelTarget::from_tag(self.target_tag).unwrap()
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
        self.opened.lock().unwrap().push(subgraph_id.to_string());
        Ok(Arc::new(DummySubgraph {
            id: subgraph_id.to_string(),
            health: self.health.clone(),
        }))
    }
}

/// Build a sparse 24-layer `ming_dense` `.qtts` container that passes full `WeightPackage::open`
/// and `Backbone::load` validation while keeping zero-filled weight bodies as filesystem holes.
fn write_sparse_ming_qtts(qtts_path: &Path, sample_rate: u32, voices: serde_json::Value) {
    write_sparse_ming_qtts_with_config(
        qtts_path,
        sample_rate,
        voices,
        serde_json::json!({
            "prefix": [0],
            "suffix": [0],
            "speaker_pad": 0
        }),
        &[],
        false,
    );
}

fn write_sparse_ming_qtts_with_config(
    qtts_path: &Path,
    sample_rate: u32,
    voices: serde_json::Value,
    model_config: serde_json::Value,
    extra_tensors: &[(&str, u16, &[u64], &[u8])],
    nonzero_layer0_qkv: bool,
) {
    use std::io::{Seek, SeekFrom, Write};

    const WIDTH: u64 = 896;
    const FF: u64 = 4864;
    let align = |n: usize| (n + 63) & !63;

    let meta = serde_json::json!({
        "model_arch": "ming_dense",
        "model_id": "ming_sparse_test",
        "preset": "ming_dense",
        "sample_rate": sample_rate,
        "frame_rate_hz": 12.5,
        "model_config": model_config,
        "voices": voices,
    });
    let meta_bytes = meta.to_string().into_bytes();

    let mut vocab = serde_json::Map::new();
    let mut n_ext = 0u32;
    for b in 0u32..=255 {
        let ch = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
        {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n_ext).unwrap();
            n_ext += 1;
            c
        };
        vocab.insert(ch.to_string(), serde_json::Value::from(b));
    }
    let tok_json = serde_json::to_vec(&serde_json::json!({
        "model": { "vocab": vocab, "merges": [] }
    }))
    .unwrap();
    let mut vocab_sec = Vec::with_capacity(16 + tok_json.len());
    vocab_sec.extend_from_slice(&0u32.to_le_bytes()); // vocab_count (empty remap)
    vocab_sec.extend_from_slice(&256u32.to_le_bytes()); // orig_vocab_size
    vocab_sec.extend_from_slice(&(tok_json.len() as u32).to_le_bytes());
    vocab_sec.extend_from_slice(&0u32.to_le_bytes());
    vocab_sec.extend_from_slice(&tok_json);

    struct TensorSpec {
        name: String,
        dtype: u16,
        ndim: u16,
        shape0: u64,
        shape1: u64,
        byte_len: usize,
        q8_rows: Option<usize>,
    }
    let spec = |name: String, dtype, ndim, shape0, shape1, byte_len, q8_rows| TensorSpec {
        name,
        dtype,
        ndim,
        shape0,
        shape1,
        byte_len,
        q8_rows,
    };
    let mut specs = vec![
        spec("embeddings".into(), 2, 2, 256, WIDTH, 256 * WIDTH as usize * 2, None),
        spec("model.model.norm.weight".into(), 0, 1, WIDTH, 0, WIDTH as usize * 4, None),
        spec("stop_head.weight".into(), 0, 2, 2, WIDTH, 2 * WIDTH as usize * 4, None),
        spec("stop_head.bias".into(), 0, 1, 2, 0, 2 * 4, None),
        spec("audio.decoder.fc1.weight".into(), 1, 2, WIDTH, 64, WIDTH as usize * 64 * 2, None),
        spec("audio.decoder.fc1.bias".into(), 1, 1, WIDTH, 0, WIDTH as usize * 2, None),
    ];
    for i in 0..24 {
        specs.push(spec(format!("layers.{i}.input_layernorm.weight"), 0, 1, WIDTH, 0, WIDTH as usize * 4, None));
        specs.push(spec(format!("layers.{i}.post_attention_layernorm.weight"), 0, 1, WIDTH, 0, WIDTH as usize * 4, None));
        specs.push(spec(format!("layers.{i}.bias"), 0, 1, 1152, 0, 1152 * 4, None));
        specs.push(spec(format!("layers.{i}.qkv"), 5, 2, 1152, WIDTH, 1152 * (WIDTH as usize + 4), Some(1152)));
        specs.push(spec(format!("layers.{i}.out"), 5, 2, WIDTH, WIDTH, WIDTH as usize * (WIDTH as usize + 4), Some(WIDTH as usize)));
        specs.push(spec(format!("layers.{i}.gate_up"), 5, 2, FF * 2, WIDTH, (FF * 2) as usize * (WIDTH as usize + 4), Some((FF * 2) as usize)));
        specs.push(spec(format!("layers.{i}.down"), 5, 2, WIDTH, FF, WIDTH as usize * (FF as usize + 4), Some(WIDTH as usize)));
    }
    let mut raw_writes: Vec<(usize, Vec<u8>)> = Vec::new();
    for &(name, dtype, shape, bytes) in extra_tensors {
        assert!((1..=2).contains(&shape.len()));
        specs.push(spec(
            name.into(),
            dtype,
            shape.len() as u16,
            shape[0],
            shape.get(1).copied().unwrap_or(0),
            bytes.len(),
            None,
        ));
    }

    let meta_off = 128usize;
    let vocab_off = align(meta_off + meta_bytes.len());
    let tidx_off = align(vocab_off + vocab_sec.len());
    let tidx_len: usize = specs.iter().map(|s| 4 + s.name.len() + 56).sum();
    let mut payload_cur = align(tidx_off + tidx_len);

    let mut tidx_buf = Vec::with_capacity(tidx_len);
    let mut scale_writes: Vec<(usize, usize)> = Vec::new();
    let extra_start = specs.len() - extra_tensors.len();
    for (idx, s) in specs.iter().enumerate() {
        let off = align(payload_cur);
        payload_cur = off + s.byte_len;
        if let Some(rows) = s.q8_rows {
            scale_writes.push((off, rows));
            if nonzero_layer0_qkv && s.name == "layers.0.qkv" {
                let mut q_body = vec![1u8; rows * WIDTH as usize];
                for (k, b) in q_body.iter_mut().enumerate() {
                    *b = if k % 2 == 0 { 1u8 } else { 2u8 };
                }
                raw_writes.push((off + rows * 4, q_body));
            }
        }
        if nonzero_layer0_qkv && s.name == "layers.0.input_layernorm.weight" {
            let mut norm_ones = Vec::with_capacity(WIDTH as usize * 4);
            for _ in 0..WIDTH {
                norm_ones.extend_from_slice(&1.0_f32.to_le_bytes());
            }
            raw_writes.push((off, norm_ones));
        }
        if idx >= extra_start {
            raw_writes.push((off, extra_tensors[idx - extra_start].3.to_vec()));
        }
        tidx_buf.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
        tidx_buf.extend_from_slice(s.name.as_bytes());
        for h in [0u16, s.dtype, 0u16, s.ndim] {
            tidx_buf.extend_from_slice(&h.to_le_bytes());
        }
        for q in [s.shape0, s.shape1, 0u64, 0u64, off as u64, s.byte_len as u64] {
            tidx_buf.extend_from_slice(&q.to_le_bytes());
        }
    }

    let mut hdr = Vec::with_capacity(100);
    hdr.extend_from_slice(b"QTTS0001");
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&0u32.to_le_bytes());
    hdr.extend_from_slice(&[0u8; 16]);
    for v in [
        meta_off as u64,
        meta_bytes.len() as u64,
        vocab_off as u64,
        vocab_sec.len() as u64,
        0,
        0,
        tidx_off as u64,
        tidx_len as u64,
    ] {
        hdr.extend_from_slice(&v.to_le_bytes());
    }
    hdr.extend_from_slice(&(specs.len() as u32).to_le_bytes());
    let crc = voice_runtime::package::crc32_ieee(&hdr);

    let mut file = std::fs::File::create(qtts_path).unwrap();
    file.set_len(payload_cur as u64).unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    file.write_all(&hdr).unwrap();
    file.write_all(&crc.to_le_bytes()).unwrap();
    file.seek(SeekFrom::Start(meta_off as u64)).unwrap();
    file.write_all(&meta_bytes).unwrap();
    file.seek(SeekFrom::Start(vocab_off as u64)).unwrap();
    file.write_all(&vocab_sec).unwrap();
    file.seek(SeekFrom::Start(tidx_off as u64)).unwrap();
    file.write_all(&tidx_buf).unwrap();

    // Populate strictly positive finite scales for every RowQ8 tensor; quant bodies stay sparse zeros.
    let one_le = 1.0_f32.to_le_bytes();
    let max_rows = scale_writes.iter().map(|(_, r)| *r).max().unwrap_or(0);
    let mut ones = Vec::with_capacity(max_rows * 4);
    for _ in 0..max_rows {
        ones.extend_from_slice(&one_le);
    }
    for (off, rows) in scale_writes {
        file.seek(SeekFrom::Start(off as u64)).unwrap();
        file.write_all(&ones[..rows * 4]).unwrap();
    }
    for (off, bytes) in raw_writes {
        file.seek(SeekFrom::Start(off as u64)).unwrap();
        file.write_all(&bytes).unwrap();
    }
    file.flush().unwrap();
}

fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

#[test]
fn backbone_load_resolves_and_validates_optional_speaker_embed_tensors() {
    let base = std::env::temp_dir().join(format!("ming-spk-embed-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let spk_vec: Vec<f32> = (0..896).map(|i| (i as f32 - 448.0) * 0.001).collect();
    let spk_bytes = f32_le_bytes(&spk_vec);
    let voices = serde_json::json!([
        { "voice_id": "v_ip", "display_name": "IP", "language_tag": "zh-CN", "preview_text": "p" },
        { "voice_id": "v_spk", "display_name": "SPK", "language_tag": "zh-CN", "preview_text": "p" }
    ]);
    let cfg = serde_json::json!({
        "seed": 1234,
        "prompts": {
            "v_ip": { "prefix": [1, 2], "suffix": [3], "speaker_pad": 1 },
            "v_spk": {
                "prefix": [1, 2],
                "suffix": [3],
                "speaker_pad": 1,
                "speaker_embed": "voices.v_spk.spk_embed"
            }
        }
    });

    // 1. Valid multi-voice package with mixed IP + speaker_embed voice loads and injects accurately.
    let ok_path = base.join("ok.qtts");
    write_sparse_ming_qtts_with_config(
        &ok_path,
        44100,
        voices.clone(),
        cfg.clone(),
        &[("voices.v_spk.spk_embed", 0, &[896], &spk_bytes)],
        false,
    );
    let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        ok_path.to_str().unwrap().into(),
    ))
    .unwrap();
    let lm = Backbone::load(&pkg).unwrap();
    let seq_ip = lm.prompt_for("v_ip", "a").unwrap();
    let seq_spk = lm.prompt_for("v_spk", "a").unwrap();
    assert_eq!(seq_ip[1], [0.0f32; 896]);
    assert_eq!(&seq_spk[1][..], &spk_vec[..]);
    assert_eq!(seq_spk[0], [0.0f32; 896]);

    // 2. Missing referenced speaker_embed tensor fails closed.
    let missing_path = base.join("missing.qtts");
    write_sparse_ming_qtts_with_config(&missing_path, 44100, voices.clone(), cfg.clone(), &[], false);
    let pkg_missing = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        missing_path.to_str().unwrap().into(),
    ))
    .unwrap();
    assert!(matches!(
        Backbone::load(&pkg_missing),
        Err(TtsError::InvalidModel(_))
    ));

    // 3. Non-finite speaker_embed fails closed.
    let mut nan_vec = spk_vec.clone();
    nan_vec[42] = f32::NAN;
    let nan_bytes = f32_le_bytes(&nan_vec);
    let nan_path = base.join("nan.qtts");
    write_sparse_ming_qtts_with_config(
        &nan_path,
        44100,
        voices.clone(),
        cfg.clone(),
        &[("voices.v_spk.spk_embed", 0, &[896], &nan_bytes)],
        false,
    );
    let pkg_nan = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        nan_path.to_str().unwrap().into(),
    ))
    .unwrap();
    assert!(matches!(
        Backbone::load(&pkg_nan),
        Err(TtsError::InvalidModel(_))
    ));

    // 4. Wrong-dimension speaker_embed fails closed.
    let short_bytes = f32_le_bytes(&vec![1.0f32; 128]);
    let short_path = base.join("short.qtts");
    write_sparse_ming_qtts_with_config(
        &short_path,
        44100,
        voices.clone(),
        cfg.clone(),
        &[("voices.v_spk.spk_embed", 0, &[128], &short_bytes)],
        false,
    );
    let pkg_short = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        short_path.to_str().unwrap().into(),
    ))
    .unwrap();
    assert!(matches!(
        Backbone::load(&pkg_short),
        Err(TtsError::InvalidModel(_))
    ));

    // 5. Wrong rank/shape [2, 448] (same 896 element count) fails closed.
    let bad_shape_path = base.join("bad_shape.qtts");
    write_sparse_ming_qtts_with_config(
        &bad_shape_path,
        44100,
        voices.clone(),
        cfg.clone(),
        &[("voices.v_spk.spk_embed", 0, &[2, 448], &spk_bytes)],
        false,
    );
    let pkg_bad_shape = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        bad_shape_path.to_str().unwrap().into(),
    ))
    .unwrap();
    assert!(matches!(
        Backbone::load(&pkg_bad_shape),
        Err(TtsError::InvalidModel(_))
    ));

    // 6. All-zero speaker_embed fails closed.
    let zero_bytes = f32_le_bytes(&vec![0.0f32; 896]);
    let zero_path = base.join("zero.qtts");
    write_sparse_ming_qtts_with_config(
        &zero_path,
        44100,
        voices.clone(),
        cfg.clone(),
        &[("voices.v_spk.spk_embed", 0, &[896], &zero_bytes)],
        false,
    );
    let pkg_zero = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        zero_path.to_str().unwrap().into(),
    ))
    .unwrap();
    assert!(matches!(
        Backbone::load(&pkg_zero),
        Err(TtsError::InvalidModel(_))
    ));

    // 7. Non-F32 speaker_embed (F16=1 and BF16=2) fails closed instead of silently decoding.
    let half_nonzero = vec![0x3Cu8; 896 * 2];
    for (label, dtype) in [("f16", 1u16), ("bf16", 2u16)] {
        let p = base.join(format!("bad_{label}.qtts"));
        write_sparse_ming_qtts_with_config(
            &p,
            44100,
            voices.clone(),
            cfg.clone(),
            &[("voices.v_spk.spk_embed", dtype, &[896], &half_nonzero)],
            false,
        );
        let pkg_bad_dtype = WeightPackage::open(&voice_contract::ModelSource::FilePath(
            p.to_str().unwrap().into(),
        ))
        .unwrap();
        assert!(
            matches!(Backbone::load(&pkg_bad_dtype), Err(TtsError::InvalidModel(_))),
            "expected InvalidModel for {label} speaker_embed"
        );
    }

    // 8. Real Prefill::run per-voice prefix cache isolation (A -> B -> A -> B):
    // identical 40-token prefix IDs with distinct speaker_embeds produce distinct cached K/V
    // prefixes and warm re-entry returns bit-exact per-voice cached prefixes without pollution.
    let spk_a: Vec<f32> = (0..896).map(|i| 0.05 + (i % 7) as f32 * 0.01).collect();
    let spk_b: Vec<f32> = (0..896).map(|i| -0.08 - (i % 5) as f32 * 0.01).collect();
    let spk_a_bytes = f32_le_bytes(&spk_a);
    let spk_b_bytes = f32_le_bytes(&spk_b);
    let prefix40 = vec![0usize; prefill::PREFIX_LEN];
    let iso_voices = serde_json::json!([
        { "voice_id": "voice_a", "display_name": "A", "language_tag": "zh-CN", "preview_text": "p" },
        { "voice_id": "voice_b", "display_name": "B", "language_tag": "zh-CN", "preview_text": "p" }
    ]);
    let iso_cfg = serde_json::json!({
        "seed": 1234,
        "prompts": {
            "voice_a": {
                "prefix": prefix40,
                "suffix": [0],
                "speaker_pad": 34,
                "speaker_embed": "voices.voice_a.spk_embed"
            },
            "voice_b": {
                "prefix": prefix40,
                "suffix": [0],
                "speaker_pad": 34,
                "speaker_embed": "voices.voice_b.spk_embed"
            }
        }
    });
    let iso_dir = base.join("prefill_iso");
    std::fs::create_dir_all(&iso_dir).unwrap();
    write_full_ming_manifest(&iso_dir);
    let iso_qtts = iso_dir.join("iso.qtts");
    write_sparse_ming_qtts_with_config(
        &iso_qtts,
        44100,
        iso_voices,
        iso_cfg,
        &[
            ("voices.voice_a.spk_embed", 0, &[896], &spk_a_bytes),
            ("voices.voice_b.spk_embed", 0, &[896], &spk_b_bytes),
        ],
        true,
    );
    let iso_pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        iso_qtts.to_str().unwrap().into(),
    ))
    .unwrap();
    let iso_lm = Backbone::load(&iso_pkg).unwrap();
    let calls = Arc::new(Mutex::new(RecordedCalls::default()));
    let rec_backend = RecordingBackend {
        health: Arc::new(AccelBackendHealth::new()),
        calls: calls.clone(),
    };
    let prefill =
        prefill::Prefill::open(&rec_backend, &iso_dir, [0; 16], PerfHint::Balanced).unwrap();
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
    let cpu = PoolCpuBackend::new(&pool);
    let mut state = State::default();
    let cancel = CancelToken::new();

    assert!(!prefill.has_cached_prefix("voice_a"));
    assert!(!prefill.has_cached_prefix("voice_b"));
    let prompt_a = iso_lm.prompt_for("voice_a", "a").unwrap();
    let prompt_b = iso_lm.prompt_for("voice_b", "a").unwrap();

    // A (cold) -> B (cold) -> A (warm) -> B (warm)
    prefill
        .run("voice_a", &prompt_a, &iso_lm, &cpu, &mut state, PerfHint::Balanced, &cancel)
        .unwrap();
    assert!(prefill.has_cached_prefix("voice_a"));
    assert!(!prefill.has_cached_prefix("voice_b"));

    prefill
        .run("voice_b", &prompt_b, &iso_lm, &cpu, &mut state, PerfHint::Balanced, &cancel)
        .unwrap();
    assert!(prefill.has_cached_prefix("voice_b"));

    prefill
        .run("voice_a", &prompt_a, &iso_lm, &cpu, &mut state, PerfHint::Balanced, &cancel)
        .unwrap();
    prefill
        .run("voice_b", &prompt_b, &iso_lm, &cpu, &mut state, PerfHint::Balanced, &cancel)
        .unwrap();

    let runs = &calls.lock().unwrap().prefill0_past;
    assert_eq!(runs.len(), 4);
    assert!(runs[0].iter().any(|&v| v != 0.0));
    assert!(runs[1].iter().any(|&v| v != 0.0));
    assert_ne!(runs[0], runs[1], "voice_a and voice_b must not share prefix KV");
    assert_eq!(runs[2], runs[0], "warm voice_a must hit bit-exact voice_a prefix KV");
    assert_eq!(runs[3], runs[1], "warm voice_b must hit bit-exact voice_b prefix KV");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn backbone_load_and_stream_validate_optional_prompt_latent_anchors() {
    let base = std::env::temp_dir().join(format!("ming-prompt-anchor-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let spk_vec: Vec<f32> = (0..896).map(|i| 0.02 + (i % 9) as f32 * 0.005).collect();
    let audio_frames = 3usize;
    let audio_vec: Vec<f32> = (0..audio_frames * 896)
        .map(|i| -0.04 + (i % 13) as f32 * 0.007)
        .collect();
    let last_latent: Vec<f32> = (0..64).map(|i| 0.1 + i as f32 * 0.01).collect();

    let spk_bytes = f32_le_bytes(&spk_vec);
    let audio_bytes = f32_le_bytes(&audio_vec);
    let last_bytes = f32_le_bytes(&last_latent);

    let prefix40 = vec![0usize; prefill::PREFIX_LEN];
    let voices = serde_json::json!([
        { "voice_id": "v_ip", "display_name": "IP", "language_tag": "zh-CN", "preview_text": "p" },
        { "voice_id": "v_tts", "display_name": "TTS", "language_tag": "zh-CN", "preview_text": "p" }
    ]);
    let ok_cfg = serde_json::json!({
        "seed": 1234,
        "prompts": {
            "v_ip": { "prefix": prefix40, "suffix": [0], "speaker_pad": 34 },
            "v_tts": {
                "prefix": prefix40,
                "suffix": [0],
                "speaker_pad": 34,
                "speaker_embed": "voices.v_tts.spk_embed",
                "prompt_audio_embeds": "voices.v_tts.prompt_audio_embeds",
                "prompt_last_latent": "voices.v_tts.prompt_last_latent"
            }
        }
    });

    let ok_dir = base.join("ok");
    std::fs::create_dir_all(&ok_dir).unwrap();
    write_full_ming_manifest(&ok_dir);
    let ok_path = ok_dir.join("ok.qtts");
    write_sparse_ming_qtts_with_config(
        &ok_path,
        44100,
        voices.clone(),
        ok_cfg.clone(),
        &[
            ("voices.v_tts.spk_embed", 0, &[896], &spk_bytes),
            ("voices.v_tts.prompt_audio_embeds", 0, &[audio_frames as u64, 896], &audio_bytes),
            ("voices.v_tts.prompt_last_latent", 0, &[64], &last_bytes),
        ],
        true,
    );

    let pkg = Arc::new(
        WeightPackage::open(&voice_contract::ModelSource::FilePath(
            ok_path.to_str().unwrap().into(),
        ))
        .unwrap(),
    );
    let lm = Backbone::load(&pkg).unwrap();

    // 1. Happy path: prompt_for appends [T, 896] after suffix; initial_latent_for returns prompt_last_latent.
    let seq_ip = lm.prompt_for("v_ip", "a").unwrap();
    let seq_tts = lm.prompt_for("v_tts", "a").unwrap();
    assert_eq!(seq_tts.len(), seq_ip.len() + audio_frames);
    assert_eq!(&seq_tts[34][..], &spk_vec[..]);
    for t in 0..audio_frames {
        assert_eq!(
            &seq_tts[seq_ip.len() + t][..],
            &audio_vec[t * 896..(t + 1) * 896]
        );
    }
    assert_eq!(lm.initial_latent_for("v_ip").unwrap(), [0.0f32; 64]);
    assert_eq!(&lm.initial_latent_for("v_tts").unwrap()[..], &last_latent[..]);

    // heap_bytes accounts for speaker_embed + prompt_audio_embeds + prompt_last_latent.
    let ip_only_path = base.join("ip_only.qtts");
    write_sparse_ming_qtts_with_config(
        &ip_only_path,
        44100,
        voices.clone(),
        serde_json::json!({
            "seed": 1234,
            "prompts": {
                "v_ip": { "prefix": prefix40, "suffix": [0], "speaker_pad": 34 },
                "v_tts": { "prefix": prefix40, "suffix": [0], "speaker_pad": 34 }
            }
        }),
        &[],
        true,
    );
    let ip_only_pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        ip_only_path.to_str().unwrap().into(),
    ))
    .unwrap();
    let ip_only_lm = Backbone::load(&ip_only_pkg).unwrap();
    let expected_delta = ((896 + audio_frames * 896 + 64) * std::mem::size_of::<f32>()) as u64;
    assert_eq!(lm.heap_bytes() - ip_only_lm.heap_bytes(), expected_delta);

    // prompt_for rejects when prompt_audio_embeds pushes total length > 384.
    let fixed_ip = seq_ip.len() - 1;
    let long_text = "a".repeat(384 - fixed_ip + 1);
    assert!(lm.prompt_for("v_ip", &long_text).is_err());
    let edge_text = "a".repeat(384 - fixed_ip);
    assert!(lm.prompt_for("v_ip", &edge_text).is_ok());
    assert!(matches!(
        lm.prompt_for("v_tts", &edge_text),
        Err(TtsError::InvalidArgument(_))
    ));

    // 2. Real streaming path: TTS(anchor) -> IP -> TTS(anchor) verifies both step-0 dit_previous
    // (no fallback to zeros on warm return) and per-voice KV prefix cache isolation.
    let calls = Arc::new(Mutex::new(RecordedCalls::default()));
    let backend: Arc<dyn AccelBackend> = Arc::new(RecordingBackend {
        health: Arc::new(AccelBackendHealth::new()),
        calls: calls.clone(),
    });
    let resident = Resident::open(&pkg, backend.as_ref(), &ok_dir, PerfHint::Balanced, 1).unwrap();
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
    let cpu = PoolCpuBackend::new(&pool);
    let mut state = State::default();
    let mut wave = Fragment::new(resident.wave.clone(), PerfHint::Balanced);
    assert!(!resident.prefill.has_cached_prefix("v_tts"));
    assert!(!resident.prefill.has_cached_prefix("v_ip"));
    for (turn, (voice_id, expected_prev)) in [
        ("v_tts", last_latent.as_slice()),
        ("v_ip", &[0.0f32; 64][..]),
        ("v_tts", last_latent.as_slice()),
    ]
    .into_iter()
    .enumerate()
    {
        calls.lock().unwrap().dit_previous.clear();
        state.reset();
        wave.reset();
        let cancel = CancelToken::new();
        let mut rng = SplitMix64::new(1234);
        let mut stats = PieceStats::default();
        let mut stop_after_first = 0usize;
        let cancel_after = cancel.clone();
        let _ = resident.generate_streaming_with_stats(
            &lm,
            &cpu,
            &mut state,
            &mut wave,
            voice_id,
            "a",
            &mut rng,
            PerfHint::Balanced,
            PerfHint::Eco,
            false,
            &cancel,
            &mut stats,
            &mut || {
                stop_after_first += 1;
                cancel_after.cancel();
            },
            &mut |_| Ok(()),
        );
        assert_eq!(stop_after_first, 1);
        let prevs = &calls.lock().unwrap().dit_previous;
        assert_eq!(prevs.len(), 1);
        assert_eq!(
            &prevs[0][..],
            expected_prev,
            "unexpected step-0 previous on turn {turn} ({voice_id})"
        );
    }
    assert!(resident.prefill.has_cached_prefix("v_tts"));
    assert!(resident.prefill.has_cached_prefix("v_ip"));
    let pasts = &calls.lock().unwrap().prefill0_past;
    assert_eq!(pasts.len(), 3);
    assert!(pasts[0].iter().any(|&v| v != 0.0));
    assert_ne!(
        pasts[0], pasts[1],
        "v_tts and v_ip must not share prefix KV cache"
    );
    assert_eq!(
        pasts[2], pasts[0],
        "TTS -> IP -> TTS warm return must reuse bit-exact v_tts prefix KV"
    );

    // 3. Fail-closed negative cases: null, unpaired, missing speaker_embed, bad dtype, bad shape, T=0, T>64, NaN, zero.
    let single_voice = serde_json::json!([
        { "voice_id": "v_tts", "display_name": "TTS", "language_tag": "zh-CN", "preview_text": "p" }
    ]);
    let bad_configs: Vec<(&str, serde_json::Value)> = vec![
        (
            "null_audio",
            serde_json::json!({
                "seed": 1234,
                "prompts": { "v_tts": {
                    "prefix": [1, 2], "suffix": [3], "speaker_pad": 1,
                    "speaker_embed": "voices.v_tts.spk_embed",
                    "prompt_audio_embeds": null,
                    "prompt_last_latent": "voices.v_tts.prompt_last_latent"
                }}
            }),
        ),
        (
            "null_last",
            serde_json::json!({
                "seed": 1234,
                "prompts": { "v_tts": {
                    "prefix": [1, 2], "suffix": [3], "speaker_pad": 1,
                    "speaker_embed": "voices.v_tts.spk_embed",
                    "prompt_audio_embeds": "voices.v_tts.prompt_audio_embeds",
                    "prompt_last_latent": null
                }}
            }),
        ),
        (
            "unpaired_audio_only",
            serde_json::json!({
                "seed": 1234,
                "prompts": { "v_tts": {
                    "prefix": [1, 2], "suffix": [3], "speaker_pad": 1,
                    "speaker_embed": "voices.v_tts.spk_embed",
                    "prompt_audio_embeds": "voices.v_tts.prompt_audio_embeds"
                }}
            }),
        ),
        (
            "unpaired_last_only",
            serde_json::json!({
                "seed": 1234,
                "prompts": { "v_tts": {
                    "prefix": [1, 2], "suffix": [3], "speaker_pad": 1,
                    "speaker_embed": "voices.v_tts.spk_embed",
                    "prompt_last_latent": "voices.v_tts.prompt_last_latent"
                }}
            }),
        ),
        (
            "missing_spk_embed",
            serde_json::json!({
                "seed": 1234,
                "prompts": { "v_tts": {
                    "prefix": [1, 2], "suffix": [3], "speaker_pad": 1,
                    "prompt_audio_embeds": "voices.v_tts.prompt_audio_embeds",
                    "prompt_last_latent": "voices.v_tts.prompt_last_latent"
                }}
            }),
        ),
        (
            "empty_audio_name",
            serde_json::json!({
                "seed": 1234,
                "prompts": { "v_tts": {
                    "prefix": [1, 2], "suffix": [3], "speaker_pad": 1,
                    "speaker_embed": "voices.v_tts.spk_embed",
                    "prompt_audio_embeds": "",
                    "prompt_last_latent": "voices.v_tts.prompt_last_latent"
                }}
            }),
        ),
        (
            "empty_last_name",
            serde_json::json!({
                "seed": 1234,
                "prompts": { "v_tts": {
                    "prefix": [1, 2], "suffix": [3], "speaker_pad": 1,
                    "speaker_embed": "voices.v_tts.spk_embed",
                    "prompt_audio_embeds": "voices.v_tts.prompt_audio_embeds",
                    "prompt_last_latent": ""
                }}
            }),
        ),
        (
            "prompt_budget_exhausted_at_load",
            serde_json::json!({
                "seed": 1234,
                "prompts": { "v_tts": {
                    "prefix": vec![1usize; 380], "suffix": [3], "speaker_pad": 1,
                    "speaker_embed": "voices.v_tts.spk_embed",
                    "prompt_audio_embeds": "voices.v_tts.prompt_audio_embeds",
                    "prompt_last_latent": "voices.v_tts.prompt_last_latent"
                }}
            }),
        ),
    ];
    for (label, bad_cfg) in bad_configs {
        let p = base.join(format!("bad_cfg_{label}.qtts"));
        write_sparse_ming_qtts_with_config(
            &p,
            44100,
            single_voice.clone(),
            bad_cfg,
            &[
                ("voices.v_tts.spk_embed", 0, &[896], &spk_bytes),
                ("voices.v_tts.prompt_audio_embeds", 0, &[audio_frames as u64, 896], &audio_bytes),
                ("voices.v_tts.prompt_last_latent", 0, &[64], &last_bytes),
            ],
            false,
        );
        let res = WeightPackage::open(&voice_contract::ModelSource::FilePath(
            p.to_str().unwrap().into(),
        ))
        .and_then(|bad_pkg| Backbone::load(&bad_pkg).map(|_| ()));
        assert!(
            matches!(res, Err(TtsError::InvalidModel(_))),
            "expected InvalidModel for {label}"
        );
    }

    let valid_single_cfg = serde_json::json!({
        "seed": 1234,
        "prompts": { "v_tts": {
            "prefix": [1, 2], "suffix": [3], "speaker_pad": 1,
            "speaker_embed": "voices.v_tts.spk_embed",
            "prompt_audio_embeds": "voices.v_tts.prompt_audio_embeds",
            "prompt_last_latent": "voices.v_tts.prompt_last_latent"
        }}
    });
    let zero_audio = f32_le_bytes(&vec![0.0f32; audio_frames * 896]);
    let zero_last = f32_le_bytes(&vec![0.0f32; 64]);
    let mut nan_audio = audio_vec.clone();
    nan_audio[5] = f32::NAN;
    let nan_audio_bytes = f32_le_bytes(&nan_audio);
    let over_frames = super::backbone::MAX_PROMPT_AUDIO_FRAMES + 1;
    let over_audio_bytes = f32_le_bytes(&vec![0.1f32; over_frames * 896]);
    let f16_audio = vec![0x3Cu8; audio_frames * 896 * 2];
    let f16_last = vec![0x3Cu8; 64 * 2];
    let empty_bytes: Vec<u8> = Vec::new();

    type TensorSpec<'a> = (&'a str, u16, Vec<u64>, &'a [u8]);
    let bad_tensors: Vec<(&str, Vec<TensorSpec<'_>>)> = vec![
        (
            "audio_zero_frames",
            vec![
                ("voices.v_tts.spk_embed", 0, vec![896], &spk_bytes),
                ("voices.v_tts.prompt_audio_embeds", 0, vec![0, 896], &empty_bytes),
                ("voices.v_tts.prompt_last_latent", 0, vec![64], &last_bytes),
            ],
        ),
        (
            "audio_f16",
            vec![
                ("voices.v_tts.spk_embed", 0, vec![896], &spk_bytes),
                ("voices.v_tts.prompt_audio_embeds", 1, vec![audio_frames as u64, 896], &f16_audio),
                ("voices.v_tts.prompt_last_latent", 0, vec![64], &last_bytes),
            ],
        ),
        (
            "audio_zero",
            vec![
                ("voices.v_tts.spk_embed", 0, vec![896], &spk_bytes),
                ("voices.v_tts.prompt_audio_embeds", 0, vec![audio_frames as u64, 896], &zero_audio),
                ("voices.v_tts.prompt_last_latent", 0, vec![64], &last_bytes),
            ],
        ),
        (
            "audio_nan",
            vec![
                ("voices.v_tts.spk_embed", 0, vec![896], &spk_bytes),
                ("voices.v_tts.prompt_audio_embeds", 0, vec![audio_frames as u64, 896], &nan_audio_bytes),
                ("voices.v_tts.prompt_last_latent", 0, vec![64], &last_bytes),
            ],
        ),
        (
            "audio_too_many_frames",
            vec![
                ("voices.v_tts.spk_embed", 0, vec![896], &spk_bytes),
                ("voices.v_tts.prompt_audio_embeds", 0, vec![over_frames as u64, 896], &over_audio_bytes),
                ("voices.v_tts.prompt_last_latent", 0, vec![64], &last_bytes),
            ],
        ),
        (
            "audio_wrong_rank",
            vec![
                ("voices.v_tts.spk_embed", 0, vec![896], &spk_bytes),
                ("voices.v_tts.prompt_audio_embeds", 0, vec![(audio_frames * 896) as u64], &audio_bytes),
                ("voices.v_tts.prompt_last_latent", 0, vec![64], &last_bytes),
            ],
        ),
        (
            "last_zero",
            vec![
                ("voices.v_tts.spk_embed", 0, vec![896], &spk_bytes),
                ("voices.v_tts.prompt_audio_embeds", 0, vec![audio_frames as u64, 896], &audio_bytes),
                ("voices.v_tts.prompt_last_latent", 0, vec![64], &zero_last),
            ],
        ),
        (
            "last_f16",
            vec![
                ("voices.v_tts.spk_embed", 0, vec![896], &spk_bytes),
                ("voices.v_tts.prompt_audio_embeds", 0, vec![audio_frames as u64, 896], &audio_bytes),
                ("voices.v_tts.prompt_last_latent", 1, vec![64], &f16_last),
            ],
        ),
    ];
    for (label, extra) in bad_tensors {
        let p = base.join(format!("bad_tensor_{label}.qtts"));
        let refs: Vec<(&str, u16, &[u64], &[u8])> = extra
            .iter()
            .map(|(n, dt, sh, b)| (*n, *dt, sh.as_slice(), *b))
            .collect();
        write_sparse_ming_qtts_with_config(
            &p,
            44100,
            single_voice.clone(),
            valid_single_cfg.clone(),
            &refs,
            false,
        );
        let res = WeightPackage::open(&voice_contract::ModelSource::FilePath(
            p.to_str().unwrap().into(),
        ))
        .and_then(|bad_pkg| Backbone::load(&bad_pkg).map(|_| ()));
        assert!(
            matches!(res, Err(TtsError::InvalidModel(_))),
            "expected InvalidModel for {label}"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn load_with_backend_reports_generic_target_and_supports_park_activate() {
    let base = std::env::temp_dir().join(format!("ming-load-backend-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    write_full_ming_manifest(&base);
    let qtts_path = base.join("ming_full.qtts");
    write_sparse_ming_qtts(
        &qtts_path,
        44100,
        serde_json::json!([
            { "voice_id": "v1", "display_name": "V1", "language_tag": "zh", "preview_text": "p" }
        ]),
    );
    let pkg = Arc::new(
        WeightPackage::open(&voice_contract::ModelSource::FilePath(
            qtts_path.to_str().unwrap().into(),
        ))
        .unwrap(),
    );

    let mut profile = DeviceProfile::probe();
    profile.npu.auth_policy = voice_hal::AccelAuthPolicy::AllowSelfProbe {
        vendor: "mock",
    };

    for (mode, expected_rate) in [
        (OutputMode::Contract, voice_contract::AUDIO_SAMPLE_RATE),
        (OutputMode::Native, 44100),
    ] {
        let backend = Arc::new(TaggedMockBackend {
            target_tag: "mock:npu",
            health: Arc::new(AccelBackendHealth::new()),
            opened: Mutex::default(),
        });
        let pipeline = MingPipeline::load_with_backend(
            Arc::clone(&pkg),
            backend.clone(),
            base.clone(),
            profile.clone(),
            Arc::new(AtomicU8::new(0)),
            PerfHint::Balanced,
            mode,
        )
        .expect("load_with_backend should succeed with mock AccelBackend");

        assert_eq!(pipeline.model_id(), "ming_sparse_test");
        assert_eq!(pipeline.arch(), "ming_dense");
        assert_eq!(pipeline.flow_steps(), DEFAULT_FLOW_STEPS);
        assert_eq!(pipeline.output_sample_rate(), expected_rate);
        assert_eq!(pipeline.residency(), ResidencyState::Active);
        assert!(pipeline.is_htp_active());
        assert_eq!(backend.opened.lock().unwrap().len(), 20);

        let info = pipeline.execution_info().expect("execution_info present");
        assert_eq!(info.execution_profile, "HybridAccel(mock:npu)");
        assert_eq!(info.loc_dit_backend, "mock-npu");

        pipeline.park_npu().expect("park_npu succeeds");
        assert_eq!(pipeline.residency(), ResidencyState::Parked);
        assert!(!pipeline.is_htp_active());
        let parked_info = pipeline.execution_info().expect("parked execution_info");
        assert_eq!(parked_info.execution_profile, "CpuOnly");
        assert_eq!(parked_info.loc_dit_backend, "cpu");

        pipeline.activate_npu().expect("activate_npu succeeds");
        assert_eq!(pipeline.residency(), ResidencyState::Active);
        assert!(pipeline.is_htp_active());
        let reactivated_info = pipeline
            .execution_info()
            .expect("reactivated execution_info");
        assert_eq!(reactivated_info.execution_profile, "HybridAccel(mock:npu)");
        assert_eq!(reactivated_info.loc_dit_backend, "mock-npu");
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn load_with_backend_rejects_invalid_package_metadata() {
    let base = std::env::temp_dir().join(format!("ming-invalid-meta-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    write_full_ming_manifest(&base);

    let cases = [
        ("empty_voices.qtts", 44100, serde_json::json!([])),
        (
            "bad_rate.qtts",
            24000,
            serde_json::json!([
                { "voice_id": "v1", "display_name": "V1", "language_tag": "zh", "preview_text": "p" }
            ]),
        ),
        (
            "empty_voice_id.qtts",
            44100,
            serde_json::json!([
                { "voice_id": "", "display_name": "V1", "language_tag": "zh", "preview_text": "p" }
            ]),
        ),
    ];

    for (name, rate, voices) in cases {
        let qtts_path = base.join(name);
        write_sparse_ming_qtts(&qtts_path, rate, voices);
        let pkg = Arc::new(
            WeightPackage::open(&voice_contract::ModelSource::FilePath(
                qtts_path.to_str().unwrap().into(),
            ))
            .unwrap(),
        );
        let backend = Arc::new(TaggedMockBackend {
            target_tag: "mock:npu",
            health: Arc::new(AccelBackendHealth::new()),
            opened: Mutex::default(),
        });
        let err = MingPipeline::load_with_backend(
            pkg,
            backend.clone(),
            base.clone(),
            DeviceProfile::probe(),
            Arc::new(AtomicU8::new(0)),
            PerfHint::Balanced,
            OutputMode::Contract,
        );
        assert!(
            matches!(err, Err(TtsError::InvalidModel(_))),
            "case {name} must return InvalidModel"
        );
        assert!(
            backend.opened.lock().unwrap().is_empty(),
            "case {name} must fail before opening subgraphs"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn load_with_backend_and_flow_steps_accepts_six_and_rejects_out_of_range() {
    let base = std::env::temp_dir().join(format!("ming-flow-steps-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    write_full_ming_manifest(&base);
    let qtts_path = base.join("ming_flow.qtts");
    write_sparse_ming_qtts(
        &qtts_path,
        44100,
        serde_json::json!([
            { "voice_id": "v1", "display_name": "V1", "language_tag": "zh", "preview_text": "p" }
        ]),
    );
    let pkg = Arc::new(
        WeightPackage::open(&voice_contract::ModelSource::FilePath(
            qtts_path.to_str().unwrap().into(),
        ))
        .unwrap(),
    );

    let mut profile = DeviceProfile::probe();
    profile.npu.auth_policy = voice_hal::AccelAuthPolicy::AllowSelfProbe { vendor: "mock" };

    for invalid in [0, MAX_FLOW_STEPS + 1] {
        let backend = Arc::new(TaggedMockBackend {
            target_tag: "mock:npu",
            health: Arc::new(AccelBackendHealth::new()),
            opened: Mutex::default(),
        });
        let err = MingPipeline::load_with_backend_and_flow_steps(
            Arc::clone(&pkg),
            backend.clone(),
            base.clone(),
            profile.clone(),
            Arc::new(AtomicU8::new(0)),
            PerfHint::Balanced,
            OutputMode::Contract,
            invalid,
        );
        assert!(
            matches!(err, Err(TtsError::InvalidArgument(_))),
            "flow_steps={invalid} must return InvalidArgument"
        );
        assert!(
            backend.opened.lock().unwrap().is_empty(),
            "flow_steps={invalid} must fail before opening subgraphs"
        );
    }

    let backend = Arc::new(TaggedMockBackend {
        target_tag: "mock:npu",
        health: Arc::new(AccelBackendHealth::new()),
        opened: Mutex::default(),
    });
    let pipeline = MingPipeline::load_with_backend_and_flow_steps(
        pkg,
        backend,
        base.clone(),
        profile,
        Arc::new(AtomicU8::new(0)),
        PerfHint::Balanced,
        OutputMode::Native,
        6,
    )
    .expect("load_with_backend_and_flow_steps(6) should succeed");
    assert_eq!(pipeline.flow_steps(), 6);
    pipeline.park_npu().expect("park_npu succeeds");
    pipeline.activate_npu().expect("activate_npu succeeds");
    assert_eq!(pipeline.flow_steps(), 6);
    assert_eq!(
        pipeline
            .resident
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .step
            .flow_steps(),
        6
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn reclaimable_cpu_lm_matrix_filters_strictly_to_layer_q8row() {
    use voice_hal::QuantDType;

    for key in ["qkv", "out", "gate_up", "down"] {
        let name = format!("layers.0.{key}");
        assert!(is_reclaimable_cpu_lm_matrix(&name, QuantDType::Q8Row));
        let last = format!("layers.23.{key}");
        assert!(is_reclaimable_cpu_lm_matrix(&last, QuantDType::Q8Row));

        for other_dtype in [
            QuantDType::F32,
            QuantDType::F16,
            QuantDType::Bf16,
            QuantDType::Q8_0G32,
            QuantDType::Q4_0G32,
        ] {
            assert!(!is_reclaimable_cpu_lm_matrix(&name, other_dtype));
        }
    }

    assert!(!is_reclaimable_cpu_lm_matrix(
        "layers.0.input_layernorm.weight",
        QuantDType::F32
    ));
    assert!(!is_reclaimable_cpu_lm_matrix(
        "layers.0.post_attention_layernorm.weight",
        QuantDType::F32
    ));
    assert!(!is_reclaimable_cpu_lm_matrix(
        "layers.0.bias",
        QuantDType::F32
    ));
    assert!(!is_reclaimable_cpu_lm_matrix(
        "model.embed_tokens.weight",
        QuantDType::Q8Row
    ));
    assert!(!is_reclaimable_cpu_lm_matrix(
        "stop_head.weight",
        QuantDType::Q8Row
    ));
}

#[test]
fn piece_stats_merge_preserves_used_cpu_tail() {
    let mut base = PieceStats::default();
    let other_clean = PieceStats::default();
    base.merge(&other_clean);
    assert!(!base.used_cpu_tail);

    let other_tail = PieceStats {
        used_cpu_tail: true,
        ..Default::default()
    };
    base.merge(&other_tail);
    assert!(base.used_cpu_tail);

    base.merge(&other_clean);
    assert!(base.used_cpu_tail);
}

#[test]
fn reclaim_cpu_lm_matrices_advises_only_layer_q8row_and_keeps_data_readable() {
    let base = std::env::temp_dir().join(format!("ming-reclaim-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let qtts_path = base.join("reclaim.qtts");

    let meta = serde_json::json!({
        "model_arch": "ming_dense",
        "model_id": "reclaim_test",
        "preset": "ming_dense",
        "sample_rate": 44100,
        "frame_rate_hz": 12.5,
        "voices": [{ "voice_id": "v", "display_name": "V", "language_tag": "zh", "preview_text": "p" }]
    });
    let meta_bytes = meta.to_string().into_bytes();
    let align = |n: usize| (n + 63) & !63;
    let tensor_len = 64usize * 1024;
    let specs: [(&str, u16, u8); 7] = [
        ("layers.0.qkv", voice_hal::QuantDType::Q8Row as u16, 0x11),
        ("layers.0.out", voice_hal::QuantDType::Q8Row as u16, 0x22),
        ("layers.0.gate_up", voice_hal::QuantDType::Q8Row as u16, 0x33),
        ("layers.0.down", voice_hal::QuantDType::Q8Row as u16, 0x44),
        ("layers.0.input_layernorm.weight", voice_hal::QuantDType::F32 as u16, 0x55),
        ("model.embed_tokens.weight", voice_hal::QuantDType::Q8Row as u16, 0x66),
        ("stop_head.weight", voice_hal::QuantDType::Q8Row as u16, 0x77),
    ];
    let meta_off = 128usize;
    let tidx_off = align(meta_off + meta_bytes.len());
    let tidx_len: usize = specs.iter().map(|(n, _, _)| 4 + n.len() + 56).sum();
    let mut cur_off = align(tidx_off + tidx_len);
    let mut offsets = Vec::with_capacity(specs.len());
    for _ in &specs {
        offsets.push(cur_off);
        cur_off = align(cur_off + tensor_len);
    }

    let mut buf = vec![0u8; cur_off];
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
    hdr.extend_from_slice(&(specs.len() as u32).to_le_bytes());
    let crc = voice_runtime::package::crc32_ieee(&hdr);
    buf[..100].copy_from_slice(&hdr);
    buf[100..104].copy_from_slice(&crc.to_le_bytes());
    buf[meta_off..meta_off + meta_bytes.len()].copy_from_slice(&meta_bytes);

    let mut tidx_cur = tidx_off;
    for ((name, dtype, fill), &off) in specs.iter().zip(offsets.iter()) {
        buf[tidx_cur..tidx_cur + 4].copy_from_slice(&(name.len() as u32).to_le_bytes());
        tidx_cur += 4;
        buf[tidx_cur..tidx_cur + name.len()].copy_from_slice(name.as_bytes());
        tidx_cur += name.len();
        let (ndim, shape0, shape1) = if *dtype == voice_hal::QuantDType::Q8Row as u16 {
            // 64 rows * (1020 cols + 4-byte f32 scale) == 65536 bytes.
            (2u16, 64u64, 1020u64)
        } else {
            (1u16, (tensor_len / 4) as u64, 0u64)
        };
        for h in [1u16, *dtype, 0u16, ndim] {
            buf[tidx_cur..tidx_cur + 2].copy_from_slice(&h.to_le_bytes());
            tidx_cur += 2;
        }
        for q in [shape0, shape1, 0, 0, off as u64, tensor_len as u64] {
            buf[tidx_cur..tidx_cur + 8].copy_from_slice(&q.to_le_bytes());
            tidx_cur += 8;
        }
        buf[off..off + tensor_len].fill(*fill);
    }
    std::fs::write(&qtts_path, &buf).unwrap();

    let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        qtts_path.to_str().unwrap().into(),
    ))
    .unwrap();
    let selected: Vec<&str> = pkg
        .tensors()
        .iter()
        .filter(|t| is_reclaimable_cpu_lm_matrix(&t.name, t.dtype))
        .map(|t| t.name.as_str())
        .collect();
    let expected_selected = [
        "layers.0.qkv",
        "layers.0.out",
        "layers.0.gate_up",
        "layers.0.down",
    ];
    assert_eq!(selected, expected_selected);
    let expected_advised = expected_selected
        .iter()
        .fold(0usize, |acc, name| acc.saturating_add(pkg.advise_dontneed_tensor(name)));
    let advised = reclaim_cpu_lm_matrices(&pkg);
    #[cfg(unix)]
    {
        assert!(advised > 0, "expected non-zero advised bytes for Q8Row layer matrices");
        assert_eq!(advised, expected_advised);
        assert!(
            advised <= 4 * tensor_len,
            "advised {advised} exceeded the 4 Q8Row layer matrices ({})",
            4 * tensor_len
        );
    }
    #[cfg(not(unix))]
    {
        assert_eq!(expected_advised, 0);
        assert_eq!(advised, 0);
    }

    for (name, _, fill) in specs {
        let (_, bytes) = pkg.tensor_bytes(name).expect("tensor readable after reclaim");
        assert_eq!(bytes.len(), tensor_len);
        assert!(bytes.iter().all(|&b| b == fill));
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn generate_streaming_with_stats_tracks_used_cpu_tail() {
    let base = std::env::temp_dir().join(format!("ming-cpu-tail-flag-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    write_full_ming_manifest(&base);
    let qtts_path = base.join("ming.qtts");
    write_minimal_ming_qtts(&qtts_path);
    let pkg = WeightPackage::open(&voice_contract::ModelSource::FilePath(
        qtts_path.to_str().unwrap().into(),
    ))
    .unwrap();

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
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
    let cpu = PoolCpuBackend::new(&pool);
    let cancel = CancelToken::new();

    let run_case = |text: &str, cap: usize| -> (PieceStats, RecordedCalls) {
        let calls = Arc::new(Mutex::new(RecordedCalls::default()));
        let backend = RecordingBackend {
            health: Arc::new(AccelBackendHealth::new()),
            calls: calls.clone(),
        };
        let step = AcousticStep::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        let prefill =
            prefill::Prefill::open(&backend, &base, [0; 16], PerfHint::Balanced).unwrap();
        prefill.seed_prefix_for_test("v", vec![0.0; 6 * 16 * prefill::PREFIX_LEN * 64]);
        let decode =
            decode::Decode::open_with_capacity(&backend, &base, [0; 16], PerfHint::Eco, cap)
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
                &cancel,
                &mut stats,
                &mut || {},
                &mut |_| Ok(()),
            )
            .unwrap();
        let recorded = std::mem::take(&mut *calls.lock().unwrap());
        (stats, recorded)
    };

    let prefill_max = prefill::PREFIX_LEN + prefill::WINDOW_LEN;
    let short_len = lm.prompt_for("v", "hi").unwrap().len();
    assert!(short_len <= prefill_max);

    // 1. Normal short prompt within prefill window and decode capacity: pure NPU LM.
    let (short_stats, short_calls) = run_case("hi", decode::CAPACITY);
    assert!(short_stats.used_npu_lm);
    assert!(!short_stats.used_cpu_tail);
    assert_eq!(short_calls.prefill_ids.len(), 6);
    assert!(!short_calls.dec_calls.is_empty());

    // 2. Long prompt exceeding 168-token prefill window triggers CPU prefill tail.
    let long_text = "a".repeat(134);
    assert_eq!(lm.prompt_for("v", &long_text).unwrap().len(), 175);
    let (tail_stats, _) = run_case(&long_text, decode::CAPACITY);
    assert!(tail_stats.used_npu_lm);
    assert!(tail_stats.used_cpu_tail);

    // 3. Short prompt fully handled by NPU prefill (<= 168) that exceeds decode capacity
    //    independently verifies the `prompt_len > cap` initial-CPU-decode branch.
    let (over_prompt_stats, over_prompt_calls) = run_case("hi", short_len - 1);
    assert!(over_prompt_stats.used_npu_lm);
    assert!(over_prompt_stats.used_cpu_tail);
    assert_eq!(over_prompt_calls.prefill_ids.len(), 6);
    assert!(over_prompt_calls.dec_calls.is_empty());

    // 4. Short prompt within capacity that overflows capacity during autoregressive decode.
    let (overflow_stats, overflow_calls) = run_case("hi", short_len + 1);
    assert!(overflow_stats.used_npu_lm);
    assert!(overflow_stats.used_cpu_tail);
    assert!(!overflow_calls.dec_calls.is_empty());

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn ming_stream_observation_records_accel_or_cpu_fallback_accurately() {
    let mut out = [0.0; 128];

    // Healthy NPU LM run -> (Accel, false).
    let healthy = PieceStats {
        used_npu_lm: true,
        ..Default::default()
    };
    let obs_healthy = observation::Observation::default();
    let (used_accel, fallback) = obs_healthy
        .update(|s| finalize_stream_lm_observation(s, &healthy, false, false));
    assert!(used_accel);
    assert!(!fallback);
    assert_eq!(obs_healthy.encode(&mut out), 36 + observation::Op::ALL.len() * 10);
    assert_eq!(out[34], observation::StreamLmBackend::Accel as u8 as f64);
    assert_eq!(out[35], 0.0);

    // Design-intended CPU tail (prompt > cap, no fault fallback) stays (Accel, false).
    let normal_tail = PieceStats {
        used_npu_lm: true,
        used_cpu_tail: true,
        ..Default::default()
    };
    let obs_tail = observation::Observation::default();
    let (used_accel, fallback) = obs_tail
        .update(|s| finalize_stream_lm_observation(s, &normal_tail, false, false));
    assert!(used_accel);
    assert!(!fallback);
    assert_eq!(obs_tail.encode(&mut out), 36 + observation::Op::ALL.len() * 10);
    assert_eq!(out[34], observation::StreamLmBackend::Accel as u8 as f64);
    assert_eq!(out[35], 0.0);

    // Forced CPU LM -> (Cpu, false).
    let obs_forced_cpu = observation::Observation::default();
    let (used_accel, fallback) = obs_forced_cpu
        .update(|s| finalize_stream_lm_observation(s, &healthy, true, false));
    assert!(!used_accel);
    assert!(!fallback);
    assert_eq!(obs_forced_cpu.encode(&mut out), 36 + observation::Op::ALL.len() * 10);
    assert_eq!(out[34], observation::StreamLmBackend::Cpu as u8 as f64);
    assert_eq!(out[35], 0.0);

    // Pure-CPU run without force_cpu_lm or fault fallback -> (Cpu, false).
    let pure_cpu = PieceStats::default();
    let obs_pure_cpu = observation::Observation::default();
    let (used_accel, fallback) = obs_pure_cpu
        .update(|s| finalize_stream_lm_observation(s, &pure_cpu, false, false));
    assert!(!used_accel);
    assert!(!fallback);
    assert_eq!(obs_pure_cpu.encode(&mut out), 36 + observation::Op::ALL.len() * 10);
    assert_eq!(out[34], observation::StreamLmBackend::Cpu as u8 as f64);
    assert_eq!(out[35], 0.0);

    // Error-path merge preserves fallback state and pure-CPU defaults before finalize.
    let mut err_total_fb = PieceStats::default();
    err_total_fb.merge(&PieceStats {
        used_npu_lm: true,
        fallback_triggered: true,
        ..Default::default()
    });
    let obs_err_fb = observation::Observation::default();
    let (used_accel, fallback) = obs_err_fb
        .update(|s| finalize_stream_lm_observation(s, &err_total_fb, false, false));
    assert!(!used_accel);
    assert!(fallback);
    assert_eq!(obs_err_fb.encode(&mut out), 36 + observation::Op::ALL.len() * 10);
    assert_eq!(out[34], observation::StreamLmBackend::Cpu as u8 as f64);
    assert_eq!(out[35], 1.0);

    let mut err_total_cpu = PieceStats::default();
    err_total_cpu.merge(&PieceStats::default());
    let obs_err_cpu = observation::Observation::default();
    let (used_accel, fallback) = obs_err_cpu
        .update(|s| finalize_stream_lm_observation(s, &err_total_cpu, false, false));
    assert!(!used_accel);
    assert!(!fallback);
    assert_eq!(obs_err_cpu.encode(&mut out), 36 + observation::Op::ALL.len() * 10);
    assert_eq!(out[34], observation::StreamLmBackend::Cpu as u8 as f64);
    assert_eq!(out[35], 0.0);

    // LM fault fallback (both mid-stream fallback_triggered and poisoned health) -> (Cpu, true).
    for (stats, poisoned) in [
        (
            PieceStats {
                used_npu_lm: true,
                fallback_triggered: true,
                ..Default::default()
            },
            true,
        ),
        (
            PieceStats {
                used_npu_lm: false,
                fallback_triggered: true,
                ..Default::default()
            },
            false,
        ),
        (
            PieceStats {
                used_npu_lm: true,
                fallback_triggered: false,
                ..Default::default()
            },
            true,
        ),
    ] {
        let obs_fb = observation::Observation::default();
        let (used_accel, fallback) = obs_fb
            .update(|s| finalize_stream_lm_observation(s, &stats, false, poisoned));
        assert!(!used_accel);
        assert!(fallback);
        assert_eq!(obs_fb.encode(&mut out), 36 + observation::Op::ALL.len() * 10);
        assert_eq!(out[34], observation::StreamLmBackend::Cpu as u8 as f64);
        assert_eq!(out[35], 1.0);
    }
}

#[test]
fn ming_stream_boundary_wires_bypass_for_short_and_self_check_and_leveling_for_multi_chunk() {
    let (short_pieces, short_boundary) = plan_ming_stream_boundary("你好。", 44_100, 1.0, false);
    assert_eq!(short_pieces.len(), 1);
    assert_eq!(short_boundary.loudness_mode(), LoudnessMode::Bypass);

    let (_, check_boundary) =
        plan_ming_stream_boundary(voice_models::PUBLIC_SELF_CHECK_TEXT, 44_100, 1.0, true);
    assert_eq!(check_boundary.loudness_mode(), LoudnessMode::Bypass);

    let long_text = "夜风吹过寂静的青石长街，远处灯火在薄雾里微微晃动。他推开半掩的木门，听见院子里落叶沙沙作响。";
    let (book_pieces, book_boundary) = plan_ming_stream_boundary(long_text, 44_100, 1.0, false);
    assert!(book_pieces.len() > 1, "expected multi-chunk plan, got {}", book_pieces.len());
    assert_eq!(book_boundary.loudness_mode(), LoudnessMode::AudiobookBounded);
}
