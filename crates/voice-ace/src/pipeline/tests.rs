use super::*;
use std::{
    cell::Cell,
    sync::{atomic::Ordering, mpsc, Condvar},
    time::Duration,
};
use crate::audio::{
    StreamingLatentDecoder, ACE_CHANNELS, ACE_SAMPLE_RATE, ACE_SAMPLES_PER_LATENT, ACE_STFT_BINS,
    ACE_STFT_STEPS, DECODER_CHUNK_FRAMES, DECODER_SPEC_FLOATS,
};
use crate::config::{DIT_HIDDEN_DIM, LATENT_DIM, LM_VOCAB, LM_WIDTH, TEXT_DIM};
use crate::dspark::DSPARK_BLOCK_SIZE;
use crate::frontend::SongPrompt;
use crate::music::SampleParams;
use crate::{perf_hint_from_env, ExpectedRecurrent, Flash};
use voice_hal::plugin_abi::{AccelInfo, AccelRunParams, TensorIn, TensorOut};
use voice_runtime::{AccelBackendHealth, AccelTarget, CompiledSubgraph, PerfHint, ResidencyState};

const ZERO_SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";
struct MockSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo }
impl CompiledSubgraph for MockSg {
    fn subgraph_id(&self) -> &str { &self.id }
    fn backend_name(&self) -> &str { "mock" }
    fn info(&self) -> &AccelInfo { &self.info }
    fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
    fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
        for o in outs {
            o.data.fill(0.0);
            if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
        }
        Ok(())
    }
}
struct MockBe { health: Arc<AccelBackendHealth>, opened: Arc<Mutex<Vec<String>>> }
impl AccelBackend for MockBe {
    fn backend_id(&self) -> &str { "qnn" }
    fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
    fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
    fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
        Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
    }
    fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
        self.opened.lock().unwrap().push(id.to_string());
        let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
        Ok(Arc::new(MockSg { id: id.to_string(), health: self.health.clone(), info }))
    }
}
struct MockDec(Arc<std::sync::atomic::AtomicUsize>);
impl LatentDecoder for MockDec {
    fn decode_128(&self, lat: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
        assert_eq!((lat.len(), out.len()), (DECODER_CHUNK_FRAMES * LATENT_DIM, DECODER_SPEC_FLOATS));
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        out.fill(0.0);
        let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
        for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
        Ok(())
    }
}

fn write_flow_audits(dir: &Path, frames: usize, dit_seq: usize, suffix: &str) {
    let put = |id: &str, body: String| std::fs::write(dir.join(format!("{id}{suffix}.audit.json")), body).unwrap();
    put("front_cond", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{},128]}},"outputs":{{"y":[{frames},{DIT_HIDDEN_DIM}]}}}}"#, frames * 37));
    put("front_step", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{},128]}},"outputs":{{"y":[{},{DIT_HIDDEN_DIM}]}}}}"#, frames + 2, frames + 1));
    for id in ["dit0", "dit1", "dit2"] {
        put(id, format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{dit_seq},{DIT_HIDDEN_DIM}],"valid_mask":[{dit_seq},1]}},"outputs":{{"y":[{dit_seq},{DIT_HIDDEN_DIM}]}}}}"#));
    }
    put("tail", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{dit_seq},{DIT_HIDDEN_DIM}],"valid_mask":[{dit_seq},1]}},"outputs":{{"y":[{frames},{LATENT_DIM}]}}}}"#));
}

fn write_audits(dir: &Path, cfg: &AceConfig) {
    let (cw, f, ds, pmax, lmax) = (cfg.ctrl_width().unwrap(), cfg.frames, cfg.dit_seq, cfg.prompt_max, cfg.lyrics_max);
    let put = |id: &str, body: String| std::fs::write(dir.join(format!("{id}.audit.json")), body).unwrap();
    for (id, mx) in [("lyrics0", lmax), ("lyrics1", lmax), ("prompt0", pmax), ("prompt1", pmax)] {
        let out_dim = if id.ends_with('0') { TEXT_DIM } else { DIT_HIDDEN_DIM };
        put(id, format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{mx},{TEXT_DIM}]}},"outputs":{{"y":[{mx},{out_dim}]}}}}"#));
    }
    for i in 0..6 {
        put(&format!("music{i}"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[8,128],"k_in":[4,{},128],"v_in":[4,{},128]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}]}}}}"#, cfg.capacity, cfg.capacity));
    }
    put("write", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_WIDTH}]}}}}"#));
    put("head", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}}}}"#));
    write_flow_audits(dir, f, ds, "");
}

#[test]
fn mock_pipeline_runs_end_to_end_multi_window_cancel_and_validation() {
    let tmp = crate::TempTestDir::new("pipe");
    // frames=72 (max time_embed tick=15 < 16 synthetic rows), 5.5s -> 137 frames (3 DiT windows, 2 decoder chunks).
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let (dec_calls, opened) = (Arc::new(std::sync::atomic::AtomicUsize::new(0)), Arc::new(Mutex::new(Vec::new())));
    let pipe = AceMusicPipeline::with_backend_and_decoder(assets, tmp.0.clone(), cfg.clone(), Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }), Arc::new(MockDec(dec_calls.clone()))).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let req = MusicRequest {
        prompt: SongPrompt { caption: "ambient lofi beat".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 5.5, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 7, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let (mut stages, mut chunks, mut streamed) = (Vec::new(), 0usize, Vec::new());
    let mut on_prog = |p| stages.push(p);
    let mut on_pcm = |c: &[f32]| { chunks += 1; streamed.extend_from_slice(c); };
    let info = pipe.generate_streaming(&req, &CancelToken::new(), &mut AceStreamHooks::new(&mut on_prog, &mut on_pcm)).unwrap();
    assert_eq!((info.frames, info.sample_rate, info.channels, info.total_samples), (137, ACE_SAMPLE_RATE, ACE_CHANNELS, 137 * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS));
    assert!(streamed.len() == info.total_samples && chunks >= 2 && dec_calls.load(std::sync::atomic::Ordering::SeqCst) >= 2);
    let pos = |s| stages.iter().position(|p| p.stage == s).unwrap();
    assert!(pos(MusicStage::EncodingText) < pos(MusicStage::ComposingLm) && pos(MusicStage::ComposingLm) < pos(MusicStage::RenderingFlow) && pos(MusicStage::RenderingFlow) < pos(MusicStage::DecodingAudio));
    let mut bad = req.clone(); bad.prompt.caption = "   ".into();
    assert!(pipe.generate_song(&bad, &CancelToken::new(), &mut |_| {}).is_err());
    let tok = CancelToken::new(); tok.cancel();
    assert!(matches!(pipe.generate_song(&req, &tok, &mut |_| {}), Err(TtsError::Cancelled)));

    // Regression: stage-transition cancel prevents loading ComposingLm shards.
    opened.lock().unwrap().clear();
    let mid_tok = CancelToken::new();
    assert!(matches!(
        pipe.generate_song(&req, &mid_tok, &mut |p| { if p.stage == MusicStage::EncodingText && p.current == 2 { mid_tok.cancel(); } }),
        Err(TtsError::Cancelled)
    ));
    assert!(!opened.lock().unwrap().iter().any(|s| s == "music0"));

    // Regression: reentrant call fails fast via in_flight Mutex.
    let mut reenter_err = String::new();
    let _ = pipe.generate_song(&req, &CancelToken::new(), &mut |p| {
        if p.stage == MusicStage::EncodingText && reenter_err.is_empty() {
            reenter_err = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap_err().to_string();
        }
    });
    assert!(reenter_err.contains("already in progress"), "got: {reenter_err}");

    // Regression: cancel inside final (2nd) on_pcm_chunk returns Cancelled and omits final DecodingAudio progress.
    let (fin_tok, mut fin_chunks, mut fin_prog) = (CancelToken::new(), 0usize, Vec::new());
    let mut on_fin_prog = |p| fin_prog.push(p);
    let mut on_fin_pcm = |_: &[f32]| {
        fin_chunks += 1;
        if fin_chunks == 2 { fin_tok.cancel(); }
    };
    assert!(matches!(
        pipe.generate_streaming(&req, &fin_tok, &mut AceStreamHooks::new(&mut on_fin_prog, &mut on_fin_pcm)),
        Err(TtsError::Cancelled)
    ));
    assert_eq!(fin_chunks, 2);
    assert!(!fin_prog.iter().any(|p| p.stage == MusicStage::DecodingAudio && p.current == p.total));

    // Regression: oversized prompt_max / lyrics_max rejected by AceConfig::validate().
    let mut huge_p = cfg.clone(); huge_p.prompt_max = 10_000;
    assert!(huge_p.validate().is_err());
    let mut huge_l = cfg; huge_l.lyrics_max = usize::MAX / 2;
    assert!(huge_l.validate().is_err());
}

#[test]
fn text_conditioning_lru_cache_hits_evicts_and_matches_output() {
    let mut lru = TextCondCache::new(4);
    for i in 0..4u32 {
        lru.insert(vec![i], vec![i], Arc::new(vec![i as f32]), Arc::new(vec![i as f32 * 2.0]));
    }
    // Touch entry 0 so entry 1 becomes least recently used.
    assert_eq!(*lru.get(&[0], &[0]).unwrap().0, vec![0.0]);
    lru.insert(vec![4], vec![4], Arc::new(vec![4.0]), Arc::new(vec![8.0]));
    assert!(lru.get(&[1], &[1]).is_none(), "LRU entry 1 should be evicted");
    assert!(lru.get(&[0], &[0]).is_some());
    assert!(lru.get(&[2], &[2]).is_some());
    assert!(lru.get(&[3], &[3]).is_some());
    assert!(lru.get(&[4], &[4]).is_some());

    let tmp = crate::TempTestDir::new("pipe_lru");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let opened = Arc::new(Mutex::new(Vec::new()));
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets,
        tmp.0.clone(),
        cfg,
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let mk_req = |caption: &str| MusicRequest {
        prompt: SongPrompt { caption: caption.into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 3.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 11, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let req_a = mk_req("ambient rain piano");
    let s1 = pipe.generate_song(&req_a, &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(opened.lock().unwrap().iter().any(|s| s == "lyrics0"));
    assert!(opened.lock().unwrap().iter().any(|s| s == "prompt0"));

    // Second identical request hits cache, skips Stage 1 subgraphs, emits EncodingText(2, 2), and matches PCM.
    opened.lock().unwrap().clear();
    let mut hit_prog = Vec::new();
    let s2 = pipe.generate_song(&req_a, &CancelToken::new(), &mut |p| {
        if p.stage == MusicStage::EncodingText { hit_prog.push((p.current, p.total)); }
    }).unwrap();
    assert!(!opened.lock().unwrap().iter().any(|s| s.starts_with("lyrics") || s.starts_with("prompt")));
    assert_eq!(hit_prog, vec![(2, 2)]);
    assert_eq!(s2.timings.text_ms, 0.0);
    assert_eq!(s1.pcm_stereo, s2.pcm_stereo);

    // Distinct prompt misses cache and re-runs Stage 1 subgraphs.
    opened.lock().unwrap().clear();
    let _ = pipe.generate_song(&mk_req("jazz saxophone night"), &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(opened.lock().unwrap().iter().any(|s| s == "lyrics0"));
    assert!(opened.lock().unwrap().iter().any(|s| s == "prompt0"));
}

#[test]
fn concurrent_gpu_decoder_overlaps_npu_matches_sequential_cancels_and_propagates_errors() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let tmp = crate::TempTestDir::new("pipe_conc");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);

    // 1. Multi-window overlap: 10.0s -> 250 frames. Non-final win 3 locks 128 frames -> starts GPU chunk #1
    //    while win 4 runs on NPU concurrently.
    let gpu_entered = Arc::new(AtomicBool::new(false));
    let npu_saw_gpu = Arc::new(AtomicBool::new(false));
    let (gpu_entered_d, gpu_entered_n, npu_saw_gpu_n) = (gpu_entered.clone(), gpu_entered.clone(), npu_saw_gpu.clone());
    struct OverlapDec { entered: Arc<AtomicBool>, calls: Arc<std::sync::atomic::AtomicUsize> }
    impl LatentDecoder for OverlapDec {
        fn decode_128(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            let c = self.calls.fetch_add(1, Ordering::SeqCst);
            if c == 0 {
                self.entered.store(true, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(60));
            }
            out.fill(0.0);
            let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
            for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
            Ok(())
        }
    }
    struct OverlapSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, gpu_entered: Arc<AtomicBool>, npu_saw_gpu: Arc<AtomicBool> }
    impl CompiledSubgraph for OverlapSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            if self.id == "front_cond" && self.gpu_entered.load(Ordering::SeqCst) {
                self.npu_saw_gpu.store(true, Ordering::SeqCst);
            }
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
            }
            Ok(())
        }
    }
    struct OverlapBe { health: Arc<AccelBackendHealth>, gpu_entered: Arc<AtomicBool>, npu_saw_gpu: Arc<AtomicBool> }
    impl AccelBackend for OverlapBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(OverlapSg { id: id.to_string(), health: self.health.clone(), info, gpu_entered: self.gpu_entered.clone(), npu_saw_gpu: self.npu_saw_gpu.clone() }))
        }
    }
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(),
        tmp.0.clone(),
        cfg.clone(),
        Arc::new(OverlapBe { health: Arc::new(AccelBackendHealth::new()), gpu_entered: gpu_entered_n, npu_saw_gpu: npu_saw_gpu_n }),
        Arc::new(OverlapDec { entered: gpu_entered_d, calls: Arc::new(0.into()) }),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let req = MusicRequest {
        prompt: SongPrompt { caption: "ambient overlap".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 10.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 5, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let song = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(song.frames, 250);
    assert_eq!(song.pcm_stereo.len(), 250 * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS);
    assert!(gpu_entered.load(Ordering::SeqCst), "GPU decoder should have started");
    assert!(npu_saw_gpu.load(Ordering::SeqCst), "NPU should overlap with GPU decode on multi-window generation");

    // Compare bit-identically against sequential StreamingLatentDecoder over the same latents.
    let mut seq_pcm = Vec::new();
    let mut seq_dec = StreamingLatentDecoder::new(Arc::new(MockDec(Arc::new(0.into()))));
    seq_dec.push_finalized_latents(
        &song.latents,
        true,
        |f, dst| assets.silence_latent_row(f, dst),
        &CancelToken::new(),
        &mut |c| seq_pcm.extend_from_slice(c),
    ).unwrap();
    assert_eq!(song.pcm_stereo, seq_pcm);

    // 2. Mid-decode cancellation aborts GPU worker promptly and returns Cancelled.
    let cancel_tok = CancelToken::new();
    struct CancelDec(CancelToken);
    impl LatentDecoder for CancelDec {
        fn decode_128(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            out.fill(0.0);
            self.0.cancel();
            Ok(())
        }
    }
    let cancel_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(),
        tmp.0.clone(),
        cfg.clone(),
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
        Arc::new(CancelDec(cancel_tok.clone())),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    assert!(matches!(cancel_pipe.generate_song(&req, &cancel_tok, &mut |_| {}), Err(TtsError::Cancelled)));

    // 3. GPU decoder error propagation.
    struct FailDec;
    impl LatentDecoder for FailDec {
        fn decode_128(&self, _: &[f32], _: &mut [f32]) -> Result<(), TtsError> {
            Err(TtsError::Internal("gpu boom".into()))
        }
    }
    let fail_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets,
        tmp.0.clone(),
        cfg,
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
        Arc::new(FailDec),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let err = fail_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("gpu boom"), "got: {err}");
}

#[test]
fn single_window_dit_reports_monotonic_per_nfe_progress() {
    let tmp = crate::TempTestDir::new("pipe_nfe_prog");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 4, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets,
        tmp.0.clone(),
        cfg,
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    // 2.0s -> 50 tokens <= 72 frame window -> exactly 1 window, dit_steps=4 -> 5 NFE steps (incl. RK2 midpoint).
    let req = MusicRequest {
        prompt: SongPrompt { caption: "solo piano".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(80), keyscale: Some("C major".into()), timesignature: Some("4/4".into()), language: None },
        seed: 3, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let mut flow_prog = Vec::new();
    pipe.generate_song(&req, &CancelToken::new(), &mut |p| {
        if p.stage == MusicStage::RenderingFlow {
            flow_prog.push((p.current, p.total));
        }
    }).unwrap();
    assert_eq!(flow_prog, vec![(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]);
}

#[test]
fn power_grid_and_taylorseer_report_exact_nfe_and_shard_counts_single_and_streaming() {
    use std::collections::HashMap;

    struct CountSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        eos_at: usize,
        prefix_len: usize,
        counts: Arc<Mutex<HashMap<String, usize>>>,
    }
    impl CompiledSubgraph for CountSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            *self.counts.lock().unwrap().entry(self.id.clone()).or_insert(0) += 1;
            let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "hidden_out" if self.id == "music5" => {
                        let rows = o.data.len() / LM_WIDTH;
                        for r in 0..rows {
                            let tok_idx = (pos + r).saturating_sub(self.prefix_len);
                            if pos + r >= self.prefix_len && tok_idx >= self.eos_at {
                                o.data[r * LM_WIDTH] = 50.0;
                            }
                        }
                    }
                    "y" if self.id == "head_raw" => {
                        for r in 0..(o.data.len() / LM_VOCAB) { o.data[r * LM_VOCAB + 2] = 10.0; }
                    }
                    "y" if self.id == "tail" => o.data.fill(0.05),
                    _ => {}
                }
            }
            Ok(())
        }
    }
    struct CountBe {
        health: Arc<AccelBackendHealth>,
        eos_at: usize,
        prefix_len: usize,
        counts: Arc<Mutex<HashMap<String, usize>>>,
    }
    impl AccelBackend for CountBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(CountSg { id: id.to_string(), health: self.health.clone(), info, eos_at: self.eos_at, prefix_len: self.prefix_len, counts: self.counts.clone() }))
        }
    }

    // 1. Monolithic single window: dit_cache=3 (dit_steps=6 -> 6 NFE, 6 calls each) and dit_cache=4 (dit_steps=5 -> 5 NFE, dit0/1=4, dit2/tail=5).
    for (dit_steps, dit_cache, want_d01, want_d2t) in [(6usize, 3u32, 6usize, 6usize), (5, 4, 4, 5)] {
        let tmp = crate::TempTestDir::new("pipe_ts_mono");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps, dit_cache,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            flat_layout: true, model_fp: Some(fp),
            dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
        };
        write_audits(&tmp.0, &cfg);
        let counts = Arc::new(Mutex::new(HashMap::new()));
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(CountBe { health: Arc::new(AccelBackendHealth::new()), eos_at: 999, prefix_len: 0, counts: counts.clone() }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
        let req = MusicRequest {
            prompt: SongPrompt { caption: "solo piano".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(80), keyscale: Some("C major".into()), timesignature: Some("4/4".into()), language: None },
            seed: 5, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
        };
        let mut flow_prog = Vec::new();
        pipe.generate_song(&req, &CancelToken::new(), &mut |p| {
            if p.stage == MusicStage::RenderingFlow { flow_prog.push((p.current, p.total)); }
        }).unwrap();
        let want_prog: Vec<_> = (0..=dit_steps).map(|i| (i, dit_steps)).collect();
        assert_eq!(flow_prog, want_prog, "mode={dit_cache}");
        let map = counts.lock().unwrap();
        assert_eq!(map.get("dit0").copied(), Some(want_d01));
        assert_eq!(map.get("dit1").copied(), Some(want_d01));
        assert_eq!(map.get("dit2").copied(), Some(want_d2t));
        assert_eq!(map.get("tail").copied(), Some(want_d2t));
    }

    // 2. Intra-song multi-window streaming: 2 windows at EOS=299 with dit_steps=5, dit_cache=4 -> total_nfe = 10, dit0/1 = 8, dit2/tail = 10.
    let tmp = crate::TempTestDir::new("pipe_ts_intra");
    let (cap, frames, pmax, lmax, budget, fp) = (1152, 256, 128, 128, 250, [0x99; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
        &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
    ));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 5, dit_cache: 4,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    write_dspark_test_audits(&tmp.0, &cfg);
    let req = MusicRequest {
        prompt: SongPrompt { caption: "taylor stream".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 30.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 7, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let prefix_len = prepare_song(&req.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap().lm_prefix_ids.len();
    let counts = Arc::new(Mutex::new(HashMap::new()));
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(CountBe { health: Arc::new(AccelBackendHealth::new()), eos_at: 299, prefix_len, counts: counts.clone() }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let mut flow_prog = Vec::new();
    let song = pipe.generate_song(&req, &CancelToken::new(), &mut |p| {
        if p.stage == MusicStage::RenderingFlow { flow_prog.push((p.current, p.total)); }
    }).unwrap();
    assert_eq!(song.frames, 300);
    assert_eq!(flow_prog.last().copied(), Some((10, 10)));
    assert!(flow_prog.windows(2).all(|w| w[1].0 >= w[0].0), "progress not monotonic: {flow_prog:?}");
    let map = counts.lock().unwrap();
    assert_eq!(map.get("dit0").copied(), Some(8));
    assert_eq!(map.get("dit1").copied(), Some(8));
    assert_eq!(map.get("dit2").copied(), Some(10));
    assert_eq!(map.get("tail").copied(), Some(10));
}

#[test]
fn pipeline_selects_short_or_long_dit_shards_and_fails_fast_without_dspark_markov() {
    let tmp = crate::TempTestDir::new("pipe_v2");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let (sd_frames, sd_seq) = (56usize, budget + 2 + 56);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None,
        short_dit: Some(crate::config::ShortDitMeta { frames: sd_frames, dit_seq: sd_seq, text_budget: None }), npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    write_flow_audits(&tmp.0, sd_frames, sd_seq, &format!("_s{sd_frames}"));
    let opened = Arc::new(Mutex::new(Vec::new()));
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let mk_req = |dur: f32| MusicRequest {
        prompt: SongPrompt { caption: "short vs long".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: dur, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 4, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    // 2.0s -> 50 tokens <= sd_frames (56) -> picks *_s56 shards.
    pipe.generate_song(&mk_req(2.0), &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(opened.lock().unwrap().iter().any(|s| s == &format!("dit0_s{sd_frames}")));
    assert!(!opened.lock().unwrap().iter().any(|s| s == "dit0"));

    // 2.6s -> 65 tokens > sd_frames (56) -> picks long shards.
    opened.lock().unwrap().clear();
    pipe.generate_song(&mk_req(2.6), &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(opened.lock().unwrap().iter().any(|s| s == "dit0"));
    assert!(!opened.lock().unwrap().iter().any(|s| s == &format!("dit0_s{sd_frames}")));

    // cfg.dspark.is_some() without ace.dspark.markov_blob fails fast before loading LM shards.
    let ds_cfg = AceConfig {
        dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        ..cfg.clone()
    };
    opened.lock().unwrap().clear();
    let ds_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), ds_cfg,
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let err = ds_pipe.generate_song(&mk_req(2.0), &CancelToken::new(), &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("markov_blob"), "got: {err}");
    assert!(!opened.lock().unwrap().iter().any(|s| s == "music0"));

    // prefix_len + 8 > capacity (with valid Markov blob) falls back cleanly to standard stateful LM ("head").
    let fb_dir = tmp.0.join("fb");
    std::fs::create_dir_all(&fb_dir).unwrap();
    let fb_frames = 16usize;
    let probe_prompt = SongPrompt { caption: "hi".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 0.2, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None };
    let probe = prepare_song(&probe_prompt, assets.tokenizer(), assets.special_tokens(), &cfg, fb_frames).unwrap();
    let tight_cap = probe.lm_prefix_ids.len() + probe.target_frames; // fits target_frames (5), fails prefix + 8
    assert!(tight_cap > fb_frames && probe.lm_prefix_ids.len() + DSPARK_BLOCK_SIZE > tight_cap);
    let mk_bytes = [crate::dspark::MARKOV_MAGIC.as_slice(), &4u32.to_le_bytes(), &2u32.to_le_bytes(), &[0u8; 32]].concat();
    let fb_assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(&fb_dir.join("fb.qtts"), tight_cap, fb_frames, pmax, lmax, budget, fp, Some(&mk_bytes)));
    let fb_cfg = AceConfig {
        capacity: tight_cap,
        frames: fb_frames,
        dit_seq: budget + 2 + fb_frames,
        tokens: fb_frames,
        dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None, align_attn: None,
        ..cfg
    };
    write_audits(&fb_dir, &fb_cfg);
    opened.lock().unwrap().clear();
    let fb_pipe = AceMusicPipeline::with_backend_and_decoder(
        fb_assets.clone(), fb_dir, fb_cfg.clone(),
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let fb_song = fb_pipe.generate_song(&MusicRequest { prompt: probe_prompt.clone(), seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() }, quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false }, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(fb_song.frames, probe.target_frames);
    let fb_opened = opened.lock().unwrap();
    assert!(fb_opened.iter().any(|s| s == "head") && !fb_opened.iter().any(|s| s == "dspark_draft" || s == "head_raw"));
    drop(fb_opened);

    // Slim DSpark bundle without `head`: fallback uses `head_raw` + CPU RMSNorm cleanly,
    // even if a stray `head/` directory exists in a flat-layout bundle.
    let slim_dir = tmp.0.join("fb_slim_raw");
    std::fs::create_dir_all(slim_dir.join("head")).unwrap();
    write_audits(&slim_dir, &fb_cfg);
    std::fs::remove_file(slim_dir.join("head.audit.json")).unwrap();
    std::fs::write(
        slim_dir.join("head_raw.audit.json"),
        format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}}}}"#),
    ).unwrap();
    struct RawHeadSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, saw_head_raw: Arc<std::sync::atomic::AtomicUsize> }
    impl CompiledSubgraph for RawHeadSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, ins: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head_raw" {
                    assert_eq!(ins[0].data.len(), LM_WIDTH);
                    assert!(ins[0].data.iter().all(|v| v.is_finite()));
                    self.saw_head_raw.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    o.data[1] = 5.0;
                } else if self.id == "tail" {
                    o.data.fill(0.1);
                }
            }
            Ok(())
        }
    }
    struct RawHeadBe { health: Arc<AccelBackendHealth>, opened: Arc<Mutex<Vec<String>>>, saw_head_raw: Arc<std::sync::atomic::AtomicUsize> }
    impl AccelBackend for RawHeadBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.opened.lock().unwrap().push(id.to_string());
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(RawHeadSg { id: id.to_string(), health: self.health.clone(), info, saw_head_raw: self.saw_head_raw.clone() }))
        }
    }
    let slim_opened = Arc::new(Mutex::new(Vec::new()));
    let saw_head_raw = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let slim_pipe = AceMusicPipeline::with_backend_and_decoder(
        fb_assets, slim_dir, fb_cfg,
        Arc::new(RawHeadBe { health: Arc::new(AccelBackendHealth::new()), opened: slim_opened.clone(), saw_head_raw: saw_head_raw.clone() }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let slim_req = MusicRequest { prompt: probe_prompt, seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() }, quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false };
    slim_pipe.warmup(&slim_req, &CancelToken::new()).unwrap();
    {
        let w_opened = slim_opened.lock().unwrap();
        assert!(w_opened.iter().any(|s| s == "head_raw") && !w_opened.iter().any(|s| s == "head" || s == "dspark_draft"));
    }
    slim_opened.lock().unwrap().clear();
    let slim_song = slim_pipe.generate_song(&slim_req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(slim_song.frames, probe.target_frames);
    assert!(saw_head_raw.load(std::sync::atomic::Ordering::SeqCst) >= probe.target_frames);
    let s_opened = slim_opened.lock().unwrap();
    assert!(!s_opened.iter().any(|s| s == "head" || s == "dspark_draft"));
}

#[test]
fn cross_segment_npu_gate_allows_npu_gpu_overlap_and_prompt_wait_cancel() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct WaitGate { open: Mutex<bool>, cv: Condvar }
    impl WaitGate {
        fn new() -> Self { Self { open: Mutex::new(false), cv: Condvar::new() } }
        fn open(&self) {
            *self.open.lock().unwrap_or_else(|e| e.into_inner()) = true;
            self.cv.notify_all();
        }
        fn wait_timeout(&self, dur: Duration) -> bool {
            let deadline = std::time::Instant::now() + dur;
            let mut g = self.open.lock().unwrap_or_else(|e| e.into_inner());
            while !*g {
                let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                    return false;
                };
                let (n, _) = self.cv.wait_timeout(g, rem).unwrap_or_else(|e| e.into_inner());
                g = n;
            }
            true
        }
    }

    let tmp = crate::TempTestDir::new("pipe_cross_seg");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);

    // Stream 1 blocks in GPU decode waiting on s2_npu_done_gate; Stream 2 MUST acquire NPU,
    // complete its NPU stage, and open s2_npu_done_gate BEFORE Stream 1's GPU decode can finish.
    let s2_npu_done_gate = Arc::new(WaitGate::new());
    let stream1_in_gpu = Arc::new(AtomicBool::new(false));
    let stream2_npu_while_stream1_gpu = Arc::new(AtomicBool::new(false));
    let dec_calls = Arc::new(AtomicUsize::new(0));
    let stream1_release_count = Arc::new(AtomicUsize::new(0));
    let s1_gpu_done = Arc::new(AtomicBool::new(false));

    struct CrossDec {
        calls: Arc<AtomicUsize>,
        s1_in_gpu: Arc<AtomicBool>,
        s1_gpu_done: Arc<AtomicBool>,
        s2_npu_done_gate: Arc<WaitGate>,
    }
    impl LatentDecoder for CrossDec {
        fn decode_128(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            let c = self.calls.fetch_add(1, Ordering::SeqCst);
            if c == 0 {
                self.s1_in_gpu.store(true, Ordering::SeqCst);
                assert!(self.s2_npu_done_gate.wait_timeout(Duration::from_secs(5)), "timed out waiting for stream 2 NPU");
                self.s1_gpu_done.store(true, Ordering::SeqCst);
            }
            out.fill(0.0);
            let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
            for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
            Ok(())
        }
    }
    let pipe = Arc::new(AceMusicPipeline::with_backend_and_decoder(
        assets,
        tmp.0.clone(),
        cfg,
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
        Arc::new(CrossDec {
            calls: dec_calls,
            s1_in_gpu: stream1_in_gpu.clone(),
            s1_gpu_done: s1_gpu_done.clone(),
            s2_npu_done_gate: s2_npu_done_gate.clone(),
        }),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true)));
    let req = MusicRequest {
        prompt: SongPrompt { caption: "cross segment overlap".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 21, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };

    let s1_released_tx = Arc::new(AtomicBool::new(false));
    let (p1, r1, rel1, rel_cnt1) = (
        pipe.clone(),
        req.clone(),
        s1_released_tx.clone(),
        stream1_release_count.clone(),
    );
    let t1 = std::thread::spawn(move || {
        let mut noop_prog = |_| {};
        let mut noop_pcm = |_: &[f32]| {};
        let mut on_rel = |lat: &[f32]| {
            assert_eq!(lat.len(), 50 * LATENT_DIM);
            rel_cnt1.fetch_add(1, Ordering::SeqCst);
            rel1.store(true, Ordering::Release);
        };
        let mut hooks = AceStreamHooks::new(&mut noop_prog, &mut noop_pcm).with_npu_released(&mut on_rel);
        p1.generate_streaming(&r1, &CancelToken::new(), &mut hooks).unwrap()
    });

    // Wait until Stream 1 has released NPU and entered GPU decode.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !(s1_released_tx.load(Ordering::Acquire) && stream1_in_gpu.load(Ordering::Acquire)) {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for stream 1 GPU decode");
        std::thread::yield_now();
    }

    // Stream 2 runs concurrently while Stream 1 is blocked in GPU decode.
    let (p2, r2, s1_done_c, s2_gate, ov_c) = (
        pipe.clone(),
        req.clone(),
        s1_gpu_done.clone(),
        s2_npu_done_gate,
        stream2_npu_while_stream1_gpu.clone(),
    );
    let t2 = std::thread::spawn(move || {
        let mut noop_prog = |_| {};
        let mut noop_pcm = |_: &[f32]| {};
        let mut on_rel = |_: &[f32]| {
            if !s1_done_c.load(Ordering::SeqCst) {
                ov_c.store(true, Ordering::SeqCst);
            }
            s2_gate.open();
        };
        let mut hooks = AceStreamHooks::new(&mut noop_prog, &mut noop_pcm)
            .with_npu_released(&mut on_rel);
        p2.generate_streaming(&r2, &CancelToken::new(), &mut hooks).unwrap()
    });

    let info1 = t1.join().unwrap();
    let info2 = t2.join().unwrap();
    assert_eq!((info1.frames, info2.frames), (50, 50));
    assert_eq!(stream1_release_count.load(Ordering::SeqCst), 1);
    assert!(stream2_npu_while_stream1_gpu.load(Ordering::SeqCst));

    // Same-thread reentrancy inside BOTH on_npu_released AND GPU-drain on_pcm_chunk fails fast!
    let mut reenter_rel_err = String::new();
    let mut reenter_pcm_err = String::new();
    let res = {
        let mut noop_prog = |_| {};
        let mut on_pcm = |_: &[f32]| {
            if reenter_pcm_err.is_empty() {
                reenter_pcm_err = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap_err().to_string();
            }
        };
        let mut on_rel = |_: &[f32]| {
            reenter_rel_err = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap_err().to_string();
        };
        let mut hooks = AceStreamHooks::new(&mut noop_prog, &mut on_pcm).with_npu_released(&mut on_rel);
        pipe.generate_streaming(&req, &CancelToken::new(), &mut hooks)
    };
    assert!(res.is_ok());
    assert!(reenter_rel_err.contains("already in progress"), "on_npu_released reenter: {reenter_rel_err}");
    assert!(reenter_pcm_err.contains("already in progress"), "on_pcm_chunk reenter: {reenter_pcm_err}");

    // Waiting on NpuStageGate cancels promptly (< 100 ms).
    let gate_guard = pipe.npu_gate.acquire(&CancelToken::new()).unwrap();
    let cancel_tok = CancelToken::new();
    let cancel_bg = cancel_tok.clone();
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(15));
        cancel_bg.cancel();
    });
    let start = std::time::Instant::now();
    let pipe_wait = pipe.clone();
    let req_wait = req;
    let wait_err = std::thread::spawn(move || {
        let mut noop_prog = |_| {};
        let mut noop_pcm = |_: &[f32]| {};
        pipe_wait.generate_streaming(&req_wait, &cancel_tok, &mut AceStreamHooks::new(&mut noop_prog, &mut noop_pcm))
    })
    .join()
    .unwrap()
    .unwrap_err();
    let elapsed = start.elapsed();
    drop(gate_guard);
    canceller.join().unwrap();
    assert_eq!(wait_err, TtsError::Cancelled);
    assert!(elapsed < Duration::from_millis(100), "cancel took {elapsed:?}");
}

#[test]
fn multi_window_invokes_on_npu_released_once_after_final_dit_window_and_park() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = crate::TempTestDir::new("pipe_mw_rel");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);

    let tail_calls = Arc::new(AtomicUsize::new(0));
    struct CountTailSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, tail_calls: Arc<AtomicUsize> }
    impl CompiledSubgraph for CountTailSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            if self.id == "tail" {
                self.tail_calls.fetch_add(1, Ordering::SeqCst);
            }
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
            }
            Ok(())
        }
    }
    struct CountTailBe { health: Arc<AccelBackendHealth>, tail_calls: Arc<AtomicUsize> }
    impl AccelBackend for CountTailBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(CountTailSg { id: id.to_string(), health: self.health.clone(), info, tail_calls: self.tail_calls.clone() }))
        }
    }
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets,
        tmp.0.clone(),
        cfg,
        Arc::new(CountTailBe { health: Arc::new(AccelBackendHealth::new()), tail_calls: tail_calls.clone() }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    // 5.5s -> 137 frames (> 72 window frames -> 3 DiT windows).
    let req = MusicRequest {
        prompt: SongPrompt { caption: "multi window release".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 5.5, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 9, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let mut release_events = Vec::new();
    let last_flow_prog = Cell::new(None);
    let mut on_prog = |p: MusicProgress| {
        if p.stage == MusicStage::RenderingFlow {
            last_flow_prog.set(Some((p.current, p.total)));
        }
    };
    let mut noop_pcm = |_: &[f32]| {};
    let mut on_rel = |lat: &[f32]| {
        // on_npu_released runs after all DiT windows finished and FLOW_SHARDS are parked,
        // while npu_guard is still held so waiters cannot wake before publication completes.
        let gate_held = pipe.npu_gate.is_held();
        release_events.push((lat.len(), tail_calls.load(Ordering::SeqCst), last_flow_prog.get(), gate_held));
    };
    let mut hooks = AceStreamHooks::new(&mut on_prog, &mut noop_pcm).with_npu_released(&mut on_rel);
    let info = pipe.generate_streaming(&req, &CancelToken::new(), &mut hooks).unwrap();
    assert_eq!(info.frames, 137);
    assert_eq!(release_events.len(), 1);
    let (lat_len, tails, flow_prog, gate_held) = release_events[0];
    assert_eq!(lat_len, 137 * LATENT_DIM);
    assert!(tails >= 3, "expected >= 3 DiT window tail runs before release, got {tails}");
    assert_eq!(flow_prog, Some((9, 9))); // 3 windows * (dit_steps=2 + 1) = 9
    assert!(gate_held, "on_npu_released must run before dropping npu_guard to order waiters");
}

#[test]
fn dual_residency_reuses_lm_and_dit_and_falls_back_cleanly() {
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicBool, Ordering};

    let tmp = crate::TempTestDir::new("pipe_dual_res");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);

    struct TrackSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, active: Arc<Mutex<HashSet<String>>> }
    impl Drop for TrackSg {
        fn drop(&mut self) {
            self.active.lock().unwrap().remove(&self.id);
        }
    }
    impl CompiledSubgraph for TrackSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
            }
            Ok(())
        }
    }
    struct TrackBe {
        health: Arc<AccelBackendHealth>,
        open_counts: Arc<Mutex<HashMap<String, usize>>>,
        active: Arc<Mutex<HashSet<String>>>,
        reject_dual: bool,
        saw_dual_reject: Arc<AtomicBool>,
    }
    impl AccelBackend for TrackBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            if self.reject_dual && id == "dit0" && self.active.lock().unwrap().contains("music0") {
                self.saw_dual_reject.store(true, Ordering::SeqCst);
                return Err(TtsError::Internal("simulated CDSP VA limit".into()));
            }
            *self.open_counts.lock().unwrap().entry(id.to_string()).or_insert(0) += 1;
            self.active.lock().unwrap().insert(id.to_string());
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(TrackSg { id: id.to_string(), health: self.health.clone(), info, active: self.active.clone() }))
        }
    }

    let req = MusicRequest {
        prompt: SongPrompt { caption: "dual residency reuse".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 3, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };

    // 1. Dual residency enabled: 2 consecutive songs open LM & DiT subgraphs ONCE total.
    let (counts, active) = (Arc::new(Mutex::new(HashMap::new())), Arc::new(Mutex::new(HashSet::new())));
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(TrackBe { health: Arc::new(AccelBackendHealth::new()), open_counts: counts.clone(), active, reject_dual: false, saw_dual_reject: Arc::new(AtomicBool::new(false)) }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(counts.lock().unwrap().get("music0").copied(), Some(1));
    assert_eq!(counts.lock().unwrap().get("dit0").copied(), Some(1));
    assert_eq!(counts.lock().unwrap().get("front_cond").copied(), Some(1));
    assert_eq!(counts.lock().unwrap().get("lyrics0").copied(), Some(1)); // TextCondCache hit on song 2.

    // 2. Rejecting simultaneous open triggers clean fallback (parks LM, disables dual residency, retries).
    let (fb_counts, fb_active, saw_rej) = (Arc::new(Mutex::new(HashMap::new())), Arc::new(Mutex::new(HashSet::new())), Arc::new(AtomicBool::new(false)));
    let fb_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(TrackBe { health: Arc::new(AccelBackendHealth::new()), open_counts: fb_counts.clone(), active: fb_active, reject_dual: true, saw_dual_reject: saw_rej.clone() }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    fb_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(saw_rej.load(Ordering::SeqCst));
    assert!(!fb_pipe.resident.lock().unwrap().dual_residency_enabled);
    fb_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(fb_counts.lock().unwrap().get("music0").copied(), Some(2));
    assert_eq!(fb_counts.lock().unwrap().get("dit0").copied(), Some(2));
}

#[test]
fn intra_song_streaming_emits_pcm_before_last_lm_window_and_matches_monolithic() {
    use crate::dspark::{DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD, MARKOV_MAGIC};
    use crate::dspark_flash::DSPARK_TAP_TOTAL_DIM;
    use std::sync::atomic::{AtomicBool, Ordering};

    let tmp = crate::TempTestDir::new("pipe_intra_stream");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x55; 16]);
    let mut mk_bytes = Vec::with_capacity(16 + 4 * LM_VOCAB);
    mk_bytes.extend_from_slice(MARKOV_MAGIC);
    mk_bytes.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
    mk_bytes.extend_from_slice(&1u32.to_le_bytes());
    mk_bytes.resize(16 + 4 * LM_VOCAB, 0);
    let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
        &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&mk_bytes),
    ));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(crate::config::DsparkMeta {
            block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256,
            width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None,
        }),
        short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let (cw, dcw) = (cfg.ctrl_width().unwrap(), cfg.dspark_ctrl_width().unwrap());
    let (gr, tr) = (DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD);
    for i in 0..6 {
        let id = format!("music{i}");
        let tap = if matches!(i, 0 | 1 | 4 | 5) { format!(r#","tap_out":[8,{LM_WIDTH}]"#) } else { String::new() };
        let audit = format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256]}},"v8_inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256]{tap},"gdn_trace":[{tr},128]}}}}"#
        );
        std::fs::write(tmp.0.join(format!("{id}.audit.json")), audit).unwrap();
        std::fs::write(tmp.0.join(format!("{id}.v8.ctx.onnx")), b"stub").unwrap();
    }
    std::fs::write(tmp.0.join("write.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_WIDTH}]}}}}"#)).unwrap();
    std::fs::write(tmp.0.join("head_raw.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}},"v8_inputs":{{"x":[8,{LM_WIDTH}]}},"v8_outputs":{{"y":[8,{LM_VOCAB}]}}}}"#)).unwrap();
    std::fs::write(tmp.0.join("head_raw.v8.ctx.onnx"), b"stub").unwrap();
    std::fs::write(tmp.0.join("dspark_draft.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{LM_WIDTH}]}},"append_inputs":{{"taps_in":[1,{DSPARK_TAP_TOTAL_DIM}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#)).unwrap();
    std::fs::write(tmp.0.join("dspark_draft.append.ctx.onnx"), b"stub").unwrap();

    struct StreamDec {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        max_draft_pos: Arc<std::sync::atomic::AtomicUsize>,
        saw_early_decode: Arc<AtomicBool>,
        early_decode_gate: Arc<(Mutex<bool>, Condvar)>,
        threshold_pos: usize,
    }
    impl LatentDecoder for StreamDec {
        fn decode_128(&self, lat: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            assert_eq!((lat.len(), out.len()), (DECODER_CHUNK_FRAMES * LATENT_DIM, DECODER_SPEC_FLOATS));
            let c = self.calls.fetch_add(1, Ordering::SeqCst);
            if c == 0 {
                if self.max_draft_pos.load(Ordering::SeqCst) < self.threshold_pos {
                    self.saw_early_decode.store(true, Ordering::SeqCst);
                }
                let (mu, cv) = &*self.early_decode_gate;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            }
            out.fill(0.0);
            let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
            for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
            Ok(())
        }
    }

    struct DsSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        max_draft_pos: Arc<std::sync::atomic::AtomicUsize>,
        early_decode_gate: Option<Arc<(Mutex<bool>, Condvar)>>,
        threshold_pos: usize,
    }
    impl CompiledSubgraph for DsSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            if self.id == "dspark_draft" && !outs.is_empty() {
                let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
                // On Window 4 LM start, wait briefly for the concurrently spawned Window 3 GPU decode
                // to prove Window 3 was dispatched to Vulkan BEFORE Window 4 LM even ran.
                if pos >= self.threshold_pos {
                    if let Some(gate) = &self.early_decode_gate {
                        let (mu, cv) = &**gate;
                        let deadline = std::time::Instant::now() + Duration::from_secs(5);
                        let mut g = mu.lock().unwrap();
                        while !*g {
                            let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                                break;
                            };
                            let (ng, _) = cv.wait_timeout(g, rem).unwrap();
                            g = ng;
                        }
                    }
                }
                self.max_draft_pos.fetch_max(pos, Ordering::SeqCst);
            }
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "y" if self.id == "head_raw" => {
                        let rows = o.data.len() / LM_VOCAB;
                        for r in 0..rows { o.data[r * LM_VOCAB + 2] = 10.0; }
                    }
                    "y" if self.id == "tail" => o.data.fill(0.1),
                    _ => {}
                }
            }
            Ok(())
        }
    }
    struct DsBe {
        health: Arc<AccelBackendHealth>,
        max_draft_pos: Arc<std::sync::atomic::AtomicUsize>,
        early_decode_gate: Option<Arc<(Mutex<bool>, Condvar)>>,
        threshold_pos: usize,
    }
    impl AccelBackend for DsBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(DsSg {
                id: id.to_string(),
                health: self.health.clone(),
                info,
                max_draft_pos: self.max_draft_pos.clone(),
                early_decode_gate: self.early_decode_gate.clone(),
                threshold_pos: self.threshold_pos,
            }))
        }
    }

    // 8.0s -> 200 frames (> 72 window). With ov16/redo8, Window 3 ends at 184 and finalizes
    // 176 frames >= 128 -> GPU decode #1 starts BEFORE Window 4 LM runs (prefix_len + 184).
    let req = MusicRequest {
        prompt: SongPrompt { caption: "intra song stream".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 8.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 13, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let prefix_len = prepare_song(&req.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap().lm_prefix_ids.len();
    let threshold_pos = prefix_len + 184;

    let max_draft_stream = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let saw_early_decode = Arc::new(AtomicBool::new(false));
    let early_decode_gate = Arc::new((Mutex::new(false), Condvar::new()));
    let stream_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(DsBe {
            health: Arc::new(AccelBackendHealth::new()),
            max_draft_pos: max_draft_stream.clone(),
            early_decode_gate: Some(early_decode_gate.clone()),
            threshold_pos,
        }),
        Arc::new(StreamDec {
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            max_draft_pos: max_draft_stream,
            saw_early_decode: saw_early_decode.clone(),
            early_decode_gate,
            threshold_pos,
        }),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let mut stream_pcm = Vec::new();
    let mut noop_prog = |_| {};
    let mut on_pcm = |c: &[f32]| stream_pcm.extend_from_slice(c);
    let stream_info = stream_pipe.generate_streaming(
        &req,
        &CancelToken::new(),
        &mut AceStreamHooks::new(&mut noop_prog, &mut on_pcm),
    ).unwrap();
    assert_eq!(stream_info.frames, 200);
    assert_eq!(stream_pcm.len(), 200 * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS);
    assert!(saw_early_decode.load(Ordering::SeqCst), "expected Window 3 GPU decode BEFORE Window 4 LM ran");

    // Compare bit-for-bit against monolithic path (dual_residency_enabled = false).
    let mono_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(DsBe {
            health: Arc::new(AccelBackendHealth::new()),
            max_draft_pos: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            early_decode_gate: None,
            threshold_pos,
        }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    mono_pipe.resident.lock().unwrap().dual_residency_enabled = false;
    let mono = mono_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(stream_info.music_tokens, mono.music_tokens);
    assert_eq!(stream_info.latents, mono.latents);
    assert_eq!(stream_pcm, mono.pcm_stereo);
}

#[test]
fn ace_v3_dual_text_short_dit_routes_by_effective_text_budget() {
    let tmp = crate::TempTestDir::new("pipe_v3_dual_txt");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 260, 260, 400, [0x66; 16]);
    let (short_tb, short_seq) = (260usize, 260 + 2 + frames);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None,
        short_dit: Some(crate::config::ShortDitMeta { frames, dit_seq: short_seq, text_budget: Some(short_tb) }), npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    // Only write dit0..2_s72 and tail_s72 (NO front_cond_s72 / front_step_s72) to verify shared front reuse!
    for id in ["dit0", "dit1", "dit2"] {
        std::fs::write(
            tmp.0.join(format!("{id}_s{frames}.audit.json")),
            format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{short_seq},{DIT_HIDDEN_DIM}],"valid_mask":[{short_seq},1]}},"outputs":{{"y":[{short_seq},{DIT_HIDDEN_DIM}]}}}}"#),
        ).unwrap();
    }
    std::fs::write(
        tmp.0.join(format!("tail_s{frames}.audit.json")),
        format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{short_seq},{DIT_HIDDEN_DIM}],"valid_mask":[{short_seq},1]}},"outputs":{{"y":[{frames},{LATENT_DIM}]}}}}"#),
    ).unwrap();

    let opened = Arc::new(Mutex::new(Vec::new()));
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));

    // Multi-window 5.5s (137 > 72 frames) with SHORT text (<= 260) -> dit0_s72..tail_s72 + primary front_cond/front_step!
    let short_req = MusicRequest {
        prompt: SongPrompt { caption: "short text".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 5.5, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let short_prep = prepare_song(&short_req.prompt, pipe.assets.tokenizer(), pipe.assets.special_tokens(), pipe.config(), 640).unwrap();
    assert!(short_prep.prompt_ids.len() + short_prep.lyrics_ids.len() <= short_tb);
    let short_song = pipe.generate_song(&short_req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(short_song.frames, 137);
    {
        let o = opened.lock().unwrap();
        assert!(o.iter().any(|s| s == "front_cond") && o.iter().any(|s| s == "front_step"));
        assert!(!o.iter().any(|s| s.starts_with("front_cond_s") || s.starts_with("front_step_s")));
        assert!(o.iter().any(|s| s == &format!("dit0_s{frames}")) && o.iter().any(|s| s == &format!("tail_s{frames}")));
        assert!(!o.iter().any(|s| s == "dit0" || s == "tail"));
    }

    // Long text (> 260 tokens) -> primary dit0..tail (dit_seq = 400 + 2 + 72 = 474).
    opened.lock().unwrap().clear();
    let long_req = MusicRequest {
        prompt: SongPrompt {
            caption: "warm acoustic ambient piano ".repeat(2),
            lyrics: "a".repeat(80),
            duration_secs: 5.5,
            max_duration_secs: None,
            bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None,
        },
        seed: 2, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let long_prep = prepare_song(&long_req.prompt, pipe.assets.tokenizer(), pipe.assets.special_tokens(), pipe.config(), 640).unwrap();
    assert!(long_prep.prompt_ids.len() + long_prep.lyrics_ids.len() > short_tb);
    let long_song = pipe.generate_song(&long_req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(long_song.frames, 137);
    {
        let o = opened.lock().unwrap();
        assert!(o.iter().any(|s| s == "dit0" || s == "tail"));
        assert!(!o.iter().any(|s| s == &format!("dit0_s{frames}") || s == &format!("tail_s{frames}")));
    }
}

fn write_dspark_test_audits(dir: &Path, cfg: &AceConfig) {
    use crate::dspark::{DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD};
    use crate::dspark_flash::DSPARK_TAP_TOTAL_DIM;
    let (cap, cw, dcw) = (cfg.capacity, cfg.ctrl_width().unwrap(), cfg.dspark_ctrl_width().unwrap());
    let (gr, tr) = (DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD);
    for i in 0..6 {
        let id = format!("music{i}");
        let tap = if matches!(i, 0 | 1 | 4 | 5) { format!(r#","tap_out":[8,{LM_WIDTH}]"#) } else { String::new() };
        let audit = format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256]}},"v8_inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256]{tap},"gdn_trace":[{tr},128]}}}}"#
        );
        std::fs::write(dir.join(format!("{id}.audit.json")), audit).unwrap();
        std::fs::write(dir.join(format!("{id}.v8.ctx.onnx")), b"stub").unwrap();
    }
    std::fs::write(dir.join("write.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_WIDTH}]}}}}"#)).unwrap();
    std::fs::write(dir.join("head_raw.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}},"v8_inputs":{{"x":[8,{LM_WIDTH}]}},"v8_outputs":{{"y":[8,{LM_VOCAB}]}}}}"#)).unwrap();
    std::fs::write(dir.join("head_raw.v8.ctx.onnx"), b"stub").unwrap();
    std::fs::write(dir.join("dspark_draft.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{LM_WIDTH}]}},"append_inputs":{{"taps_in":[1,{DSPARK_TAP_TOTAL_DIM}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#)).unwrap();
    std::fs::write(dir.join("dspark_draft.append.ctx.onnx"), b"stub").unwrap();
}

fn make_markov_blob() -> Vec<u8> {
    let mut mk_bytes = Vec::with_capacity(16 + 4 * LM_VOCAB);
    mk_bytes.extend_from_slice(crate::dspark::MARKOV_MAGIC);
    mk_bytes.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
    mk_bytes.extend_from_slice(&1u32.to_le_bytes());
    mk_bytes.resize(16 + 4 * LM_VOCAB, 0);
    mk_bytes
}

#[test]
fn ace_loaded_model_park_npu_releases_live_graph_handles_across_owners() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct LiveSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, live: Arc<AtomicUsize> }
    impl Drop for LiveSg {
        fn drop(&mut self) { self.live.fetch_sub(1, Ordering::SeqCst); }
    }
    impl CompiledSubgraph for LiveSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
            }
            Ok(())
        }
    }
    struct LiveBe { health: Arc<AccelBackendHealth>, live: Arc<AtomicUsize> }
    impl AccelBackend for LiveBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.live.fetch_add(1, Ordering::SeqCst);
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(LiveSg { id: id.to_string(), health: self.health.clone(), info, live: self.live.clone() }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_park_owners");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let live_a = Arc::new(AtomicUsize::new(0));
    let live_b = Arc::new(AtomicUsize::new(0));
    let dec = Arc::new(MockDec(Arc::new(AtomicUsize::new(0))));
    let owner_a = AceLoadedModel::new(Arc::new(AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(LiveBe { health: Arc::new(AccelBackendHealth::new()), live: live_a.clone() }),
        dec.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true))), "a");
    let owner_b = AceLoadedModel::new(Arc::new(AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(LiveBe { health: Arc::new(AccelBackendHealth::new()), live: live_b.clone() }),
        dec,
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true))), "b");
    let req = MusicRequest {
        prompt: SongPrompt { caption: "park test".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    // A -> park -> B -> park -> A
    owner_a.pipeline().generate_streaming(&req, &CancelToken::new(), &mut AceStreamHooks::new(&mut |_| {}, &mut |_| {})).unwrap();
    assert!(live_a.load(Ordering::SeqCst) > 0);
    owner_a.park_npu().unwrap();
    assert_eq!(owner_a.residency(), ResidencyState::Parked);
    assert_eq!(live_a.load(Ordering::SeqCst), 0);

    owner_b.pipeline().generate_streaming(&req, &CancelToken::new(), &mut AceStreamHooks::new(&mut |_| {}, &mut |_| {})).unwrap();
    assert!(live_b.load(Ordering::SeqCst) > 0);
    owner_b.park_npu().unwrap();
    assert_eq!(live_b.load(Ordering::SeqCst), 0);

    owner_a.activate_npu().unwrap();
    owner_a.pipeline().generate_streaming(&req, &CancelToken::new(), &mut AceStreamHooks::new(&mut |_| {}, &mut |_| {})).unwrap();
    assert!(live_a.load(Ordering::SeqCst) > 0);
    owner_a.park_npu().unwrap();
    assert_eq!(live_a.load(Ordering::SeqCst), 0);
}

#[test]
fn ephemeral_text_cache_miss_parks_resident_on_single_and_tight_dual_capacity() {
    use std::collections::HashSet;

    struct CapSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, active_groups: Arc<Mutex<HashSet<String>>>, group: String }
    impl Drop for CapSg {
        fn drop(&mut self) { self.active_groups.lock().unwrap().remove(&self.group); }
    }
    impl CompiledSubgraph for CapSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
            }
            Ok(())
        }
    }
    fn group_of(id: &str) -> &'static str {
        if id.starts_with("lyrics") { "lyrics" }
        else if id.starts_with("prompt") { "prompt" }
        else if id.starts_with("music") || id == "write" || id == "head" { "lm" }
        else { "flow" }
    }
    struct CapBe { health: Arc<AccelBackendHealth>, active_groups: Arc<Mutex<HashSet<String>>>, max_groups: usize }
    impl AccelBackend for CapBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let grp = group_of(id).to_string();
            let mut set = self.active_groups.lock().unwrap();
            if !set.contains(&grp) && set.len() >= self.max_groups {
                return Err(TtsError::Internal(format!("capacity exceeded ({}) opening {grp}", self.max_groups)));
            }
            set.insert(grp.clone());
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(CapSg { id: id.to_string(), health: self.health.clone(), info, active_groups: self.active_groups.clone(), group: grp }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_text_cap");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let mk_req = |c: &str| MusicRequest {
        prompt: SongPrompt { caption: c.into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };

    // 1. Tight dual-group capacity (max_groups=2: LM+DiT fits, LM+DiT+text fails -> parks LM+DiT, KEEPS dual_residency_enabled=true).
    let dual_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(CapBe { health: Arc::new(AccelBackendHealth::new()), active_groups: Arc::new(Mutex::new(HashSet::new())), max_groups: 2 }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    dual_pipe.generate_song(&mk_req("first station"), &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(dual_pipe.resident.lock().unwrap().dual_residency_enabled);
    dual_pipe.generate_song(&mk_req("second station"), &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(dual_pipe.resident.lock().unwrap().dual_residency_enabled);

    // 2. Single-group device (max_groups=1): falls back once, then proactively parks before text encoders on song 2.
    let single_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(CapBe { health: Arc::new(AccelBackendHealth::new()), active_groups: Arc::new(Mutex::new(HashSet::new())), max_groups: 1 }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    single_pipe.generate_song(&mk_req("first station"), &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(!single_pipe.resident.lock().unwrap().dual_residency_enabled);
    single_pipe.generate_song(&mk_req("second station"), &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(!single_pipe.resident.lock().unwrap().dual_residency_enabled);
}

#[test]
fn resident_slot_evicts_failed_and_poisoned_handles_and_recovers() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FlakySg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, music0_runs: Arc<AtomicUsize>, fail_first: bool }
    impl CompiledSubgraph for FlakySg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            if self.fail_first && self.id == "music0" && self.music0_runs.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err("transient NPU fault".into());
            }
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
            }
            Ok(())
        }
    }
    struct FlakyBe { health: Arc<AccelBackendHealth>, music0_opens: Arc<AtomicUsize>, music0_runs: Arc<AtomicUsize>, fail_first: bool }
    impl AccelBackend for FlakyBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            if id == "music0" { self.music0_opens.fetch_add(1, Ordering::SeqCst); }
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(FlakySg { id: id.to_string(), health: self.health.clone(), info, music0_runs: self.music0_runs.clone(), fail_first: self.fail_first }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_evict_poison");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let req = MusicRequest {
        prompt: SongPrompt { caption: "retry recover".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };

    // 1. Verify ResidentNpuGroups::matches rejects an explicitly poisoned Flash handle and reopens fresh.
    let opens = Arc::new(AtomicUsize::new(0));
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(FlakyBe { health: Arc::new(AccelBackendHealth::new()), music0_opens: opens.clone(), music0_runs: Arc::new(AtomicUsize::new(0)), fail_first: false }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let poisoned_h = Arc::new(AccelBackendHealth::new());
    poisoned_h.poison();
    let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
    let poisoned_flash = Flash::from_backend(
        Arc::new(FlakyBe { health: poisoned_h, music0_opens: Arc::new(AtomicUsize::new(0)), music0_runs: Arc::new(AtomicUsize::new(0)), fail_first: false }),
        &tmp.0, music::shard_ids(), perf_hint_from_env(), Some(exp), cfg.flat_layout, cfg.model_fp, Some((assets.model_fp(), assets.dims_tuple())),
    ).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    poisoned_flash.activate_npu().unwrap();
    assert!(!poisoned_flash.is_healthy());
    pipe.resident.lock().unwrap().lm = Some((music::shard_ids().iter().map(|s| s.to_string()).collect(), Arc::new(poisoned_flash)));
    assert!(!pipe.is_healthy());
    assert!(!ResidentNpuGroups::matches(&pipe.resident.lock().unwrap().lm, music::shard_ids()));
    pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(opens.load(Ordering::SeqCst), 1);
    assert!(pipe.is_healthy());

    // 2. Transient run error evicts failed resident slot immediately; retry opens a fresh healthy handle and succeeds.
    let runs = Arc::new(AtomicUsize::new(0));
    let t_opens = Arc::new(AtomicUsize::new(0));
    let (runs_f, opens_f) = (runs.clone(), t_opens.clone());
    let t_pipe = AceMusicPipeline::with_backend_factory_and_decoder(
        assets,
        tmp.0.clone(),
        cfg,
        Arc::new(move || {
            Arc::new(FlakyBe {
                health: Arc::new(AccelBackendHealth::new()),
                music0_opens: opens_f.clone(),
                music0_runs: runs_f.clone(),
                fail_first: true,
            })
        }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    assert!(t_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).is_err());
    assert!(t_pipe.resident.lock().unwrap().lm.is_none(), "failed resident LM slot must be evicted");
    assert_eq!(t_opens.load(Ordering::SeqCst), 1);
    assert!(t_pipe.is_healthy());
    let retry_song = t_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(!retry_song.pcm_stereo.is_empty());
    assert_eq!(t_opens.load(Ordering::SeqCst), 2);
    assert!(t_pipe.is_healthy());
}

#[test]
fn intra_song_step_until_on_step_drains_pcm_before_window_lm_finishes() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let tmp = crate::TempTestDir::new("pipe_lm_onstep");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x71; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
        &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
    ));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    write_dspark_test_audits(&tmp.0, &cfg);

    struct WaitSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        gate: Arc<(Mutex<bool>, Condvar)>,
        threshold_pos: usize,
        last_pos: usize,
        hit_last_pos: Arc<AtomicBool>,
        drained: Arc<AtomicBool>,
    }
    impl CompiledSubgraph for WaitSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            if self.id == "dspark_draft" && !outs.is_empty() {
                let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
                if pos >= self.threshold_pos {
                    if !self.drained.load(Ordering::SeqCst) {
                        let (mu, cv) = &*self.gate;
                        let deadline = std::time::Instant::now() + Duration::from_secs(10);
                        let mut g = mu.lock().unwrap();
                        while !*g {
                            let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else { break; };
                            g = cv.wait_timeout(g, rem).unwrap().0;
                        }
                        if pos < self.last_pos {
                            // Give debug-mode StereoIstft enough CPU budget across intermediate
                            // DSpark rounds (even on saturated 2-core CI runners) to enqueue
                            // Chunk #1 into pcm_rx so step_until's on_step() drains it before
                            // pos reaches last_pos; returns immediately once drained.
                            let round_idx = (pos - self.threshold_pos) / 8;
                            let backoff_ms = match round_idx {
                                0 => 100,
                                _ => 1500,
                            };
                            std::thread::sleep(Duration::from_millis(backoff_ms));
                        }
                    }
                    if pos >= self.last_pos {
                        self.hit_last_pos.store(true, Ordering::SeqCst);
                    }
                }
            }
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "y" if self.id == "head_raw" => { for r in 0..(o.data.len() / LM_VOCAB) { o.data[r * LM_VOCAB + 2] = 10.0; } }
                    "y" if self.id == "tail" => o.data.fill(0.1),
                    _ => {}
                }
            }
            Ok(())
        }
    }
    struct WaitBe {
        health: Arc<AccelBackendHealth>,
        gate: Arc<(Mutex<bool>, Condvar)>,
        threshold_pos: usize,
        last_pos: usize,
        hit_last_pos: Arc<AtomicBool>,
        drained: Arc<AtomicBool>,
    }
    impl AccelBackend for WaitBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(WaitSg {
                id: id.to_string(),
                health: self.health.clone(),
                info,
                gate: self.gate.clone(),
                threshold_pos: self.threshold_pos,
                last_pos: self.last_pos,
                hit_last_pos: self.hit_last_pos.clone(),
                drained: self.drained.clone(),
            }))
        }
    }
    struct NotifyDec(Arc<(Mutex<bool>, Condvar)>);
    impl LatentDecoder for NotifyDec {
        fn decode_128(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            out.fill(0.0);
            let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
            for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
            let (mu, cv) = &*self.0;
            *mu.lock().unwrap() = true;
            cv.notify_all();
            Ok(())
        }
    }

    let req = MusicRequest {
        prompt: SongPrompt { caption: "on step drain".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 8.8, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 5, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let prefix_len = prepare_song(&req.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap().lm_prefix_ids.len();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let hit_last_pos = Arc::new(AtomicBool::new(false));
    let drained_before_window_end = Arc::new(AtomicBool::new(false));
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(WaitBe {
            health: Arc::new(AccelBackendHealth::new()),
            gate: gate.clone(),
            threshold_pos: prefix_len + 184,
            last_pos: prefix_len + 208,
            hit_last_pos: hit_last_pos.clone(),
            drained: drained_before_window_end.clone(),
        }),
        Arc::new(NotifyDec(gate)),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let drained_cb = drained_before_window_end.clone();
    let mut noop_prog = |_| {};
    let mut on_pcm = |_: &[f32]| {
        if !hit_last_pos.load(Ordering::SeqCst) {
            drained_cb.store(true, Ordering::SeqCst);
        }
    };
    let info = pipe.generate_streaming(&req, &CancelToken::new(), &mut AceStreamHooks::new(&mut noop_prog, &mut on_pcm)).unwrap();
    assert_eq!(info.frames, 220);
    assert!(
        drained_before_window_end.load(Ordering::SeqCst),
        "expected GPU PCM chunk to drain inside DsparkSession::step_until before last LM round"
    );
}

#[test]
fn intra_song_early_eos_align_attn_and_reconciled_cancel() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct RollDsSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        eos_after_tokens: Option<usize>,
        prefix_len: usize,
        tail_calls: Arc<AtomicUsize>,
    }
    impl CompiledSubgraph for RollDsSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            if self.id == "tail" { self.tail_calls.fetch_add(1, Ordering::SeqCst); }
            let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "hidden_out" if self.id == "music5" => {
                        if let Some(eos_at) = self.eos_after_tokens {
                            let rows = o.data.len() / LM_WIDTH;
                            for r in 0..rows {
                                // Trigger EOS strictly via music5 hidden_out dot product with emb_eos (row 256, idx 0 = 2.0).
                                let tok_idx = (pos + r).saturating_sub(self.prefix_len);
                                if pos + r >= self.prefix_len && tok_idx >= eos_at {
                                    o.data[r * LM_WIDTH] = 50.0;
                                }
                            }
                        }
                    }
                    "y" if self.id == "head_raw" => {
                        for r in 0..(o.data.len() / LM_VOCAB) { o.data[r * LM_VOCAB + 2] = 10.0; }
                    }
                    "y" if self.id == "tail" => o.data.fill(0.05),
                    "align_attn" => {
                        let cols = o.dims[1] as usize;
                        let rows = o.dims[0] as usize;
                        for r in 0..rows {
                            let abs_p = pos + r;
                            let tok_idx = abs_p.saturating_sub(self.prefix_len);
                            let hi = if tok_idx >= 130 { 0.9 } else { 0.85 };
                            o.data[r * cols..(r + 1) * cols].fill(hi);
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
    }
    struct RollDsBe { health: Arc<AccelBackendHealth>, eos_after_tokens: Option<usize>, prefix_len: usize, tail_calls: Arc<AtomicUsize> }
    impl AccelBackend for RollDsBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(RollDsSg { id: id.to_string(), health: self.health.clone(), info, eos_after_tokens: self.eos_after_tokens, prefix_len: self.prefix_len, tail_calls: self.tail_calls.clone() }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_v3_eos256");
    let (cap, frames, pmax, lmax, budget, fp) = (1152, 256, 128, 128, 250, [0x88; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
        &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
    ));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 1, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    write_dspark_test_audits(&tmp.0, &cfg);

    // 1. Intra-song early EOS at 260 (520 target): streaming == monolithic bit-for-bit.
    let eos_req = MusicRequest {
        prompt: SongPrompt { caption: "early eos 256".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 20.8, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 42, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let prefix_len = prepare_song(&eos_req.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap().lm_prefix_ids.len();
    let eos_s_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(RollDsBe { health: Arc::new(AccelBackendHealth::new()), eos_after_tokens: Some(259), prefix_len, tail_calls: Arc::new(AtomicUsize::new(0)) }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let eos_m_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(RollDsBe { health: Arc::new(AccelBackendHealth::new()), eos_after_tokens: Some(259), prefix_len, tail_calls: Arc::new(AtomicUsize::new(0)) }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    eos_m_pipe.resident.lock().unwrap().dual_residency_enabled = false;
    let eos_s = eos_s_pipe.generate_song(&eos_req, &CancelToken::new(), &mut |_| {}).unwrap();
    let eos_m = eos_m_pipe.generate_song(&eos_req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(eos_s.frames, 260);
    assert_eq!(eos_s.pcm_stereo.len(), 260 * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS);
    assert_eq!(eos_s.music_tokens, eos_m.music_tokens);
    assert_eq!(eos_s.latents, eos_m.latents);
    assert_eq!(eos_s.pcm_stereo, eos_m.pcm_stereo);

    // 2. Intra-song DSpark early-EOS (520 target -> 260 emitted -> 10400 ms)
    //    with align_attn enabled and vocal lyrics: emits full timeline and suppresses callback on reconciled cancel.
    let cw = cfg.ctrl_width().unwrap();
    let (gr, tr) = (crate::dspark::DSPARK_GDN_ROWS_PER_SHARD, crate::dspark::DSPARK_TRACE_ROWS_PER_SHARD);
    std::fs::write(tmp.0.join("music4.audit.json"), format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256],"align_attn":[1,256]}},"v8_inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256],"tap_out":[8,{LM_WIDTH}],"gdn_trace":[{tr},128],"align_attn":[8,256]}}}}"#
    )).unwrap();
    let al_cfg = AceConfig {
        align_attn: Some(crate::config::AlignAttnMeta { shard: "music4".into(), prefix_cap: 256, lookahead_ms: 0, blank_prob: 0.20 }),
        ..cfg
    };
    let al_req = MusicRequest {
        prompt: SongPrompt { lyrics: "[Chorus]\nHello world\nShine bright".into(), ..eos_req.prompt.clone() },
        ..eos_req
    };
    let al_prefix_len = prepare_song(&al_req.prompt, assets.tokenizer(), assets.special_tokens(), &al_cfg, cap).unwrap().lm_prefix_ids.len();
    let al_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), al_cfg.clone(),
        Arc::new(RollDsBe { health: Arc::new(AccelBackendHealth::new()), eos_after_tokens: Some(259), prefix_len: al_prefix_len, tail_calls: Arc::new(AtomicUsize::new(0)) }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));

    let mut hook_tl = None;
    let mut on_al = |tl: Option<&voice_align::lyric_align::LyricAlignmentTimeline>| hook_tl = tl.cloned();
    let mut al_pcm = Vec::new();
    let mut on_al_pcm = |c: &[f32]| al_pcm.extend_from_slice(c);
    let mut noop_al_prog = |_| {};
    let al_info = al_pipe.generate_streaming(
        &al_req, &CancelToken::new(),
        &mut AceStreamHooks::new(&mut noop_al_prog, &mut on_al_pcm).with_lyric_alignment(&mut on_al),
    ).unwrap();
    assert_eq!(al_info.frames, 260);
    assert_eq!(al_pcm.len(), 260 * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS);
    let tl = al_info.lyric_alignment.expect("intra-song lyric_alignment present");
    assert_eq!(hook_tl.as_ref(), Some(&tl));
    assert_eq!(tl.duration_ms, 10_400);
    assert_eq!(tl.lines.len(), 2);
    for l in tl.lines.iter().filter(|l| l.sung) {
        assert!(l.start_ms < l.end_ms && l.end_ms <= 10_400);
        for w in &l.words {
            assert!(l.start_ms <= w.start_ms && w.start_ms < w.end_ms && w.end_ms <= l.end_ms);
        }
    }

    // Cancel inside the reconciled final LM progress callback (260 == 260):
    // window 1 may emit an incremental snapshot BEFORE cancel, and ZERO callbacks fire after cancel.
    let cancel_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), al_cfg.clone(),
        Arc::new(RollDsBe { health: Arc::new(AccelBackendHealth::new()), eos_after_tokens: Some(259), prefix_len: al_prefix_len, tail_calls: Arc::new(AtomicUsize::new(0)) }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let cancel_tok = CancelToken::new();
    let cancel_tok_obs = cancel_tok.clone();
    let mut saw_reconciled = false;
    let mut pre_cancel_al_calls = 0usize;
    let mut fired_after_cancel = false;
    let mut on_cancel_al = |_: Option<&voice_align::lyric_align::LyricAlignmentTimeline>| {
        if cancel_tok_obs.is_cancelled() {
            fired_after_cancel = true;
        } else {
            pre_cancel_al_calls += 1;
        }
    };
    let mut on_cancel_prog = |p: MusicProgress| {
        if p.stage == MusicStage::ComposingLm && p.current == 260 && p.total == 260 {
            saw_reconciled = true;
            cancel_tok.cancel();
        }
    };
    let mut noop_cancel_pcm = |_: &[f32]| {};
    let cancel_res = cancel_pipe.generate_streaming(
        &al_req, &cancel_tok,
        &mut AceStreamHooks::new(&mut on_cancel_prog, &mut noop_cancel_pcm).with_lyric_alignment(&mut on_cancel_al),
    );
    assert!(saw_reconciled, "expected reconciled ComposingLm progress 260 == 260");
    assert!(matches!(cancel_res, Err(TtsError::Cancelled)));
    assert!(pre_cancel_al_calls >= 1, "expected incremental snapshot on window 1 before cancel");
    assert!(!fired_after_cancel, "on_lyric_alignment must NOT fire after cancel at 260 == 260");
}

#[test]
fn intra_song_incremental_lyric_alignment_skips_intro_updates_per_window_and_finalizes() {
    use std::sync::atomic::AtomicUsize;

    struct IncAlignSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        eos_after_tokens: usize,
        prefix_len: usize,
        line0_cols: Vec<usize>,
        line1_cols: Vec<usize>,
        win2_end: usize,
        cancel_at_frame: Option<(usize, CancelToken)>,
    }
    impl CompiledSubgraph for IncAlignSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "hidden_out" if self.id == "music5" => {
                        let rows = o.data.len() / LM_WIDTH;
                        for r in 0..rows {
                            let tok_idx = (pos + r).saturating_sub(self.prefix_len);
                            if pos + r >= self.prefix_len && tok_idx >= self.eos_after_tokens {
                                o.data[r * LM_WIDTH] = 50.0;
                            }
                        }
                    }
                    "y" if self.id == "head_raw" => {
                        for r in 0..(o.data.len() / LM_VOCAB) { o.data[r * LM_VOCAB + 2] = 10.0; }
                    }
                    "y" if self.id == "tail" => o.data.fill(0.05),
                    "align_attn" => {
                        let cols = o.dims[1] as usize;
                        let rows = o.dims[0] as usize;
                        for r in 0..rows {
                            let abs_p = pos + r;
                            let tok_idx = abs_p.saturating_sub(self.prefix_len);
                            if let Some((cf, ref tok)) = self.cancel_at_frame {
                                if tok_idx >= cf {
                                    tok.cancel();
                                }
                            }
                            // Window 1 (0..256): pure intro -> all zeros.
                            // Window 2 (256..win2_end): line 0 active only.
                            // Window 3 (win2_end..): line 1 active.
                            if (256..self.win2_end).contains(&tok_idx) && !self.line0_cols.is_empty() {
                                let span = self.win2_end.saturating_sub(256).max(1);
                                let k = ((tok_idx - 256) * self.line0_cols.len()) / span;
                                let c = self.line0_cols[k.min(self.line0_cols.len() - 1)];
                                o.data[r * cols + c] = 0.95;
                            } else if tok_idx >= self.win2_end && !self.line1_cols.is_empty() {
                                let span = self.eos_after_tokens.saturating_sub(self.win2_end).max(1);
                                let k = ((tok_idx - self.win2_end) * self.line1_cols.len()) / span;
                                let c = self.line1_cols[k.min(self.line1_cols.len() - 1)];
                                o.data[r * cols + c] = 0.95;
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
    }
    struct IncAlignBe {
        health: Arc<AccelBackendHealth>,
        eos_after_tokens: usize,
        prefix_len: usize,
        line0_cols: Vec<usize>,
        line1_cols: Vec<usize>,
        win2_end: usize,
        cancel_at_frame: Option<(usize, CancelToken)>,
    }
    impl AccelBackend for IncAlignBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(IncAlignSg {
                id: id.to_string(),
                health: self.health.clone(),
                info,
                eos_after_tokens: self.eos_after_tokens,
                prefix_len: self.prefix_len,
                line0_cols: self.line0_cols.clone(),
                line1_cols: self.line1_cols.clone(),
                win2_end: self.win2_end,
                cancel_at_frame: self.cancel_at_frame.clone(),
            }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_v3_inc_align");
    let (cap, frames, pmax, lmax, budget, fp) = (1152, 256, 128, 128, 250, [0x99; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
        &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
    ));
    let base_cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 1, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None,
        align_attn: Some(crate::config::AlignAttnMeta { shard: "music4".into(), prefix_cap: 256, lookahead_ms: 0, blank_prob: 0.20 }),
        render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &base_cfg);
    write_dspark_test_audits(&tmp.0, &base_cfg);
    let cw = base_cfg.ctrl_width().unwrap();
    let (gr, tr) = (crate::dspark::DSPARK_GDN_ROWS_PER_SHARD, crate::dspark::DSPARK_TRACE_ROWS_PER_SHARD);
    std::fs::write(tmp.0.join("music4.audit.json"), format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256],"align_attn":[1,256]}},"v8_inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256],"tap_out":[8,{LM_WIDTH}],"gdn_trace":[{tr},128],"align_attn":[8,256]}}}}"#
    )).unwrap();

    // 700 target frames with EOS at 580 -> 3 windows (0..256, 256..win2_end, win2_end..580).
    let win2_end = 256 - super::flow::window_overlap(256) + 256;
    let req = MusicRequest {
        prompt: SongPrompt { caption: "inc align".into(), lyrics: "[Chorus]\nHello world\nShine bright".into(), max_duration_secs: None, duration_secs: 28.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 7, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let prep = prepare_song(&req.prompt, assets.tokenizer(), assets.special_tokens(), &base_cfg, cap).unwrap();
    let la = prep.lyric_align.expect("prepared lyric alignment");
    let line0_cols: Vec<usize> = la.prefix_token_indices[la.lines[0].token_start..la.lines[0].token_end].to_vec();
    let line1_cols: Vec<usize> = la.prefix_token_indices[la.lines[1].token_start..la.lines[1].token_end].to_vec();
    let prefix_len = prep.lm_prefix_ids.len();

    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), base_cfg.clone(),
        Arc::new(IncAlignBe {
            health: Arc::new(AccelBackendHealth::new()),
            eos_after_tokens: 579,
            prefix_len,
            line0_cols: line0_cols.clone(),
            line1_cols: line1_cols.clone(),
            win2_end,
            cancel_at_frame: None,
        }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));

    let mut emitted: Vec<voice_align::lyric_align::LyricAlignmentTimeline> = Vec::new();
    let mut on_al = |tl: Option<&voice_align::lyric_align::LyricAlignmentTimeline>| {
        if let Some(t) = tl {
            emitted.push(t.clone());
        }
    };
    let mut noop_prog = |_| {};
    let mut noop_pcm = |_: &[f32]| {};
    let info = pipe.generate_streaming(
        &req, &CancelToken::new(),
        &mut AceStreamHooks::new(&mut noop_prog, &mut noop_pcm).with_lyric_alignment(&mut on_al),
    ).unwrap();
    assert_eq!(info.frames, 580);
    let final_tl = info.lyric_alignment.expect("final lyric_alignment present");
    assert_eq!(emitted.len(), 2, "expected 1 incremental snapshot (win 2) + 1 final timeline (win 3), got {}", emitted.len());
    // Window 1 (<= 256 frames = 10240 ms) is pure intro and must NEVER be emitted.
    assert!(
        emitted.iter().all(|tl| tl.duration_ms > 256 * 40),
        "pure-intro window 1 must not emit alignment: {:?}",
        emitted.iter().map(|t| t.duration_ms).collect::<Vec<_>>()
    );
    // First emitted snapshot is partial: line 0 sung, line 1 unsung, shorter than final song.
    let first = &emitted[0];
    assert!(first.duration_ms < final_tl.duration_ms);
    assert!(first.lines[0].sung);
    assert!(!first.lines[1].sung);
    // Final emitted callback matches authoritative returned timeline with both lines sung.
    assert_eq!(emitted.last().unwrap(), &final_tl);
    assert_eq!(final_tl.duration_ms, 580 * 40);
    assert!(final_tl.lines[0].sung && final_tl.lines[1].sung);

    // Cancel during window 2 vocal generation -> returns Cancelled without emitting any alignment.
    let cancel_tok = CancelToken::new();
    let cancel_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), base_cfg,
        Arc::new(IncAlignBe {
            health: Arc::new(AccelBackendHealth::new()),
            eos_after_tokens: 579,
            prefix_len,
            line0_cols,
            line1_cols,
            win2_end,
            cancel_at_frame: Some((300, cancel_tok.clone())),
        }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let mut cancel_emits = 0usize;
    let mut on_cancel_al = |_: Option<&voice_align::lyric_align::LyricAlignmentTimeline>| cancel_emits += 1;
    let mut noop_prog2 = |_| {};
    let mut noop_pcm2 = |_: &[f32]| {};
    let cancel_res = cancel_pipe.generate_streaming(
        &req, &cancel_tok,
        &mut AceStreamHooks::new(&mut noop_prog2, &mut noop_pcm2).with_lyric_alignment(&mut on_cancel_al),
    );
    assert!(matches!(cancel_res, Err(TtsError::Cancelled)));
    assert_eq!(cancel_emits, 0, "cancelled run must not emit lyric alignment");
}

#[test]
fn intra_song_finish_none_retracts_previously_emitted_snapshot() {
    use std::sync::atomic::AtomicUsize;

    struct CorruptLaterSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        eos_after_tokens: usize,
        prefix_len: usize,
        line0_cols: Vec<usize>,
    }
    impl CompiledSubgraph for CorruptLaterSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "hidden_out" if self.id == "music5" => {
                        let rows = o.data.len() / LM_WIDTH;
                        for r in 0..rows {
                            let tok_idx = (pos + r).saturating_sub(self.prefix_len);
                            if pos + r >= self.prefix_len && tok_idx >= self.eos_after_tokens {
                                o.data[r * LM_WIDTH] = 50.0;
                            }
                        }
                    }
                    "y" if self.id == "head_raw" => {
                        for r in 0..(o.data.len() / LM_VOCAB) { o.data[r * LM_VOCAB + 2] = 10.0; }
                    }
                    "y" if self.id == "tail" => o.data.fill(0.05),
                    "align_attn" => {
                        let cols = o.dims[1] as usize;
                        let rows = o.dims[0] as usize;
                        for r in 0..rows {
                            let tok_idx = (pos + r).saturating_sub(self.prefix_len);
                            if tok_idx < 256 && !self.line0_cols.is_empty() {
                                let k = (tok_idx * self.line0_cols.len()) / 256;
                                let c = self.line0_cols[k.min(self.line0_cols.len() - 1)];
                                o.data[r * cols + c] = 0.95;
                            } else if tok_idx >= 280 {
                                // Out-of-range attention prob forces final decode_lyric_alignment() -> Err -> None.
                                o.data[r * cols..(r + 1) * cols].fill(1.5);
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
    }
    struct CorruptLaterBe {
        health: Arc<AccelBackendHealth>,
        eos_after_tokens: usize,
        prefix_len: usize,
        line0_cols: Vec<usize>,
    }
    impl AccelBackend for CorruptLaterBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(CorruptLaterSg {
                id: id.to_string(),
                health: self.health.clone(),
                info,
                eos_after_tokens: self.eos_after_tokens,
                prefix_len: self.prefix_len,
                line0_cols: self.line0_cols.clone(),
            }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_v3_align_retract");
    let (cap, frames, pmax, lmax, budget, fp) = (1152, 256, 128, 128, 250, [0xA1; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
        &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
    ));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 1, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None,
        align_attn: Some(crate::config::AlignAttnMeta { shard: "music4".into(), prefix_cap: 256, lookahead_ms: 0, blank_prob: 0.20 }),
        render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    write_dspark_test_audits(&tmp.0, &cfg);
    let cw = cfg.ctrl_width().unwrap();
    let (gr, tr) = (crate::dspark::DSPARK_GDN_ROWS_PER_SHARD, crate::dspark::DSPARK_TRACE_ROWS_PER_SHARD);
    std::fs::write(tmp.0.join("music4.audit.json"), format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256],"align_attn":[1,256]}},"v8_inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256],"tap_out":[8,{LM_WIDTH}],"gdn_trace":[{tr},128],"align_attn":[8,256]}}}}"#
    )).unwrap();

    let req = MusicRequest {
        prompt: SongPrompt { caption: "retract".into(), lyrics: "[Chorus]\nHello world\nShine bright".into(), max_duration_secs: None, duration_secs: 20.8, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 7, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let prep = prepare_song(&req.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap();
    let la = prep.lyric_align.expect("prepared lyric alignment");
    let line0_cols: Vec<usize> = la.prefix_token_indices[la.lines[0].token_start..la.lines[0].token_end].to_vec();
    let prefix_len = prep.lm_prefix_ids.len();

    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(CorruptLaterBe {
            health: Arc::new(AccelBackendHealth::new()),
            eos_after_tokens: 320,
            prefix_len,
            line0_cols,
        }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));

    let mut events: Vec<Option<voice_align::lyric_align::LyricAlignmentTimeline>> = Vec::new();
    let mut on_al = |tl: Option<&voice_align::lyric_align::LyricAlignmentTimeline>| events.push(tl.cloned());
    let mut noop_prog = |_| {};
    let mut noop_pcm = |_: &[f32]| {};
    let out = pipe.generate_streaming(
        &req, &CancelToken::new(),
        &mut AceStreamHooks::new(&mut noop_prog, &mut noop_pcm).with_lyric_alignment(&mut on_al),
    ).unwrap();
    assert!(out.lyric_alignment.is_none(), "corrupted final finish() must return None");
    assert_eq!(events.len(), 2, "expected [Some(partial), None], got {} events", events.len());
    let partial = events[0].as_ref().expect("window 1 snapshot must emit Some(partial)");
    assert!(partial.lines.iter().any(|l| l.sung));
    assert!(events[1].is_none(), "final None must retract previously published partial snapshot");
}

#[test]
fn intra_song_early_eos_at_boundary_and_mid_window_reconciles_nfe_progress() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct EosDsSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, eos_at: usize, prefix_len: usize, tail_calls: Arc<AtomicUsize> }
    impl CompiledSubgraph for EosDsSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            if self.id == "tail" { self.tail_calls.fetch_add(1, Ordering::SeqCst); }
            let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "hidden_out" if self.id == "music5" => {
                        let rows = o.data.len() / LM_WIDTH;
                        for r in 0..rows {
                            let tok_idx = (pos + r).saturating_sub(self.prefix_len);
                            if pos + r >= self.prefix_len && tok_idx >= self.eos_at {
                                o.data[r * LM_WIDTH] = 50.0;
                            }
                        }
                    }
                    "y" if self.id == "head_raw" => {
                        for r in 0..(o.data.len() / LM_VOCAB) { o.data[r * LM_VOCAB + 2] = 10.0; }
                    }
                    "y" if self.id == "tail" => o.data.fill(0.05),
                    _ => {}
                }
            }
            Ok(())
        }
    }
    struct EosDsBe { health: Arc<AccelBackendHealth>, eos_at: usize, prefix_len: usize, tail_calls: Arc<AtomicUsize> }
    impl AccelBackend for EosDsBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(EosDsSg { id: id.to_string(), health: self.health.clone(), info, eos_at: self.eos_at, prefix_len: self.prefix_len, tail_calls: self.tail_calls.clone() }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_v3_eos_nfe");
    let (cap, frames, pmax, lmax, budget, fp) = (1152, 256, 128, 128, 250, [0x99; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
        &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
    ));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 1, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    write_dspark_test_audits(&tmp.0, &cfg);

    let req = MusicRequest {
        prompt: SongPrompt { caption: "early eos nfe".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 30.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 7, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let prefix_len = prepare_song(&req.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap().lm_prefix_ids.len();

    // 1. EOS right at 256 tokens (exact window boundary, 0 new tokens for Window 2):
    //    Only 1 window (2 NFE tail calls for dit_steps=1 + RK2 midpoint), no extra DiT window!
    let tails_b = Arc::new(AtomicUsize::new(0));
    let pipe_b = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(EosDsBe { health: Arc::new(AccelBackendHealth::new()), eos_at: 255, prefix_len, tail_calls: tails_b.clone() }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let mut flow_b = Vec::new();
    let song_b = pipe_b.generate_song(&req, &CancelToken::new(), &mut |p| {
        if p.stage == MusicStage::RenderingFlow { flow_b.push((p.current, p.total)); }
    }).unwrap();
    assert_eq!(song_b.frames, 256);
    assert_eq!(tails_b.load(Ordering::SeqCst), 2, "must NOT run a redundant second DiT window at exact 256 boundary");
    let last_b = flow_b.last().copied().unwrap();
    assert_eq!(last_b, (2, 2));

    // 2. Early EOS at 300/750 -> 2 windows total, RenderingFlow reconciles to exact (4, 4).
    let tails_m = Arc::new(AtomicUsize::new(0));
    let pipe_m = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(EosDsBe { health: Arc::new(AccelBackendHealth::new()), eos_at: 299, prefix_len, tail_calls: tails_m.clone() }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let mut flow_m = Vec::new();
    let song_m = pipe_m.generate_song(&req, &CancelToken::new(), &mut |p| {
        if p.stage == MusicStage::RenderingFlow { flow_m.push((p.current, p.total)); }
    }).unwrap();
    assert_eq!(song_m.frames, 300);
    assert_eq!(tails_m.load(Ordering::SeqCst), 4);
    let last_m = flow_m.last().copied().unwrap();
    assert_eq!(last_m, (4, 4));
}

#[test]
fn warmup_populates_text_cache_and_dual_resident_groups_and_honors_fallback_and_cancel() {
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::Ordering;

    let tmp = crate::TempTestDir::new("pipe_warmup");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x44; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);

    struct TrackSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, active: Arc<Mutex<HashSet<String>>> }
    impl Drop for TrackSg { fn drop(&mut self) { self.active.lock().unwrap().remove(&self.id); } }
    impl CompiledSubgraph for TrackSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
            }
            Ok(())
        }
    }
    struct TrackBe {
        health: Arc<AccelBackendHealth>,
        open_counts: Arc<Mutex<HashMap<String, usize>>>,
        active: Arc<Mutex<HashSet<String>>>,
        fail_dit: bool,
    }
    impl AccelBackend for TrackBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            if self.fail_dit && id == "dit0" {
                return Err(TtsError::Internal("simulated flow open failure".into()));
            }
            *self.open_counts.lock().unwrap().entry(id.to_string()).or_insert(0) += 1;
            self.active.lock().unwrap().insert(id.to_string());
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(TrackSg { id: id.to_string(), health: self.health.clone(), info, active: self.active.clone() }))
        }
    }

    let req = MusicRequest {
        prompt: SongPrompt { caption: "warm study piano".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(84), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };

    // 1. Warmup populates text_cache + dual-resident LM/Flow; subsequent generate_song opens 0 subgraphs & skips text encode.
    let (counts, active, dec_calls) = (Arc::new(Mutex::new(HashMap::new())), Arc::new(Mutex::new(HashSet::new())), Arc::new(std::sync::atomic::AtomicUsize::new(0)));
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(TrackBe { health: Arc::new(AccelBackendHealth::new()), open_counts: counts.clone(), active, fail_dit: false }),
        Arc::new(MockDec(dec_calls.clone())),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    pipe.warmup(&req, &CancelToken::new()).unwrap();
    assert_eq!(dec_calls.load(Ordering::SeqCst), 0);
    let after_warmup = counts.lock().unwrap().clone();
    assert_eq!(after_warmup.get("lyrics0").copied(), Some(1));
    assert_eq!(after_warmup.get("prompt0").copied(), Some(1));
    assert_eq!(after_warmup.get("music0").copied(), Some(1));
    assert_eq!(after_warmup.get("dit0").copied(), Some(1));

    let song = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(song.timings.text_ms, 0.0);
    assert_eq!(*counts.lock().unwrap(), after_warmup, "subsequent generate_song must open 0 subgraphs");

    // 2. Cancelled warmup returns Err(Cancelled) and opens nothing.
    let c_counts = Arc::new(Mutex::new(HashMap::new()));
    let c_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(TrackBe { health: Arc::new(AccelBackendHealth::new()), open_counts: c_counts.clone(), active: Arc::new(Mutex::new(HashSet::new())), fail_dit: false }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let tok = CancelToken::new();
    tok.cancel();
    assert!(matches!(c_pipe.warmup(&req, &tok), Err(TtsError::Cancelled)));
    assert!(c_counts.lock().unwrap().is_empty());

    // 3. Flow failure during warmup after LM opened stays non-fatal, keeps LM resident,
    //    and preserves `dual_residency_enabled` so transient failures never cripple dual residency.
    let f_counts = Arc::new(Mutex::new(HashMap::new()));
    let f_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(TrackBe { health: Arc::new(AccelBackendHealth::new()), open_counts: f_counts.clone(), active: Arc::new(Mutex::new(HashSet::new())), fail_dit: true }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    assert!(f_pipe.warmup(&req, &CancelToken::new()).is_ok());
    assert_eq!(f_counts.lock().unwrap().get("music0").copied(), Some(1));
    {
        let g = f_pipe.resident.lock().unwrap();
        assert!(g.lm.is_some(), "LM must remain resident when speculative Flow warmup fails");
        assert!(g.flow.is_none(), "Flow must remain empty after open failure");
        assert!(g.dual_residency_enabled, "speculative Flow warmup failure must NOT disable dual_residency_enabled");
    }
}

#[test]
fn resident_cancel_reuses_healthy_sessions_and_health_visible_during_inference_and_poison_park() {
    use std::collections::{HashMap, HashSet};

    struct HealthTrackSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, active: Arc<Mutex<HashSet<String>>> }
    impl Drop for HealthTrackSg { fn drop(&mut self) { self.active.lock().unwrap().remove(&self.id); } }
    impl CompiledSubgraph for HealthTrackSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
            }
            Ok(())
        }
    }
    struct HealthTrackBe {
        health: Arc<AccelBackendHealth>,
        open_counts: Arc<Mutex<HashMap<String, usize>>>,
        active: Arc<Mutex<HashSet<String>>>,
    }
    impl AccelBackend for HealthTrackBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            *self.open_counts.lock().unwrap().entry(id.to_string()).or_insert(0) += 1;
            self.active.lock().unwrap().insert(id.to_string());
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(HealthTrackSg { id: id.to_string(), health: self.health.clone(), info, active: self.active.clone() }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_cancel_reuse_health");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x45; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let req = MusicRequest {
        prompt: SongPrompt { caption: "cancel reuse".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 2, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };

    // 1. Cancelled song keeps healthy resident LM & Flow; next song opens 0 extra subgraphs.
    let (counts, active, health) = (
        Arc::new(Mutex::new(HashMap::new())),
        Arc::new(Mutex::new(HashSet::new())),
        Arc::new(AccelBackendHealth::new()),
    );
    let pipe = Arc::new(AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(HealthTrackBe { health: health.clone(), open_counts: counts.clone(), active: active.clone() }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true)));
    pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    let after_first = counts.lock().unwrap().clone();
    assert_eq!(after_first.get("music0").copied(), Some(1));
    assert_eq!(after_first.get("dit0").copied(), Some(1));

    let c_tok = CancelToken::new();
    let err = pipe.generate_song(&req, &c_tok, &mut |p| {
        if p.stage == MusicStage::RenderingFlow && p.current >= 1 {
            c_tok.cancel();
        }
    });
    assert!(matches!(err, Err(TtsError::Cancelled)));
    assert!(pipe.resident.lock().unwrap().lm.is_some());
    assert!(pipe.resident.lock().unwrap().flow.is_some());

    pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(*counts.lock().unwrap(), after_first, "cancelled song must not evict healthy resident LM/Flow");

    // 1b. Cancellation mid-stateful-step (ComposingLm) also retains healthy resident LM & Flow,
    //     and direct park_resident_npu() from callback returns busy Err without deadlocking.
    let lm_cancel = CancelToken::new();
    let mut saw_park_busy_in_cb = false;
    let lm_err = pipe.generate_song(&req, &lm_cancel, &mut |p| {
        if p.stage == MusicStage::ComposingLm && !saw_park_busy_in_cb {
            saw_park_busy_in_cb = pipe.park_resident_npu().is_err();
            lm_cancel.cancel();
        }
    });
    assert!(saw_park_busy_in_cb, "park_resident_npu must fail fast as busy inside active callback");
    assert!(matches!(lm_err, Err(TtsError::Cancelled)));
    assert!(pipe.resident.lock().unwrap().lm.is_some());
    assert!(pipe.resident.lock().unwrap().flow.is_some());
    pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(*counts.lock().unwrap(), after_first, "mid-LM cancel must not evict healthy resident LM/Flow");

    // 2. is_healthy() observes a poisoned resident Flash *during active inference* (no lock held).
    //    Poison only the slot's Flash health (not backend_override) to prove resident inspection works.
    let slot_health = Arc::new(AccelBackendHealth::new());
    let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
    let separate_flash = Arc::new(Flash::from_backend(
        Arc::new(HealthTrackBe { health: slot_health.clone(), open_counts: Arc::new(Mutex::new(HashMap::new())), active: active.clone() }),
        &tmp.0, music::shard_ids(), perf_hint_from_env(), Some(exp), cfg.flat_layout, cfg.model_fp, Some((assets.model_fp(), assets.dims_tuple())),
    ).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true))));
    separate_flash.activate_npu().unwrap();
    pipe.resident.lock().unwrap().lm = Some((music::shard_ids().iter().map(|s| s.to_string()).collect(), separate_flash));
    let mut saw_unhealthy = false;
    let _ = pipe.generate_song(&req, &CancelToken::new(), &mut |p| {
        if p.stage == MusicStage::ComposingLm && !saw_unhealthy {
            slot_health.poison();
            saw_unhealthy = !pipe.is_healthy();
        }
    });
    assert!(saw_unhealthy, "is_healthy() must observe poisoned resident Flash during active inference");

    // 3. park_resident_npu() recovers a poisoned resident mutex and frees all active subgraphs.
    let p_poison = pipe.clone();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _g = p_poison.resident.lock().unwrap();
        panic!("simulated poison");
    }));
    assert!(pipe.resident.is_poisoned());
    pipe.park_resident_npu().unwrap();
    assert!(pipe.resident.lock().unwrap_or_else(|e| e.into_inner()).lm.is_none());
    assert!(pipe.resident.lock().unwrap_or_else(|e| e.into_inner()).flow.is_none());
    assert!(active.lock().unwrap().is_empty(), "park_resident_npu must release CDSP subgraphs even when mutex is poisoned");
    let _ = health;

    // 4. PrioritizedDecoder checks cancel right after inner.decode_128 returns Ok.
    struct CancellingDec(CancelToken);
    impl LatentDecoder for CancellingDec {
        fn decode_128(&self, _lat: &[f32], _out: &mut [f32]) -> Result<(), TtsError> {
            self.0.cancel();
            Ok(())
        }
    }
    let dec_cancel = CancelToken::new();
    let gate = Arc::new(GpuDecodeGate::new());
    let pri = PrioritizedDecoder {
        inner: Arc::new(CancellingDec(dec_cancel.clone())),
        ticket: gate.allocate_ticket(),
        seg_id: 1,
        gate,
        cancel: dec_cancel,
        local_cancel: CancelToken::new(),
    };
    let mut spec_out = vec![0.0f32; 8];
    assert!(matches!(
        pri.decode_128(&vec![0.0f32; DECODER_CHUNK_FRAMES * LATENT_DIM], &mut spec_out),
        Err(TtsError::Cancelled)
    ));
}

#[test]
fn park_resident_npu_busy_during_blocked_open_and_shared_health_poison_rejects_warmup() {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct SharedSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        poison_on_music0_run: Arc<AtomicBool>,
    }
    impl CompiledSubgraph for SharedSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            if self.id == "music0" && self.poison_on_music0_run.swap(false, Ordering::SeqCst) {
                self.health.poison();
                return Err("simulated fatal shared HTP fault".into());
            }
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
            }
            Ok(())
        }
    }
    struct SharedBe {
        health: Arc<AccelBackendHealth>,
        poison_on_music0_run: Arc<AtomicBool>,
        block_dit0_open: Arc<AtomicBool>,
        dit0_entered: Arc<(Mutex<bool>, Condvar)>,
        dit0_release: Arc<(Mutex<bool>, Condvar)>,
    }
    impl AccelBackend for SharedBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            if id == "dit0" && self.block_dit0_open.swap(false, Ordering::SeqCst) {
                {
                    let (mu, cv) = &*self.dit0_entered;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
                let (mu, cv) = &*self.dit0_release;
                let mut g = mu.lock().unwrap();
                while !*g { g = cv.wait(g).unwrap(); }
            }
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(SharedSg { id: id.to_string(), health: self.health.clone(), info, poison_on_music0_run: self.poison_on_music0_run.clone() }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_park_busy_shared_poison");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x46; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let req = MusicRequest {
        prompt: SongPrompt { caption: "shared health test".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 4, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };

    let shared_health = Arc::new(AccelBackendHealth::new());
    let poison_flag = Arc::new(AtomicBool::new(false));
    let block_dit = Arc::new(AtomicBool::new(true));
    let dit_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let dit_release = Arc::new((Mutex::new(false), Condvar::new()));
    let pipe = Arc::new(AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(SharedBe {
            health: shared_health.clone(),
            poison_on_music0_run: poison_flag.clone(),
            block_dit0_open: block_dit,
            dit0_entered: dit_entered.clone(),
            dit0_release: dit_release.clone(),
        }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true)));

    // 1. Direct park_resident_npu() during blocked Flow open inside warmup() fails as busy
    //    without racing or detaching LM; warmup() completes with both LM & Flow resident.
    let p_warm = pipe.clone();
    let r_warm = req.clone();
    let warm_th = std::thread::spawn(move || p_warm.warmup(&r_warm, &CancelToken::new()));
    {
        let (mu, cv) = &*dit_entered;
        let mut g = mu.lock().unwrap();
        while !*g { g = cv.wait(g).unwrap(); }
    }
    assert!(pipe.park_resident_npu().is_err(), "park_resident_npu must fail while warmup holds npu_gate");
    {
        let (mu, cv) = &*dit_release;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    warm_th.join().unwrap().unwrap();
    assert!(pipe.resident.lock().unwrap().lm.is_some());
    assert!(pipe.resident.lock().unwrap().flow.is_some());

    // 2. Single-slot failure poisoning shared AccelBackendHealth evicts BOTH LM and sibling Flow,
    //    and subsequent same-request warmup() (text-cache hit) returns Err without republishing.
    poison_flag.store(true, Ordering::SeqCst);
    assert!(pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).is_err());
    assert!(shared_health.is_poisoned());
    {
        let g = pipe.resident.lock().unwrap();
        assert!(g.lm.is_none(), "poisoned LM must be evicted");
        assert!(g.flow.is_none(), "unhealthy sibling Flow sharing poisoned health must also be evicted");
    }
    assert!(pipe.warmup(&req, &CancelToken::new()).is_err(), "warmup with text-cache hit must reject poisoned backend");
    {
        let g = pipe.resident.lock().unwrap();
        assert!(g.lm.is_none());
        assert!(g.flow.is_none());
    }
}

#[test]
fn park_holds_npu_gate_through_drop_and_ephemeral_poison_evicts_residents() {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct TeardownSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        block_drop: Arc<AtomicBool>,
        drop_entered: Arc<(Mutex<bool>, Condvar)>,
        drop_release: Arc<(Mutex<bool>, Condvar)>,
        poison_lyrics0_run: Arc<AtomicBool>,
    }
    impl Drop for TeardownSg {
        fn drop(&mut self) {
            if self.id == "music0" && self.block_drop.swap(false, Ordering::SeqCst) {
                {
                    let (mu, cv) = &*self.drop_entered;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
                let (mu, cv) = &*self.drop_release;
                let mut g = mu.lock().unwrap();
                while !*g { g = cv.wait(g).unwrap(); }
            }
        }
    }
    impl CompiledSubgraph for TeardownSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            if self.id == "lyrics0" && self.poison_lyrics0_run.swap(false, Ordering::SeqCst) {
                self.health.poison();
                return Err("simulated ephemeral lyrics0 shared fault".into());
            }
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
            }
            Ok(())
        }
    }
    struct TeardownBe {
        health: Arc<AccelBackendHealth>,
        block_drop: Arc<AtomicBool>,
        drop_entered: Arc<(Mutex<bool>, Condvar)>,
        drop_release: Arc<(Mutex<bool>, Condvar)>,
        poison_lyrics0_run: Arc<AtomicBool>,
        reopen_after_park: Arc<AtomicBool>,
        track_reopen: Arc<AtomicBool>,
    }
    impl AccelBackend for TeardownBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            if self.track_reopen.load(Ordering::SeqCst) {
                self.reopen_after_park.store(true, Ordering::SeqCst);
            }
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(TeardownSg {
                id: id.to_string(),
                health: self.health.clone(),
                info,
                block_drop: self.block_drop.clone(),
                drop_entered: self.drop_entered.clone(),
                drop_release: self.drop_release.clone(),
                poison_lyrics0_run: self.poison_lyrics0_run.clone(),
            }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_park_drop_ephemeral_poison");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x47; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let mk_req = |caption: &str| MusicRequest {
        prompt: SongPrompt { caption: caption.into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 5, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };

    // 1. park_resident_npu() holds npu_gate (with resident & gate.state unlocked) until Drop completes,
    //    blocking concurrent warmup() and rejecting a second park_resident_npu().
    let block_drop = Arc::new(AtomicBool::new(false));
    let drop_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let drop_release = Arc::new((Mutex::new(false), Condvar::new()));
    let reopen_after_park = Arc::new(AtomicBool::new(false));
    let track_reopen = Arc::new(AtomicBool::new(false));
    let pipe = Arc::new(AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(TeardownBe {
            health: Arc::new(AccelBackendHealth::new()),
            block_drop: block_drop.clone(),
            drop_entered: drop_entered.clone(),
            drop_release: drop_release.clone(),
            poison_lyrics0_run: Arc::new(AtomicBool::new(false)),
            reopen_after_park: reopen_after_park.clone(),
            track_reopen: track_reopen.clone(),
        }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true)));
    pipe.warmup(&mk_req("first prompt"), &CancelToken::new()).unwrap();
    assert!(pipe.resident.lock().unwrap().lm.is_some());
    assert!(pipe.resident.lock().unwrap().flow.is_some());

    block_drop.store(true, Ordering::SeqCst);
    track_reopen.store(true, Ordering::SeqCst);
    let p_park = pipe.clone();
    let park_th = std::thread::spawn(move || p_park.park_resident_npu());
    {
        let (mu, cv) = &*drop_entered;
        let mut g = mu.lock().unwrap();
        while !*g { g = cv.wait(g).unwrap(); }
    }
    // Mutexes are unlocked during Drop while npu_gate stays held.
    assert!(pipe.resident.try_lock().is_ok_and(|g| g.lm.is_none() && g.flow.is_none()));
    assert!(pipe.npu_gate.is_held());
    assert!(pipe.park_resident_npu().is_err(), "second park_resident_npu must fail while teardown holds npu_gate");

    let p_warm = pipe.clone();
    let warm_th = std::thread::spawn(move || p_warm.warmup(&mk_req("first prompt"), &CancelToken::new()));
    std::thread::sleep(Duration::from_millis(40));
    assert!(!reopen_after_park.load(Ordering::SeqCst), "warmup must wait until park teardown drops npu_gate");

    {
        let (mu, cv) = &*drop_release;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    park_th.join().unwrap().unwrap();
    warm_th.join().unwrap().unwrap();
    assert!(reopen_after_park.load(Ordering::SeqCst));
    assert!(pipe.resident.lock().unwrap().lm.is_some());
    assert!(pipe.resident.lock().unwrap().flow.is_some());

    // 2. Dual warmup -> text-cache miss -> lyrics0 run fails and poisons shared health ->
    //    BOTH resident LM and Flow slots are immediately evicted.
    let shared_health2 = Arc::new(AccelBackendHealth::new());
    let poison_lyrics0 = Arc::new(AtomicBool::new(false));
    let pipe2 = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), cfg,
        Arc::new(TeardownBe {
            health: shared_health2.clone(),
            block_drop: Arc::new(AtomicBool::new(false)),
            drop_entered: Arc::new((Mutex::new(false), Condvar::new())),
            drop_release: Arc::new((Mutex::new(false), Condvar::new())),
            poison_lyrics0_run: poison_lyrics0.clone(),
            reopen_after_park: Arc::new(AtomicBool::new(false)),
            track_reopen: Arc::new(AtomicBool::new(false)),
        }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    pipe2.warmup(&mk_req("cached station"), &CancelToken::new()).unwrap();
    assert!(pipe2.resident.lock().unwrap().lm.is_some());
    assert!(pipe2.resident.lock().unwrap().flow.is_some());

    poison_lyrics0.store(true, Ordering::SeqCst);
    assert!(pipe2.warmup(&mk_req("new uncached station"), &CancelToken::new()).is_err());
    assert!(shared_health2.is_poisoned());
    {
        let g = pipe2.resident.lock().unwrap();
        assert!(g.lm.is_none(), "resident LM must be evicted when ephemeral lyrics0 poisons shared health");
        assert!(g.flow.is_none(), "resident Flow must be evicted when ephemeral lyrics0 poisons shared health");
    }
}

#[test]
fn gpu_decode_gate_prioritizes_lower_ticket_cancels_cleanly_and_releases_on_panic() {
    let gate = Arc::new(GpuDecodeGate::new());
    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

    struct GateTestDec {
        label: &'static str,
        order: Arc<Mutex<Vec<&'static str>>>,
        hold: Option<Arc<(Mutex<bool>, Condvar)>>,
        entered: Option<Arc<(Mutex<bool>, Condvar)>>,
        panic: bool,
    }
    impl LatentDecoder for GateTestDec {
        fn decode_128(&self, _lat: &[f32], _out: &mut [f32]) -> Result<(), TtsError> {
            if let Some(entered) = &self.entered {
                let (mu, cv) = &**entered;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            }
            self.order.lock().unwrap().push(self.label);
            if let Some(hold) = &self.hold {
                let (mu, cv) = &**hold;
                let mut g = mu.lock().unwrap();
                while !*g {
                    g = cv.wait(g).unwrap();
                }
            }
            if self.panic {
                panic!("simulated decode panic");
            }
            Ok(())
        }
    }

    let dummy_lat = vec![0.0f32; DECODER_CHUNK_FRAMES * LATENT_DIM];
    let dummy_spec = vec![0.0f32; 8];

    // 1. Lower ticket (foreground=0) always acquires next decode_128 ahead of waiting higher ticket (background=2).
    let t_fg = gate.allocate_ticket();
    let t_holder = gate.allocate_ticket();
    let t_bg = gate.allocate_ticket();
    assert!(t_fg < t_holder && t_holder < t_bg);

    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let holder_dec = PrioritizedDecoder {
        inner: Arc::new(GateTestDec {
            label: "holder",
            order: order.clone(),
            hold: Some(release.clone()),
            entered: Some(entered.clone()),
            panic: false,
        }),
        gate: gate.clone(),
        ticket: t_holder,
        seg_id: 1,
        cancel: CancelToken::new(),
        local_cancel: CancelToken::new(),
    };
    let bg_dec = PrioritizedDecoder {
        inner: Arc::new(GateTestDec {
            label: "bg",
            order: order.clone(),
            hold: None,
            entered: None,
            panic: false,
        }),
        gate: gate.clone(),
        ticket: t_bg,
        seg_id: 2,
        cancel: CancelToken::new(),
        local_cancel: CancelToken::new(),
    };
    let fg_dec = PrioritizedDecoder {
        inner: Arc::new(GateTestDec {
            label: "fg",
            order: order.clone(),
            hold: None,
            entered: None,
            panic: false,
        }),
        gate: gate.clone(),
        ticket: t_fg,
        seg_id: 3,
        cancel: CancelToken::new(),
        local_cancel: CancelToken::new(),
    };

    let (lat_h, lat_b, lat_f) = (dummy_lat.clone(), dummy_lat.clone(), dummy_lat.clone());
    let h_thread = std::thread::spawn(move || {
        let mut out = vec![0.0f32; 8];
        holder_dec.decode_128(&lat_h, &mut out).unwrap();
    });
    {
        let (mu, cv) = &*entered;
        let mut g = mu.lock().unwrap();
        while !*g {
            g = cv.wait(g).unwrap();
        }
    }

    // Enqueue bg FIRST, then fg, while holder is still inside decode_128.
    let b_thread = std::thread::spawn(move || {
        let mut out = vec![0.0f32; 8];
        bg_dec.decode_128(&lat_b, &mut out).unwrap();
    });
    wait_for_waiters(&gate, 1);

    let f_thread = std::thread::spawn(move || {
        let mut out = vec![0.0f32; 8];
        fg_dec.decode_128(&lat_f, &mut out).unwrap();
    });
    wait_for_waiters(&gate, 2);

    // Release holder; fg (ticket 0) must run before bg (ticket 2).
    {
        let (mu, cv) = &*release;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    h_thread.join().unwrap();
    f_thread.join().unwrap();
    b_thread.join().unwrap();
    assert_eq!(*order.lock().unwrap(), vec!["holder", "fg", "bg"]);
    assert!(gate.state.lock().unwrap().waiters.is_empty());

    // 2. Cancelling a waiting lower ticket wakes promptly (bounded latency) before holder releases.
    let t_holder2 = gate.allocate_ticket();
    let t_low = gate.allocate_ticket();
    let t_high = gate.allocate_ticket();
    let low_cancel = CancelToken::new();
    let holder_guard = gate
        .acquire(t_holder2, &CancelToken::new(), &CancelToken::new())
        .unwrap();
    let (low_tx, low_rx) = mpsc::channel();
    let low_dec = PrioritizedDecoder {
        inner: Arc::new(GateTestDec {
            label: "low_cancelled",
            order: order.clone(),
            hold: None,
            entered: None,
            panic: false,
        }),
        gate: gate.clone(),
        ticket: t_low,
        seg_id: 4,
        cancel: low_cancel.clone(),
        local_cancel: CancelToken::new(),
    };
    let lat_l = dummy_lat.clone();
    let low_handle = std::thread::spawn(move || {
        let mut out = vec![0.0f32; 8];
        let _ = low_tx.send(low_dec.decode_128(&lat_l, &mut out));
    });
    let gate_h = gate.clone();
    let high_handle = std::thread::spawn(move || {
        let _g = gate_h
            .acquire(t_high, &CancelToken::new(), &CancelToken::new())
            .unwrap();
    });
    wait_for_waiters(&gate, 2);
    // Cancel the waiting lower ticket while holder is still active; it must exit promptly
    // and vacate `waiters` so `t_high` can proceed as soon as holder drops.
    low_cancel.cancel();
    assert!(matches!(
        low_rx.recv_timeout(Duration::from_millis(500)),
        Ok(Err(TtsError::Cancelled))
    ));
    low_handle.join().unwrap();
    assert_eq!(gate.state.lock().unwrap().waiters, vec![t_high]);
    drop(holder_guard);
    high_handle.join().unwrap();
    assert!(gate.state.lock().unwrap().waiters.is_empty());

    // 3. Panic inside decode_128 releases the gate cleanly so subsequent callers proceed.
    let panic_dec = PrioritizedDecoder {
        inner: Arc::new(GateTestDec {
            label: "panic",
            order: order.clone(),
            hold: None,
            entered: None,
            panic: true,
        }),
        gate: gate.clone(),
        ticket: gate.allocate_ticket(),
        seg_id: 5,
        cancel: CancelToken::new(),
        local_cancel: CancelToken::new(),
    };
    let mut out_p = dummy_spec.clone();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = panic_dec.decode_128(&dummy_lat, &mut out_p);
    }))
    .is_err());
    assert!(!gate.state.lock().unwrap().in_use);
    let ok_dec = PrioritizedDecoder {
        inner: Arc::new(GateTestDec {
            label: "after_panic",
            order: order.clone(),
            hold: None,
            entered: None,
            panic: false,
        }),
        gate: gate.clone(),
        ticket: gate.allocate_ticket(),
        seg_id: 6,
        cancel: CancelToken::new(),
        local_cancel: CancelToken::new(),
    };
    let mut out_ok = dummy_spec;
    ok_dec.decode_128(&dummy_lat, &mut out_ok).unwrap();
    assert_eq!(order.lock().unwrap().last().copied(), Some("after_panic"));
}

#[test]
fn gpu_decode_gate_production_worker_queued_reuse_backpressure_and_disconnect() {
    struct RecordingDec {
        prefix: &'static str,
        calls: Arc<std::sync::atomic::AtomicUsize>,
        order: Arc<Mutex<Vec<String>>>,
        first_entered: Option<Arc<(Mutex<bool>, Condvar)>>,
        first_release: Option<Arc<(Mutex<bool>, Condvar)>>,
    }
    impl LatentDecoder for RecordingDec {
        fn decode_128(&self, _lat: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                if let Some(entered) = &self.first_entered {
                    let (mu, cv) = &**entered;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
            }
            self.order.lock().unwrap().push(format!("{}{n}", self.prefix));
            out.fill(0.0);
            if n == 1 {
                if let Some(release) = &self.first_release {
                    let (mu, cv) = &**release;
                    let mut g = mu.lock().unwrap();
                    while !*g {
                        g = cv.wait(g).unwrap();
                    }
                }
            }
            Ok(())
        }
    }

    // (1) Real production worker: 2 queued latent messages keep reservation across try_recv().
    //     BG enters decode_128 while FG decodes message 1; exact order must be FG1 -> FG2 -> BG1.
    let gate = Arc::new(GpuDecodeGate::new());
    let order = Arc::new(Mutex::new(Vec::<String>::new()));
    let t_fg = gate.allocate_ticket();
    let t_bg = gate.allocate_ticket();
    let (lat_tx, lat_rx) = mpsc::sync_channel::<LatentStreamMsg>(4);
    lat_tx.send((vec![0.0f32; 128 * LATENT_DIM], false)).unwrap();
    lat_tx.send((vec![0.0f32; 224 * LATENT_DIM], true)).unwrap();
    drop(lat_tx);

    let (pcm_tx, pcm_rx) = mpsc::sync_channel::<Result<Vec<f32>, TtsError>>(4);
    let fg_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let fg_release = Arc::new((Mutex::new(false), Condvar::new()));
    let fg_dec: Arc<dyn LatentDecoder> = Arc::new(RecordingDec {
        prefix: "FG",
        calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        order: order.clone(),
        first_entered: Some(fg_entered.clone()),
        first_release: Some(fg_release.clone()),
    });
    let bg_dec: Arc<dyn LatentDecoder> = Arc::new(RecordingDec {
        prefix: "BG",
        calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        order: order.clone(),
        first_entered: None,
        first_release: None,
    });
    let (gate_f, gate_b) = (gate.clone(), gate.clone());
    let fg_handle = std::thread::spawn(move || {
        run_gpu_decode_worker(
            lat_rx,
            pcm_tx,
            fg_dec,
            gate_f,
            t_fg,
            1,
            CancelToken::new(),
            CancelToken::new(),
            None,
            |_, dst| {
                dst.fill(0.0);
                Ok(())
            },
        );
    });
    {
        let (mu, cv) = &*fg_entered;
        let mut g = mu.lock().unwrap();
        while !*g {
            g = cv.wait(g).unwrap();
        }
    }
    let bg_prioritized = PrioritizedDecoder {
        inner: bg_dec,
        gate: gate_b,
        ticket: t_bg,
        seg_id: 2,
        cancel: CancelToken::new(),
        local_cancel: CancelToken::new(),
    };
    let bg_handle = std::thread::spawn(move || {
        let mut out = vec![0.0f32; crate::audio::DECODER_SPEC_FLOATS];
        bg_prioritized
            .decode_128(&vec![0.0f32; 128 * LATENT_DIM], &mut out)
            .unwrap();
    });
    wait_for_waiters(&gate, 1);
    {
        let (mu, cv) = &*fg_release;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    fg_handle.join().unwrap();
    bg_handle.join().unwrap();
    let chunks_q: Vec<_> = pcm_rx.into_iter().collect();
    assert_eq!(chunks_q.len(), 2);
    assert!(chunks_q.iter().all(Result::is_ok));
    assert_eq!(*order.lock().unwrap(), vec!["FG1", "FG2", "BG1"]);
    {
        let st = gate.state.lock().unwrap();
        assert!(st.waiters.is_empty() && st.reserved.is_empty() && !st.in_use);
    }

    // (2) Cancelling FG while holding ready reservation unblocks BG promptly.
    let t_fg2 = gate.allocate_ticket();
    let t_bg2 = gate.allocate_ticket();
    let fg2_cancel = CancelToken::new();
    let fg2_res = gate.reserve_ready(t_fg2, &fg2_cancel, &CancelToken::new());
    let (bg2_tx, bg2_rx) = mpsc::channel();
    let gate_b2 = gate.clone();
    let bg2_handle = std::thread::spawn(move || {
        let _g = gate_b2
            .acquire(t_bg2, &CancelToken::new(), &CancelToken::new())
            .unwrap();
        let _ = bg2_tx.send(());
    });
    wait_for_waiters(&gate, 1);
    assert!(
        bg2_rx.recv_timeout(Duration::from_millis(30)).is_err(),
        "BG must stay blocked while lower-ticket FG holds uncancelled ready reservation"
    );
    fg2_cancel.cancel();
    assert!(
        bg2_rx.recv_timeout(Duration::from_millis(500)).is_ok(),
        "BG must unblock promptly once FG reservation is cancelled"
    );
    bg2_handle.join().unwrap();
    drop(fg2_res);
    {
        let st = gate.state.lock().unwrap();
        assert!(st.waiters.is_empty() && st.reserved.is_empty() && !st.in_use);
    }

    // (3) Real production worker backpressure: pre-filled sync_channel(1) forces TrySendError::Full
    //     and blocking pcm_tx.send; BG must acquire decode_128 while FG is blocked, then FG finishes.
    let t_fg3 = gate.allocate_ticket();
    let t_bg3 = gate.allocate_ticket();
    let (lat_tx3, lat_rx3) = mpsc::sync_channel::<LatentStreamMsg>(2);
    lat_tx3.send((vec![0.0f32; 224 * LATENT_DIM], true)).unwrap();
    drop(lat_tx3);
    let (pcm_tx3, pcm_rx3) = mpsc::sync_channel::<Result<Vec<f32>, TtsError>>(1);
    // Fill the single PCM slot so FG's first chunk hits TrySendError::Full and blocks.
    pcm_tx3.send(Ok(vec![0.1f32; 4])).unwrap();

    let (bg3_done_tx, bg3_done_rx) = mpsc::channel();
    let fg3_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let fg3_order = Arc::new(Mutex::new(Vec::<String>::new()));
    let fg3_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let fg3_release = Arc::new((Mutex::new(false), Condvar::new()));
    let fg3_dec: Arc<dyn LatentDecoder> = Arc::new(RecordingDec {
        prefix: "FG",
        calls: fg3_calls.clone(),
        order: fg3_order.clone(),
        first_entered: Some(fg3_entered.clone()),
        first_release: Some(fg3_release.clone()),
    });
    let bg3_dec: Arc<dyn LatentDecoder> = Arc::new(RecordingDec {
        prefix: "BG",
        calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        order: fg3_order.clone(),
        first_entered: None,
        first_release: None,
    });
    let (gate_f3, gate_b3) = (gate.clone(), gate.clone());
    let fg3_handle = std::thread::spawn(move || {
        run_gpu_decode_worker(
            lat_rx3,
            pcm_tx3,
            fg3_dec,
            gate_f3,
            t_fg3,
            3,
            CancelToken::new(),
            CancelToken::new(),
            None,
            |_, dst| {
                dst.fill(0.0);
                Ok(())
            },
        );
    });
    {
        let (mu, cv) = &*fg3_entered;
        let mut g = mu.lock().unwrap();
        while !*g {
            g = cv.wait(g).unwrap();
        }
    }
    let bg3_pri = PrioritizedDecoder {
        inner: bg3_dec,
        gate: gate_b3,
        ticket: t_bg3,
        seg_id: 4,
        cancel: CancelToken::new(),
        local_cancel: CancelToken::new(),
    };
    let bg3_handle = std::thread::spawn(move || {
        let mut out = vec![0.0f32; crate::audio::DECODER_SPEC_FLOATS];
        bg3_pri
            .decode_128(&vec![0.0f32; 128 * LATENT_DIM], &mut out)
            .unwrap();
        let _ = bg3_done_tx.send(());
    });
    wait_for_waiters(&gate, 1);
    {
        let (mu, cv) = &*fg3_release;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    // FG will finish chunk 1 (iSTFT takes longer in debug builds), hit Full on pcm_tx3,
    // yield its reservation, and block. BG must acquire and complete while pcm_rx3 is still full.
    assert!(
        bg3_done_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
        "BG must run while FG is backpressured on blocking pcm_tx.send"
    );
    bg3_handle.join().unwrap();
    // Now drain PCM so FG unblocks and completes chunk 2 cleanly.
    let mut drained = Vec::new();
    while let Ok(item) = pcm_rx3.recv() {
        drained.push(item.unwrap());
    }
    fg3_handle.join().unwrap();
    assert_eq!(drained.len(), 3, "expected 1 pre-filled item + 2 FG PCM chunks");
    assert_eq!(fg3_calls.load(Ordering::SeqCst), 2);
    assert_eq!(*fg3_order.lock().unwrap(), vec!["FG1", "BG1", "FG2"]);
    {
        let st = gate.state.lock().unwrap();
        assert!(st.waiters.is_empty() && st.reserved.is_empty() && !st.in_use);
    }

    // (4) Disconnecting pcm_rx aborts remaining chunks via local_cancel without mutating external cancel.
    let t_fg4 = gate.allocate_ticket();
    let fg4_ext_cancel = CancelToken::new();
    let fg4_local_cancel = CancelToken::new();
    let fg4_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let fg4_dec: Arc<dyn LatentDecoder> = Arc::new(RecordingDec {
        prefix: "FG",
        calls: fg4_calls.clone(),
        order: Arc::new(Mutex::new(Vec::new())),
        first_entered: None,
        first_release: None,
    });
    let (lat_tx4, lat_rx4) = mpsc::sync_channel::<LatentStreamMsg>(2);
    lat_tx4.send((vec![0.0f32; 224 * LATENT_DIM], true)).unwrap();
    drop(lat_tx4);
    let (pcm_tx4, pcm_rx4) = mpsc::sync_channel::<Result<Vec<f32>, TtsError>>(1);
    drop(pcm_rx4);
    run_gpu_decode_worker(
        lat_rx4,
        pcm_tx4,
        fg4_dec,
        gate.clone(),
        t_fg4,
        5,
        fg4_ext_cancel.clone(),
        fg4_local_cancel.clone(),
        None,
        |_, dst| {
            dst.fill(0.0);
            Ok(())
        },
    );
    assert_eq!(
        fg4_calls.load(Ordering::SeqCst),
        1,
        "worker must abort via local_cancel before decoding chunk 2 after PCM disconnect"
    );
    assert!(fg4_local_cancel.is_cancelled());
    assert!(
        !fg4_ext_cancel.is_cancelled(),
        "PCM disconnect must NEVER mutate caller's external CancelToken"
    );
    {
        let st = gate.state.lock().unwrap();
        assert!(st.waiters.is_empty() && st.reserved.is_empty() && !st.in_use);
    }
}

fn wait_for_waiters(gate: &GpuDecodeGate, expected: usize) {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while gate.state.lock().unwrap().waiters.len() < expected {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for {expected} GPU gate waiters");
        std::thread::yield_now();
    }
}

#[test]
fn pipeline_lm_prefix_prefill_cache_reuses_same_channel_and_invalidates_on_change_park_or_evict() {
    use crate::config::{DsparkMeta, DIT_HIDDEN_DIM};
    use crate::dspark::{DSPARK_GDN_HEAD_DIM, DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD, MARKOV_MAGIC};
    use crate::dspark_flash::DSPARK_TAP_TOTAL_DIM;

    #[derive(Default)]
    struct TraceBeState {
        music0_calls: Vec<(usize, bool)>, // (pos, has_gdn_in)
    }
    struct CacheTraceSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        st: Arc<Mutex<TraceBeState>>,
    }
    impl CompiledSubgraph for CacheTraceSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, ins: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
            if self.id == "music0" {
                let has_gdn = ins.iter().any(|i| i.name.to_str() == Ok("gdn_in"));
                self.st.lock().unwrap().music0_calls.push((pos, has_gdn));
            }
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head_raw" {
                    let rows = o.data.len() / LM_VOCAB;
                    for r in 0..rows { o.data[r * LM_VOCAB + 3] = 5.0; }
                } else if self.id == "tail" {
                    o.data.fill(0.1);
                }
            }
            Ok(())
        }
    }
    struct CacheTraceBe {
        health: Arc<AccelBackendHealth>,
        st: Arc<Mutex<TraceBeState>>,
    }
    impl AccelBackend for CacheTraceBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(CacheTraceSg { id: id.to_string(), health: self.health.clone(), info, st: self.st.clone() }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_lm_pf_cache");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x67; 16]);
    let mut mk = Vec::with_capacity(16 + 4 * LM_VOCAB);
    mk.extend_from_slice(MARKOV_MAGIC);
    mk.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
    mk.extend_from_slice(&1u32.to_le_bytes());
    mk.resize(16 + 4 * LM_VOCAB, 0);
    let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
        &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&mk),
    ));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(DsparkMeta {
            block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256,
            width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None,
        }),
        short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let (cw, dcw) = (cfg.ctrl_width().unwrap(), cfg.dspark_ctrl_width().unwrap());
    let (gr, tr) = (DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD);
    for (i, id) in ["music0", "music1", "music2", "music3", "music4", "music5"].iter().enumerate() {
        let tap = if matches!(i, 0 | 1 | 4 | 5) { format!(r#","tap_out":[8,{LM_WIDTH}]"#) } else { String::new() };
        std::fs::write(tmp.0.join(format!("{id}.audit.json")), format!(
            r#"{{"source_sha256":"{}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},{DSPARK_GDN_HEAD_DIM}],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"gdn_out":[{gr},{DSPARK_GDN_HEAD_DIM}],"k_new":[2,1,256],"v_new":[2,1,256]}},"v8_inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},{DSPARK_GDN_HEAD_DIM}],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{LM_WIDTH}],"gdn_out":[{gr},{DSPARK_GDN_HEAD_DIM}],"k_new":[2,8,256],"v_new":[2,8,256]{tap},"gdn_trace":[{tr},{DSPARK_GDN_HEAD_DIM}]}}}}"#,
            "0".repeat(64)
        )).unwrap();
        std::fs::write(tmp.0.join(format!("{id}.v8.ctx.onnx")), b"stub").unwrap();
    }
    std::fs::write(tmp.0.join("head_raw.audit.json"), format!(
        r#"{{"source_sha256":"{}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}},"v8_inputs":{{"x":[8,{LM_WIDTH}]}},"v8_outputs":{{"y":[8,{LM_VOCAB}]}}}}"#,
        "0".repeat(64)
    )).unwrap();
    std::fs::write(tmp.0.join("head_raw.v8.ctx.onnx"), b"stub").unwrap();
    std::fs::write(tmp.0.join("dspark_draft.audit.json"), format!(
        r#"{{"source_sha256":"{}","inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{LM_WIDTH}]}},"append_inputs":{{"taps_in":[1,{DSPARK_TAP_TOTAL_DIM}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#,
        "0".repeat(64)
    )).unwrap();
    std::fs::write(tmp.0.join("dspark_draft.append.ctx.onnx"), b"stub").unwrap();

    let st = Arc::new(Mutex::new(TraceBeState::default()));
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(CacheTraceBe { health: Arc::new(AccelBackendHealth::new()), st: st.clone() }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let make_req = |caption: &str, depth: Option<usize>| MusicRequest {
        prompt: SongPrompt { caption: caption.into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 4.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 7, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: depth, is_background: false,
    };
    let req_a = make_req("ambient piano channel A", None);
    let req_b = make_req("electronic bass channel B", None);
    let req_a_d2 = make_req("ambient piano channel A", Some(2));
    let pref_a_len = prepare_song(&req_a.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap().lm_prefix_ids.len();
    let pref_b_len = prepare_song(&req_b.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap().lm_prefix_ids.len();

    // 1. Cold run on Channel A populates prefix prefill cache.
    let s1 = pipe.generate_song(&req_a, &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(st.lock().unwrap().music0_calls.iter().any(|&(p, _)| p == 0), "cold run must prefill from pos=0");
    assert!(pipe.resident.lock().unwrap().lm_prefix_cache.is_some());

    // 2. Second run on Channel A hits prefix prefill cache (0 music0 calls < pref_a_len, override at pref_a_len).
    st.lock().unwrap().music0_calls.clear();
    let s2 = pipe.generate_song(&req_a, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(s2.music_tokens, s1.music_tokens);
    {
        let calls = &st.lock().unwrap().music0_calls;
        assert!(calls.iter().all(|&(p, _)| p >= pref_a_len), "cache hit skipped prefill: {calls:?}");
        assert!(calls.iter().any(|&(p, ov)| p == pref_a_len && ov), "cache hit overrides GDN at prefix_len: {calls:?}");
    }

    // 3. Switching channel invalidates cache and runs cold prefill for Channel B.
    st.lock().unwrap().music0_calls.clear();
    let _ = pipe.generate_song(&req_b, &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(st.lock().unwrap().music0_calls.iter().any(|&(p, _)| p == 0), "channel switch must cold-prefill");
    assert_eq!(pipe.resident.lock().unwrap().lm_prefix_cache.as_ref().unwrap().1.key.prefix_ids.len(), pref_b_len);

    // 4. park_resident_npu() clears prefix prefill cache automatically.
    pipe.park_resident_npu().unwrap();
    assert!(pipe.resident.lock().unwrap().lm_prefix_cache.is_none());
    st.lock().unwrap().music0_calls.clear();
    let _ = pipe.generate_song(&req_a, &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(st.lock().unwrap().music0_calls.iter().any(|&(p, _)| p == 0), "post-park run must cold-prefill");

    // 5. Changing loop_depth (1 -> 2) invalidates cache automatically.
    st.lock().unwrap().music0_calls.clear();
    let _ = pipe.generate_song(&req_a_d2, &CancelToken::new(), &mut |_| {}).unwrap();
    assert!(st.lock().unwrap().music0_calls.iter().any(|&(p, _)| p == 0), "loop_depth change must cold-prefill");
    assert_eq!(pipe.resident.lock().unwrap().lm_prefix_cache.as_ref().unwrap().1.key.loop_depth, 2);

    // 6. Evicting resident LM clears prefix prefill cache automatically.
    let lm_arc = pipe.resident.lock().unwrap().lm.as_ref().unwrap().1.clone();
    pipe.evict_slot_if_same(NpuGroupSlot::Lm, &lm_arc);
    assert!(pipe.resident.lock().unwrap().lm_prefix_cache.is_none());
}

#[test]
fn pipeline_resolves_custom_manifest_render_profiles_and_raw_overrides_win() {
    use crate::flow::{FlowCachePolicy, FlowSolverSpec, QualityProfile, TimeGrid};
    use crate::RenderProfile;

    let tmp = crate::TempTestDir::new("pipe_profiles");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x51; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("m.qtts"),
        cap,
        frames,
        pmax,
        lmax,
        budget,
        fp,
    ));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(),
        capacity: cap,
        frames,
        prefill: 16,
        prompt_len: pmax,
        lyrics_len: lmax,
        dit_seq: budget + 2 + frames,
        loop_depth: 2,
        dit_steps: 15,
        dit_cache: 0,
        tokens: frames,
        varlen: true,
        prompt_max: pmax,
        lyrics_max: lmax,
        text_budget: budget,
        flat_layout: true,
        model_fp: Some(fp),
        dspark: None,
        short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles {
            fast: RenderProfile {
                loop_depth: 1,
                dit_steps: 6,
                grid: TimeGrid::Power { gamma: 1.6 },
                rk2: false,
                cache: FlowCachePolicy::TaylorSeerDit01 {
                    min_steps: 4,
                    skip_steps: vec![2, 4],
                    damp_d0: 0.7,
                    damp_d1: 0.6,
                },
            },
            balanced: RenderProfile {
                loop_depth: 2,
                dit_steps: 7,
                grid: TimeGrid::Uniform {},
                rk2: true,
                cache: FlowCachePolicy::TaylorSeerDit01 {
                    min_steps: 4,
                    skip_steps: vec![3],
                    damp_d0: 0.75,
                    damp_d1: 0.65,
                },
            },
            studio: RenderProfile {
                loop_depth: 2,
                dit_steps: 10,
                grid: TimeGrid::Uniform {},
                rk2: true,
                cache: FlowCachePolicy::None {},
            },
        },
        solver_override: None,
    };
    cfg.validate().unwrap();
    write_audits(&tmp.0, &cfg);
    struct CountingSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        counts: Arc<Mutex<std::collections::BTreeMap<String, usize>>>,
    }
    impl CompiledSubgraph for CountingSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            *self.counts.lock().unwrap().entry(self.id.clone()).or_insert(0) += 1;
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" {
                    o.data[1] = 5.0;
                } else if self.id == "tail" {
                    o.data.fill(0.1);
                }
            }
            Ok(())
        }
    }
    struct CountingBe {
        health: Arc<AccelBackendHealth>,
        counts: Arc<Mutex<std::collections::BTreeMap<String, usize>>>,
    }
    impl AccelBackend for CountingBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into(),
            };
            Ok(Arc::new(CountingSg {
                id: id.to_string(),
                health: self.health.clone(),
                info,
                counts: self.counts.clone(),
            }))
        }
    }
    let counts = Arc::new(Mutex::new(std::collections::BTreeMap::new()));
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(),
        tmp.0.clone(),
        cfg.clone(),
        Arc::new(CountingBe {
            health: Arc::new(AccelBackendHealth::new()),
            counts: counts.clone(),
        }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let base_req = MusicRequest {
        prompt: SongPrompt {
            caption: "ambient".into(),
            lyrics: String::new(),
            duration_secs: 2.0,
            max_duration_secs: None,
            bpm: Some(90),
            keyscale: None,
            timesignature: None,
            language: None,
        },
        seed: 1,
        sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: Some(QualityProfile::Fast),
        dit_steps: None,
        dit_cache: None,
        loop_depth: None,
        is_background: false,
    };

    // 1. Custom Fast profile applies loop_depth=1, steps=6, gamma=1.6, and skip_steps=[2,4].
    let eff_fast = pipe.effective_config(&base_req).unwrap();
    assert_eq!(eff_fast.loop_depth, 1);
    assert_eq!(eff_fast.dit_steps, 6);
    assert_eq!(eff_fast.effective_solver().unwrap(), cfg.render_profiles.fast.solver());
    assert_eq!(eff_fast.effective_solver().unwrap().nfe_per_window().unwrap(), 6);
    pipe.generate_song(&base_req, &CancelToken::new(), &mut |_| {}).unwrap();
    {
        let c = counts.lock().unwrap();
        assert_eq!(c.get("tail").copied(), Some(6));
        assert_eq!(c.get("dit0").copied(), Some(4));
        assert_eq!(c.get("dit1").copied(), Some(4));
    }

    // 2. Custom Balanced profile applies rk2 + TaylorSeer (NFE = 7 + 1 = 8, dit0/dit1 skip step 3).
    counts.lock().unwrap().clear();
    let mut bal_req = base_req.clone();
    bal_req.quality_profile = Some(QualityProfile::Balanced);
    let eff_bal = pipe.effective_config(&bal_req).unwrap();
    assert_eq!(eff_bal.loop_depth, 2);
    assert_eq!(eff_bal.effective_solver().unwrap().nfe_per_window().unwrap(), 8);
    assert!(matches!(
        eff_bal.effective_solver().unwrap().cache,
        FlowCachePolicy::TaylorSeerDit01 { .. }
    ));
    pipe.generate_song(&bal_req, &CancelToken::new(), &mut |_| {}).unwrap();
    {
        let c = counts.lock().unwrap();
        assert_eq!(c.get("tail").copied(), Some(8));
        assert_eq!(c.get("dit0").copied(), Some(7));
        assert_eq!(c.get("dit1").copied(), Some(7));
    }

    // 3. Raw dit_steps overrides step count while keeping profile's grid/cache policy.
    counts.lock().unwrap().clear();
    let mut step_override = base_req.clone();
    step_override.dit_steps = Some(9);
    let eff_step = pipe.effective_config(&step_override).unwrap();
    assert_eq!(eff_step.dit_steps, 9);
    assert_eq!(eff_step.effective_solver().unwrap().steps, 9);
    assert_eq!(
        eff_step.effective_solver().unwrap().grid,
        TimeGrid::Power { gamma: 1.6 }
    );
    pipe.generate_song(&step_override, &CancelToken::new(), &mut |_| {}).unwrap();
    {
        let c = counts.lock().unwrap();
        assert_eq!(c.get("tail").copied(), Some(9));
        assert_eq!(c.get("dit0").copied(), Some(7));
        assert_eq!(c.get("dit1").copied(), Some(7));
    }

    // 4. Raw dit_cache + loop_depth override profile completely via legacy mapping.
    counts.lock().unwrap().clear();
    let mut legacy_override = base_req.clone();
    legacy_override.loop_depth = Some(2);
    legacy_override.dit_cache = Some(0);
    let eff_legacy = pipe.effective_config(&legacy_override).unwrap();
    assert_eq!(eff_legacy.loop_depth, 2);
    assert_eq!(eff_legacy.dit_steps, 6);
    assert_eq!(eff_legacy.dit_cache, 0);
    assert_eq!(
        eff_legacy.effective_solver().unwrap(),
        FlowSolverSpec::from_legacy(6, 0).unwrap()
    );
    pipe.generate_song(&legacy_override, &CancelToken::new(), &mut |_| {}).unwrap();
    {
        let c = counts.lock().unwrap();
        assert_eq!(c.get("tail").copied(), Some(7));
        assert_eq!(c.get("dit0").copied(), Some(7));
        assert_eq!(c.get("dit1").copied(), Some(7));
    }

    // 5. Runtime reduced dit_steps=3 on TaylorSeer profile succeeds cleanly without skipping.
    counts.lock().unwrap().clear();
    let mut short_override = base_req.clone();
    short_override.dit_steps = Some(3);
    let eff_short = pipe.effective_config(&short_override).unwrap();
    assert_eq!(eff_short.dit_steps, 3);
    assert!(!eff_short.effective_solver().unwrap().should_reuse_at(2));
    pipe.generate_song(&short_override, &CancelToken::new(), &mut |_| {}).unwrap();
    {
        let c = counts.lock().unwrap();
        assert_eq!(c.get("tail").copied(), Some(3));
        assert_eq!(c.get("dit0").copied(), Some(3));
        assert_eq!(c.get("dit1").copied(), Some(3));
    }

    // 6. Explicit time grid fails fast with InvalidArgument on mismatched dit_steps override
    //    (unless dit_cache is also explicitly overridden).
    let mut explicit_cfg = cfg;
    explicit_cfg.render_profiles.studio = RenderProfile {
        loop_depth: 2,
        dit_steps: 4,
        grid: TimeGrid::Explicit { timesteps: vec![1.0, 0.7, 0.4, 0.15, 0.0] },
        rk2: false,
        cache: FlowCachePolicy::None {},
    };
    let explicit_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets,
        tmp.0.clone(),
        explicit_cfg,
        Arc::new(CountingBe {
            health: Arc::new(AccelBackendHealth::new()),
            counts: counts.clone(),
        }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let mut exp_mismatch = base_req.clone();
    exp_mismatch.quality_profile = Some(QualityProfile::Studio);
    exp_mismatch.dit_steps = Some(6);
    assert!(matches!(
        explicit_pipe.effective_config(&exp_mismatch),
        Err(TtsError::InvalidArgument(_))
    ));
    let mut exp_ok = exp_mismatch.clone();
    exp_ok.dit_steps = Some(4);
    assert_eq!(explicit_pipe.effective_config(&exp_ok).unwrap().dit_steps, 4);
    let mut exp_legacy = exp_mismatch;
    exp_legacy.dit_cache = Some(0);
    assert_eq!(explicit_pipe.effective_config(&exp_legacy).unwrap().dit_steps, 6);
}

#[test]
fn monolithic_fallback_rereads_thermal_before_flow_after_lm_escalation() {
    use std::sync::atomic::{AtomicU8, Ordering};
    use voice_contract::ThermalLevel;

    struct EscalatingSg {
        id: String,
        h: Arc<AccelBackendHealth>,
        info: AccelInfo,
        thermal: Arc<AtomicU8>,
        seen: Arc<Mutex<Vec<(String, u32)>>>,
    }
    impl CompiledSubgraph for EscalatingSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            self.seen.lock().unwrap().push((self.id.clone(), params.perf_hint));
            if self.id == "music0" {
                // Escalate thermal during LM so monolithic DiT entry MUST re-read thermal.
                self.thermal.store(ThermalLevel::Moderate as u8, Ordering::Release);
            }
            for out in outs.iter_mut() {
                out.data.fill(0.0);
                if self.id == "head" && out.name.to_str().unwrap_or("") == "y" {
                    out.data[2] = 10.0;
                }
            }
            Ok(())
        }
    }
    struct EscalatingBe {
        h: Arc<AccelBackendHealth>,
        thermal: Arc<AtomicU8>,
        seen: Arc<Mutex<Vec<(String, u32)>>>,
    }
    impl AccelBackend for EscalatingBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into(),
            };
            Ok(Arc::new(EscalatingSg {
                id: id.to_string(),
                h: self.h.clone(),
                info,
                thermal: self.thermal.clone(),
                seen: self.seen.clone(),
            }))
        }
    }

    let tmp = crate::TempTestDir::new("mono_therm");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x77; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles::default(),
        solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let thermal = Arc::new(AtomicU8::new(ThermalLevel::None as u8));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets,
        tmp.0.clone(),
        cfg,
        Arc::new(EscalatingBe {
            h: Arc::new(AccelBackendHealth::new()),
            thermal: thermal.clone(),
            seen: seen.clone(),
        }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true))
    .with_thermal(thermal);

    let req = MusicRequest {
        prompt: SongPrompt { caption: "thermal shift".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 7, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let _ = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    let calls = seen.lock().unwrap();
    let first_lm = calls.iter().find(|(id, _)| id == "music0").unwrap().1;
    let first_dit = calls.iter().find(|(id, _)| id == "dit0").unwrap().1;
    if std::env::var_os("ACE_PERF_HINT").is_none() && std::env::var_os("ACE_FLOW_PERF_HINT").is_none() {
        assert_eq!(first_lm, voice_hal::plugin_abi::AccelPerfHint::Burst as u32);
        assert_eq!(first_dit, voice_hal::plugin_abi::AccelPerfHint::Eco as u32);
    }
}

fn synth_test_npu_decoder_meta() -> crate::config::NpuDecoderMeta {
    let raw = vec![0u8; 14 * 2 * 4 * 4];
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut snake_b64 = String::with_capacity(raw.len().div_ceil(3) * 4);
    for ch in raw.chunks(3) {
        let (a, b, c) = (ch[0] as usize, *ch.get(1).unwrap_or(&0) as usize, *ch.get(2).unwrap_or(&0) as usize);
        snake_b64.push(TBL[a >> 2] as char);
        snake_b64.push(TBL[((a & 3) << 4) | (b >> 4)] as char);
        snake_b64.push(if ch.len() > 1 { TBL[((b & 15) << 2) | (c >> 6)] as char } else { '=' });
        snake_b64.push(if ch.len() > 2 { TBL[c & 63] as char } else { '=' });
    }
    crate::config::NpuDecoderMeta {
        schema_version: 1,
        sample_rate: 48_000,
        stft_scale: 4,
        freq_bins: 2048,
        pre: crate::config::NpuDecoderPreMeta {
            subgraph: "dec_pre".into(),
            input: "latent".into(),
            output: "pre_out".into(),
            input_shape: [128, LATENT_DIM],
            output_shape: [2, 1024, 128, 8],
            frames: 128,
            halo_frames: 2,
            stride_frames: 124,
        },
        front: crate::config::NpuDecoderFrontMeta {
            subgraph: "dec_front".into(),
            input: "side_in".into(),
            output: "b4_out".into(),
            input_shape: [1, 1024, 64, 8],
            output_shape: [1, 512, 256, 128],
            frames: 64,
            halo_frames: 5,
            stride_frames: 54,
        },
        tail: crate::config::NpuDecoderTailMeta {
            subgraph: "dec_tail_mid".into(),
            output: "spectrum".into(),
            output_shape: [1, 2, 80, 128],
            stft_frames: 80,
            halo_stft: 9,
            stride_stft: 62,
            num_strips: 16,
            b4_freq_bins: 128,
            strips: vec![
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 0, b4_hi: 11, out_lo: 0, out_hi: 128 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 5, b4_hi: 19, out_lo: 128, out_hi: 256 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 13, b4_hi: 27, out_lo: 256, out_hi: 384 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 21, b4_hi: 35, out_lo: 384, out_hi: 512 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 29, b4_hi: 43, out_lo: 512, out_hi: 640 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 37, b4_hi: 51, out_lo: 640, out_hi: 768 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 45, b4_hi: 59, out_lo: 768, out_hi: 896 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 53, b4_hi: 67, out_lo: 896, out_hi: 1024 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 61, b4_hi: 75, out_lo: 1024, out_hi: 1152 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 69, b4_hi: 83, out_lo: 1152, out_hi: 1280 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 77, b4_hi: 91, out_lo: 1280, out_hi: 1408 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 85, b4_hi: 99, out_lo: 1408, out_hi: 1536 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 93, b4_hi: 107, out_lo: 1536, out_hi: 1664 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 101, b4_hi: 115, out_lo: 1664, out_hi: 1792 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 109, b4_hi: 123, out_lo: 1792, out_hi: 1920 },
                crate::config::NpuDecoderStripMeta { input: "x".into(), b4_lo: 117, b4_hi: 128, out_lo: 1920, out_hi: 2048 },
            ],
            micro_kernel: Some(crate::config::NpuDecoderMicroKernelMeta {
                lo_subgraph: "dec_tail_lo".into(),
                mid_subgraph: "dec_tail_mid".into(),
                hi_subgraph: "dec_tail_hi".into(),
                x_input: "x".into(),
                snake_table_shape: [14, 2, 4],
                snake_inputs: vec![
                    crate::config::NpuDecoderSnakeInputMeta { name: "a".into(), row: 0, offset: 0, len: 2 },
                    crate::config::NpuDecoderSnakeInputMeta { name: "b".into(), row: 1, offset: 2, len: 2 },
                ],
                mid_snake_f32_le_b64: snake_b64,
            }),
        },
    }
}

#[test]
fn npu_vocoder_pipeline_holds_npu_lease_until_final_tail_and_warms_three_groups() {
    use std::sync::atomic::AtomicBool;
    use voice_runtime::CompiledSubgraph;

    struct NpuTrackSg {
        id: String,
        h: Arc<AccelBackendHealth>,
        info: voice_hal::plugin_abi::AccelInfo,
        events: Arc<Mutex<Vec<String>>>,
        released: Arc<AtomicBool>,
        open_set: Arc<Mutex<Vec<String>>>,
    }
    impl Drop for NpuTrackSg {
        fn drop(&mut self) {
            let mut set = self.open_set.lock().unwrap();
            if let Some(pos) = set.iter().position(|s| s == &self.id) {
                set.swap_remove(pos);
            }
        }
    }
    impl CompiledSubgraph for NpuTrackSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(&self, _: &[voice_hal::plugin_abi::TensorIn<'_>], outs: &mut [voice_hal::plugin_abi::TensorOut<'_>], _: &voice_hal::plugin_abi::AccelRunParams) -> Result<(), String> {
            if self.id.starts_with("dec_") {
                assert!(!self.released.load(std::sync::atomic::Ordering::SeqCst), "{} ran AFTER on_npu_released!", self.id);
                self.events.lock().unwrap().push(self.id.clone());
            }
            for o in outs { o.data.fill(0.0); }
            Ok(())
        }
    }
    struct NpuTrackBe {
        h: Arc<AccelBackendHealth>,
        opened: Arc<Mutex<Vec<String>>>,
        events: Arc<Mutex<Vec<String>>>,
        released: Arc<AtomicBool>,
        fail_dec_while_flow_open: Arc<AtomicBool>,
        fail_dec_while_lm_open: Arc<AtomicBool>,
        open_set: Arc<Mutex<Vec<String>>>,
    }
    impl AccelBackend for NpuTrackBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.opened.lock().unwrap().push(id.to_string());
            let open_now = self.open_set.lock().unwrap().clone();
            if id == "dec_pre" {
                if self.fail_dec_while_flow_open.load(std::sync::atomic::Ordering::SeqCst)
                    && open_now.iter().any(|s| s == "dit0")
                {
                    return Err(TtsError::Internal("OOM dec while flow open".into()));
                }
                if self.fail_dec_while_lm_open.load(std::sync::atomic::Ordering::SeqCst)
                    && open_now.iter().any(|s| s == "music0")
                {
                    return Err(TtsError::Internal("OOM dec while lm open".into()));
                }
            }
            self.open_set.lock().unwrap().push(id.to_string());
            let info = voice_hal::plugin_abi::AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into(),
            };
            Ok(Arc::new(NpuTrackSg {
                id: id.to_string(),
                h: self.h.clone(),
                info,
                events: self.events.clone(),
                released: self.released.clone(),
                open_set: self.open_set.clone(),
            }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_npu_voc");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x99; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let meta = synth_test_npu_decoder_meta();
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        npu_decoder: Some(meta.clone()), align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    // Write real ace-v5 metrics-only audit files for dec_pre/dec_front/dec_tail.
    for id in meta.subgraph_ids() {
        std::fs::write(tmp.0.join(format!("{id}.audit.json")), format!(r#"{{"subgraph":"{id}","vtcm_mb":8}}"#)).unwrap();
    }

    let opened = Arc::new(Mutex::new(Vec::new()));
    let events = Arc::new(Mutex::new(Vec::new()));
    let released = Arc::new(AtomicBool::new(false));
    let be = Arc::new(NpuTrackBe {
        h: Arc::new(AccelBackendHealth::new()),
        opened: opened.clone(),
        events: events.clone(),
        released: released.clone(),
        fail_dec_while_flow_open: Arc::new(AtomicBool::new(false)),
        fail_dec_while_lm_open: Arc::new(AtomicBool::new(false)),
        open_set: Arc::new(Mutex::new(Vec::new())),
    });
    let pipe = AceMusicPipeline::with_backend_and_npu_decoder(assets.clone(), tmp.0.clone(), cfg.clone(), be, meta.clone()).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    assert!(pipe.uses_npu_decoder());
    assert!(!pipe.decoder_supports_256());

    let req = MusicRequest {
        prompt: SongPrompt { caption: "cool npu".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 1.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 3, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };

    // 1. Warmup loads all 3 resident groups (lm, flow, dec).
    pipe.warmup(&req, &CancelToken::new()).unwrap();
    {
        let g = pipe.resident.lock().unwrap();
        assert!(g.lm.is_some() && g.flow.is_some() && g.dec.is_some(), "warmup must preload all 3 groups");
    }

    // 2. Generation keeps NPU held until AFTER last dec_tail call completes and never flags 256f Vulkan!
    let mut pcm = Vec::new();
    let mut saw_mode_256 = false;
    let info = {
        let mut noop_prog = |_| {};
        let mut on_pcm = |c: &[f32]| pcm.extend_from_slice(c);
        let mut on_rel = |_: &[f32]| {
            released.store(true, std::sync::atomic::Ordering::SeqCst);
            events.lock().unwrap().push("on_npu_released".into());
        };
        let mut on_mode = |is_256: bool| {
            if is_256 {
                saw_mode_256 = true;
            }
        };
        let mut hooks = AceStreamHooks::new(&mut noop_prog, &mut on_pcm)
            .with_npu_released(&mut on_rel)
            .with_decoder_mode_256(&mut on_mode);
        pipe.generate_streaming(&req, &CancelToken::new(), &mut hooks).unwrap()
    };
    assert!(!saw_mode_256, "NPU vocoder must never signal Vulkan F=256 mode");
    assert_eq!(pcm.len(), info.frames * 1920 * 2);
    let ev = events.lock().unwrap().clone();
    let rel_pos = ev.iter().position(|s| s == "on_npu_released").expect("on_npu_released must fire");
    assert_eq!(rel_pos, ev.len() - 1, "on_npu_released must fire strictly after final dec_tail: {ev:?}");
    assert!(ev.iter().any(|s| s == "dec_tail_mid"));

    // 3. park_resident_npu clears lm, flow, AND dec.
    pipe.park_resident_npu().unwrap();
    {
        let g = pipe.resident.lock().unwrap();
        assert!(g.lm.is_none() && g.flow.is_none() && g.dec.is_none());
    }

    // 4. Lower-RAM fallback #1: dec fails alongside lm+flow -> parks flow -> retries dec cleanly (lm stays resident!).
    let be_fb = Arc::new(NpuTrackBe {
        h: Arc::new(AccelBackendHealth::new()),
        opened: Arc::new(Mutex::new(Vec::new())),
        events: Arc::new(Mutex::new(Vec::new())),
        released: Arc::new(AtomicBool::new(false)),
        fail_dec_while_flow_open: Arc::new(AtomicBool::new(true)),
        fail_dec_while_lm_open: Arc::new(AtomicBool::new(false)),
        open_set: Arc::new(Mutex::new(Vec::new())),
    });
    let pipe_fb = AceMusicPipeline::with_backend_and_npu_decoder(assets.clone(), tmp.0.clone(), cfg.clone(), be_fb, meta.clone()).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let cancel = CancelToken::new();
    let _ = pipe_fb.ensure_resident_slot(&pipe_fb.cfg, NpuGroupSlot::Lm, music::shard_ids(), PerfHint::Burst, true, &cancel).unwrap();
    let _ = pipe_fb.ensure_resident_slot(&pipe_fb.cfg, NpuGroupSlot::Flow, &["front_cond", "front_step", "dit0", "dit1", "dit2", "tail"], PerfHint::Balanced, true, &cancel).unwrap();
    pipe_fb.ensure_resident_slot(&pipe_fb.cfg, NpuGroupSlot::Dec, &["dec_pre", "dec_front", "dec_tail_lo", "dec_tail_mid", "dec_tail_hi"], PerfHint::Balanced, true, &cancel).unwrap();
    {
        let g = pipe_fb.resident.lock().unwrap();
        assert!(g.dual_residency_enabled, "dual residency should stay enabled when lm+dec coexist");
        assert!(!g.triple_residency_enabled, "triple residency must disable after OOM fallback");
        assert!(g.flow.is_none(), "flow must be parked when dec falls back");
        assert!(g.lm.is_some() && g.dec.is_some(), "lm and dec should both stay active");
    }

    // 5. Lower-RAM fallback #2: dec fails alongside lm too -> parks lm and opens dec standalone.
    let be_fb2 = Arc::new(NpuTrackBe {
        h: Arc::new(AccelBackendHealth::new()),
        opened: Arc::new(Mutex::new(Vec::new())),
        events: Arc::new(Mutex::new(Vec::new())),
        released: Arc::new(AtomicBool::new(false)),
        fail_dec_while_flow_open: Arc::new(AtomicBool::new(true)),
        fail_dec_while_lm_open: Arc::new(AtomicBool::new(true)),
        open_set: Arc::new(Mutex::new(Vec::new())),
    });
    let pipe_fb2 = AceMusicPipeline::with_backend_and_npu_decoder(assets, tmp.0.clone(), cfg, be_fb2, meta).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let _ = pipe_fb2.ensure_resident_slot(&pipe_fb2.cfg, NpuGroupSlot::Lm, music::shard_ids(), PerfHint::Burst, true, &cancel).unwrap();
    let _ = pipe_fb2.ensure_resident_slot(&pipe_fb2.cfg, NpuGroupSlot::Flow, &["front_cond", "front_step", "dit0", "dit1", "dit2", "tail"], PerfHint::Balanced, true, &cancel).unwrap();
    pipe_fb2.ensure_resident_slot(&pipe_fb2.cfg, NpuGroupSlot::Dec, &["dec_pre", "dec_front", "dec_tail_lo", "dec_tail_mid", "dec_tail_hi"], PerfHint::Balanced, true, &cancel).unwrap();
    {
        let g = pipe_fb2.resident.lock().unwrap();
        assert!(!g.dual_residency_enabled && !g.triple_residency_enabled);
        assert!(g.lm.is_none() && g.flow.is_none() && g.dec.is_some());
    }
}

#[test]
fn triple_residency_fallback_avoids_thrash_and_park_resets_flags() {
    use std::collections::HashSet;
    use voice_runtime::CompiledSubgraph;

    fn group_of(id: &str) -> &'static str {
        if id.starts_with("music") || id == "write" || id == "head" {
            "lm"
        } else if id.starts_with("dec_") {
            "dec"
        } else {
            "flow"
        }
    }

    struct TwoSlotSg {
        id: String,
        group: &'static str,
        h: Arc<AccelBackendHealth>,
        info: voice_hal::plugin_abi::AccelInfo,
        active_groups: Arc<Mutex<HashSet<&'static str>>>,
        open_subgraphs: Arc<Mutex<HashMap<String, usize>>>,
        evicted_groups: Arc<Mutex<Vec<&'static str>>>,
    }
    use std::collections::HashMap;
    impl Drop for TwoSlotSg {
        fn drop(&mut self) {
            let mut sub = self.open_subgraphs.lock().unwrap();
            if let Some(cnt) = sub.get_mut(&self.id) {
                *cnt -= 1;
                if *cnt == 0 {
                    sub.remove(&self.id);
                }
            }
            if !sub.keys().any(|k| group_of(k) == self.group)
                && self.active_groups.lock().unwrap().remove(self.group)
            {
                self.evicted_groups.lock().unwrap().push(self.group);
            }
        }
    }
    impl CompiledSubgraph for TwoSlotSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &voice_hal::plugin_abi::AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn run_raw(
            &self,
            _: &[voice_hal::plugin_abi::TensorIn<'_>],
            outs: &mut [voice_hal::plugin_abi::TensorOut<'_>],
            _: &voice_hal::plugin_abi::AccelRunParams,
        ) -> Result<(), String> {
            for o in outs { o.data.fill(0.0); }
            Ok(())
        }
    }
    struct TwoSlotBe {
        h: Arc<AccelBackendHealth>,
        active_groups: Arc<Mutex<HashSet<&'static str>>>,
        open_subgraphs: Arc<Mutex<HashMap<String, usize>>>,
        evicted_groups: Arc<Mutex<Vec<&'static str>>>,
    }
    impl AccelBackend for TwoSlotBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let group = group_of(id);
            {
                let mut active = self.active_groups.lock().unwrap();
                if !active.contains(group) && active.len() >= 2 {
                    return Err(TtsError::Internal(format!("2-slot capacity exceeded opening {id} (active={active:?})")));
                }
                active.insert(group);
            }
            *self.open_subgraphs.lock().unwrap().entry(id.to_string()).or_insert(0) += 1;
            let info = voice_hal::plugin_abi::AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into(),
            };
            Ok(Arc::new(TwoSlotSg {
                id: id.to_string(),
                group,
                h: self.h.clone(),
                info,
                active_groups: self.active_groups.clone(),
                open_subgraphs: self.open_subgraphs.clone(),
                evicted_groups: self.evicted_groups.clone(),
            }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_triple_2slot");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x99; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let meta = synth_test_npu_decoder_meta();
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        npu_decoder: Some(meta.clone()), align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    for id in meta.subgraph_ids() {
        std::fs::write(tmp.0.join(format!("{id}.audit.json")), format!(r#"{{"subgraph":"{id}","vtcm_mb":8}}"#)).unwrap();
    }

    let active_groups = Arc::new(Mutex::new(HashSet::new()));
    let open_subgraphs = Arc::new(Mutex::new(HashMap::new()));
    let evicted_groups = Arc::new(Mutex::new(Vec::new()));
    let be = Arc::new(TwoSlotBe {
        h: Arc::new(AccelBackendHealth::new()),
        active_groups: active_groups.clone(),
        open_subgraphs: open_subgraphs.clone(),
        evicted_groups: evicted_groups.clone(),
    });
    let pipe = AceMusicPipeline::with_backend_and_npu_decoder(assets.clone(), tmp.0.clone(), cfg.clone(), be, meta.clone()).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let flow_ids = ["front_cond", "front_step", "dit0", "dit1", "dit2", "tail"];
    let dec_ids = ["dec_pre", "dec_front", "dec_tail_lo", "dec_tail_mid", "dec_tail_hi"];
    let cancel = CancelToken::new();

    // 1. 2-slot backend: ensure_triple_resident_unlocked disables triple_residency_enabled, returns Ok(None),
    //    and keeps BOTH Lm and Flow resident with 0 evictions of Flow.
    let res = pipe
        .ensure_triple_resident_unlocked(&pipe.cfg, music::shard_ids(), &flow_ids, &dec_ids, PerfHint::Burst, PerfHint::Balanced, PerfHint::Balanced, &cancel)
        .unwrap();
    assert!(res.is_none());
    assert!(!evicted_groups.lock().unwrap().contains(&"flow"), "Flow must NOT be evicted on triple fallback");
    {
        let g = pipe.resident.lock().unwrap();
        assert!(g.dual_residency_enabled);
        assert!(!g.triple_residency_enabled);
        assert!(g.lm.is_some() && g.flow.is_some() && g.dec.is_none());
    }

    // 2. park_resident_npu resets both dual_residency_enabled and triple_residency_enabled to true.
    {
        let mut g = pipe.resident.lock().unwrap();
        g.dual_residency_enabled = false;
        g.triple_residency_enabled = false;
    }
    pipe.park_resident_npu().unwrap();
    {
        let g = pipe.resident.lock().unwrap();
        assert!(g.dual_residency_enabled && g.triple_residency_enabled);
        assert!(g.lm.is_none() && g.flow.is_none() && g.dec.is_none());
    }

    // 3. Flow+Dec resident under triple_residency_enabled=true when opening Lm fails -> evicts only Dec,
    //    disables triple_residency_enabled, and preserves dual_residency_enabled=true and Flow active.
    evicted_groups.lock().unwrap().clear();
    let _ = pipe.ensure_resident_slot(&pipe.cfg, NpuGroupSlot::Flow, &flow_ids, PerfHint::Balanced, true, &cancel).unwrap();
    let _ = pipe.ensure_resident_slot(&pipe.cfg, NpuGroupSlot::Dec, &dec_ids, PerfHint::Balanced, true, &cancel).unwrap();
    let _ = pipe.ensure_resident_slot(&pipe.cfg, NpuGroupSlot::Lm, music::shard_ids(), PerfHint::Burst, true, &cancel).unwrap();
    {
        let g = pipe.resident.lock().unwrap();
        assert!(g.dual_residency_enabled, "dual residency must stay enabled");
        assert!(!g.triple_residency_enabled, "triple residency must be disabled after evicting Dec");
        assert!(g.lm.is_some() && g.flow.is_some() && g.dec.is_none());
    }
    assert_eq!(evicted_groups.lock().unwrap().as_slice(), &["dec"]);
}

#[test]
fn ace_loaded_model_reports_live_residency_and_footprint() {
    let tmp = crate::TempTestDir::new("ace_loaded_fp");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x71; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let meta = synth_test_npu_decoder_meta();
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        npu_decoder: Some(meta.clone()), align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    for id in meta.subgraph_ids() {
        std::fs::write(tmp.0.join(format!("{id}.audit.json")), format!(r#"{{"subgraph":"{id}","vtcm_mb":8}}"#)).unwrap();
    }
    let model = AceLoadedModel::new(
        Arc::new(AceMusicPipeline::with_backend_and_npu_decoder(
            assets.clone(),
            tmp.0.clone(),
            cfg,
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
            meta,
        ).with_npu(voice_hal::NpuCapability::qualcomm(79, true))),
        "ace-fp",
    );

    // Before opening any slot: Parked, mmap_bytes > 0, resident bytes == 0.
    assert_eq!(model.residency(), ResidencyState::Parked);
    let fp0 = model.memory_footprint();
    assert!(fp0.mmap_bytes > 0, "expected real mmap_bytes from container");
    assert_eq!(fp0.npu_bytes, 0);
    assert_eq!(fp0.cpu_ram_bytes, 0);

    // Opening Dec slot transitions residency to Active and reports NPU bytes,
    // while transient NpuAceDecoder cpu_ram_bytes stays 0 until a decoder is actually live.
    let cancel = CancelToken::new();
    let _ = model
        .pipeline()
        .ensure_resident_slot(&model.pipeline().cfg, NpuGroupSlot::Dec, &["dec_pre", "dec_front", "dec_tail_lo", "dec_tail_mid", "dec_tail_hi"], PerfHint::Balanced, true, &cancel)
        .unwrap();
    assert_eq!(model.residency(), ResidencyState::Active);
    let fp1 = model.memory_footprint();
    assert!(fp1.mmap_bytes > 0);
    assert!(fp1.npu_bytes > 0);
    assert_eq!(fp1.cpu_ram_bytes, 0, "idle resident Dec must not count transient scratch bytes");

    // While an ActiveNpuDecoderBytesGuard is held, cpu_ram_bytes reflects live decoder scratch.
    {
        let _guard = ActiveNpuDecoderBytesGuard::acquire(&model.pipeline().active_npu_decoder_bytes, 12345);
        assert_eq!(model.memory_footprint().cpu_ram_bytes, 12345);
    }
    assert_eq!(model.memory_footprint().cpu_ram_bytes, 0);

    // park_npu transitions back to Parked and clears resident NPU/CPU bytes while preserving mmap_bytes.
    model.park_npu().unwrap();
    assert_eq!(model.residency(), ResidencyState::Parked);
    let fp2 = model.memory_footprint();
    assert_eq!(fp2.mmap_bytes, fp0.mmap_bytes);
    assert_eq!(fp2.npu_bytes, 0);
    assert_eq!(fp2.cpu_ram_bytes, 0);
}

#[test]
fn park_resident_npu_fails_busy_while_gpu_gate_held() {
    let tmp = crate::TempTestDir::new("park_gpu_busy");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x72; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let pipe = AceMusicPipeline::with_backend_and_decoder(
        assets,
        tmp.0.clone(),
        cfg,
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let cancel = CancelToken::new();
    let _ = pipe
        .ensure_resident_slot(&pipe.cfg, NpuGroupSlot::Lm, music::shard_ids(), PerfHint::Burst, true, &cancel)
        .unwrap();
    assert_eq!(pipe.residency_state(), ResidencyState::Active);

    // Holding gpu_gate blocks park_resident_npu() without detaching NPU slots or flipping Parked.
    let ticket = pipe.gpu_gate.allocate_ticket();
    let local_cancel = CancelToken::new();
    let gpu_guard = pipe.gpu_gate.acquire(ticket, &cancel, &local_cancel).unwrap();
    let err = pipe.park_resident_npu().unwrap_err();
    assert!(err.to_string().contains("busy"), "expected busy error, got: {err}");
    assert_eq!(pipe.residency_state(), ResidencyState::Active);
    assert!(pipe.resident.lock().unwrap().lm.is_some());

    // Once gpu_gate is released, park succeeds cleanly.
    drop(gpu_guard);
    pipe.park_resident_npu().unwrap();
    assert_eq!(pipe.residency_state(), ResidencyState::Parked);
    assert!(pipe.resident.lock().unwrap().lm.is_none());
}

#[test]
fn triple_residency_propagates_unhealthy_on_dec_even_with_independent_backend() {
    use std::sync::atomic::AtomicUsize;

    let tmp = crate::TempTestDir::new("triple_unhealthy_dec");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x73; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let meta = synth_test_npu_decoder_meta();
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        npu_decoder: Some(meta.clone()), align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    for id in meta.subgraph_ids() {
        std::fs::write(tmp.0.join(format!("{id}.audit.json")), format!(r#"{{"subgraph":"{id}","vtcm_mb":8}}"#)).unwrap();
    }

    // 1st backend (Lm) and 2nd backend (Flow) are healthy; 3rd backend (Dec) is poisoned.
    let call_idx = Arc::new(AtomicUsize::new(0));
    let call_idx_f = call_idx.clone();
    let factory: Arc<dyn Fn() -> Arc<dyn AccelBackend> + Send + Sync> = Arc::new(move || {
        let idx = call_idx_f.fetch_add(1, Ordering::SeqCst);
        let health = Arc::new(AccelBackendHealth::new());
        if idx == 2 {
            health.poison();
        }
        Arc::new(MockBe { health, opened: Arc::new(Mutex::new(Vec::new())) })
    });
    let pipe = AceMusicPipeline {
        assets,
        cfg,
        fallback_lm_head: music::FallbackLmHead::FusedHead,
        runtime_dir: PathBuf::new(),
        bundle_dir: tmp.0.clone(),
        decoder_backend: AceDecoderBackend::Npu(Box::new(meta)),
        backend_override: None,
        backend_factory: Some(factory),
        text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)),
        resident: Mutex::new(ResidentNpuGroups::new()),
        npu_gate: NpuStageGate::new(),
        gpu_gate: Arc::new(GpuDecodeGate::new()),
        active_npu_decoder_bytes: AtomicU64::new(0),
        thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)),
        npu_cap: Some(voice_hal::NpuCapability::qualcomm(79, true)),
    };
    let err = match pipe.ensure_triple_resident_unlocked(
        &pipe.cfg,
        music::shard_ids(),
        &["front_cond", "front_step", "dit0", "dit1", "dit2", "tail"],
        &["dec_pre", "dec_front", "dec_tail_lo", "dec_tail_mid", "dec_tail_hi"],
        PerfHint::Burst,
        PerfHint::Balanced,
        PerfHint::Balanced,
        &CancelToken::new(),
    ) {
        Ok(_) => panic!("expected unhealthy error for poisoned independent dec backend"),
        Err(err) => err,
    };
    assert!(err.to_string().contains("unhealthy"), "expected unhealthy error, got: {err}");
    // Must NOT silently flip triple_residency_enabled to false when propagating Unhealthy.
    assert!(pipe.resident.lock().unwrap().triple_residency_enabled);
}

#[test]
fn ov16_redo8_window_coverage_for_704f_and_736f() {
    assert_eq!(flow::window_overlap(256), 16);
    assert_eq!(flow::window_redo(256), 8);
    assert_eq!(flow::window_overlap(72), 16);
    assert_eq!(flow::window_redo(72), 8);
    assert_eq!(flow::window_overlap(16), 8);
    assert_eq!(flow::window_redo(16), 8);
    assert_eq!(flow::window_overlap(768), 256);
    assert_eq!(flow::window_redo(768), 16);

    let simulate_windows = |frames: usize, total: usize| -> Vec<(usize, usize, usize, usize)> {
        let max_ov = flow::window_overlap(frames);
        let redo_cap = flow::window_redo(frames);
        let mut rendered = 0usize;
        let mut out = Vec::new();
        while rendered < total {
            let ov = rendered.min(max_ov);
            let start = rendered - ov;
            let end = (start + frames).min(total);
            let redo = ov.min(redo_cap);
            let finalized = if end == total { total } else { end.saturating_sub(redo_cap) };
            out.push((start, end, redo, finalized));
            rendered = end;
        }
        out
    };

    // 704f (28.16s): 3 windows [0..256, 240..496, 480..704], finalized [248, 488, 704].
    assert_eq!(
        simulate_windows(256, 704),
        vec![(0, 256, 0, 248), (240, 496, 8, 488), (480, 704, 8, 704)]
    );
    // 736f (29.44s): 3 exact full 256f windows [0..256, 240..496, 480..736], finalized [248, 488, 736].
    assert_eq!(
        simulate_windows(256, 736),
        vec![(0, 256, 0, 248), (240, 496, 8, 488), (480, 736, 8, 736)]
    );
    // >256f keeps legacy ov256/redo16 behavior.
    assert_eq!(
        simulate_windows(768, 1024),
        vec![(0, 768, 0, 752), (512, 1024, 16, 1024)]
    );
}

#[test]
fn recommended_segment_duration_ms_aligns_npu_vs_vulkan() {
    let tmp = crate::TempTestDir::new("pipe_rec_dur");
    let (cap, pmax, lmax, budget, fp) = (1152, 128, 128, 250, [0x77; 16]);
    let assets_256 = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("m256.qtts"), cap, 256, pmax, lmax, budget, fp,
    ));
    let mk_cfg = |frames: usize, short_dit: Option<crate::config::ShortDitMeta>| AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 1, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit, npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    let meta = synth_test_npu_decoder_meta();
    let be = Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) });
    let dec = Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0))));

    // NPU + cfg.frames == 256 -> 29,440 ms (736f).
    let npu_256 = Arc::new(AceMusicPipeline::with_backend_and_npu_decoder(
        assets_256.clone(), tmp.0.clone(), mk_cfg(256, None), be.clone(), meta.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true)));
    assert_eq!(npu_256.recommended_segment_duration_ms(), 29_440);
    assert_eq!(AceLoadedModel::new(npu_256, "ace-v5").recommended_segment_duration_ms(), 29_440);

    // NPU + short_dit.frames == 256 while cfg.frames == 768 -> 28,160 ms (unequal-width short group).
    let sd_256 = crate::config::ShortDitMeta { frames: 256, dit_seq: budget + 2 + 256, text_budget: None };
    let npu_sd256 = AceMusicPipeline::with_backend_and_npu_decoder(
        assets_256.clone(), tmp.0.clone(), mk_cfg(768, Some(sd_256)), be.clone(), meta.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    assert_eq!(npu_sd256.recommended_segment_duration_ms(), 28_160);

    // NPU + non-256 frames -> 28,160 ms (704f fallback).
    let npu_768 = AceMusicPipeline::with_backend_and_npu_decoder(
        assets_256.clone(), tmp.0.clone(), mk_cfg(768, None), be.clone(), meta,
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    assert_eq!(npu_768.recommended_segment_duration_ms(), 28_160);

    // External/Vulkan + 256f -> 28,160 ms (704f = 3x256f/224s Vulkan blocks).
    let ext_256 = Arc::new(AceMusicPipeline::with_backend_and_decoder(
        assets_256, tmp.0.clone(), mk_cfg(256, None), be, dec,
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true)));
    assert_eq!(ext_256.recommended_segment_duration_ms(), 28_160);
    assert_eq!(AceLoadedModel::new(ext_256, "ace-v4").recommended_segment_duration_ms(), 28_160);
}

#[test]
fn resolve_segment_duration_ms_checks_capacity_backend_and_default() {
    let tmp = crate::TempTestDir::new("pipe_resolve_dur");
    let (cap, pmax, lmax, budget, fp) = (1152, 128, 128, 250, [0x78; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("m256.qtts"), cap, 256, pmax, lmax, budget, fp,
    ));
    let mk_cfg = |frames: usize, short_dit: Option<crate::config::ShortDitMeta>| AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 1, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit, npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    let meta = synth_test_npu_decoder_meta();
    let be = Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) });
    let dec = Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0))));
    let cfg_256 = mk_cfg(256, None);
    let npu_256 = Arc::new(AceMusicPipeline::with_backend_and_npu_decoder(
        assets.clone(), tmp.0.clone(), cfg_256.clone(), be.clone(), meta.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true)));
    let npu_loaded = AceLoadedModel::new(npu_256.clone(), "ace-v5");
    let sd_256 = crate::config::ShortDitMeta { frames: 256, dit_seq: budget + 2 + 256, text_budget: None };
    let npu_sd256 = AceMusicPipeline::with_backend_and_npu_decoder(
        assets.clone(), tmp.0.clone(), mk_cfg(768, Some(sd_256)), be.clone(), meta,
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let ext_256 = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg_256.clone(), be, dec,
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));

    let short_prompt = SongPrompt {
        caption: "warm lofi".into(),
        lyrics: String::new(),
        duration_secs: 28.16,
        max_duration_secs: None,
        bpm: Some(90),
        keyscale: Some("C major".into()),
        timesignature: Some("4/4".into()),
        language: None,
    };
    // Normal lyrics on NPU cfg.frames=256, cap=1152 -> 29,440 ms (736f).
    assert_eq!(npu_256.resolve_segment_duration_ms(&short_prompt), 29_440);
    assert_eq!(npu_loaded.resolve_segment_duration_ms(&short_prompt), 29_440);

    // Build long lyrics whose LM prefix lands strictly in (1152 - 736, 1152 - 704] = (416, 448].
    let max_frames = cfg_256.max_audio_frames();
    let mut long_prompt = short_prompt.clone();
    long_prompt.lyrics = "a".repeat(120);
    loop {
        let prep_704 = prepare_song(&long_prompt, assets.tokenizer(), assets.special_tokens(), &cfg_256, max_frames).unwrap();
        let prefix_len = prep_704.lm_prefix_ids.len();
        if prefix_len + 736 > cap {
            assert!(prefix_len + 704 <= cap, "prefix_len={prefix_len} exceeded 704f budget");
            assert_eq!(prep_704.target_frames, 704);
            break;
        }
        long_prompt.lyrics.push('a');
    }
    let mut long_736 = long_prompt.clone();
    long_736.duration_secs = 29.44;
    assert!(prepare_song(&long_736, assets.tokenizer(), assets.special_tokens(), &cfg_256, max_frames).is_err());
    assert_eq!(npu_256.resolve_segment_duration_ms(&long_prompt), 28_160);
    assert_eq!(npu_loaded.resolve_segment_duration_ms(&long_prompt), 28_160);

    // cfg.frames=768 + short_dit.frames=256 -> stays 28,160 ms even for short lyrics.
    assert_eq!(npu_sd256.resolve_segment_duration_ms(&short_prompt), 28_160);

    // Vulkan/external backend -> stays 28,160 ms.
    assert_eq!(ext_256.resolve_segment_duration_ms(&short_prompt), 28_160);

    // Explicit non-default durations -> returns 0 (leave caller duration unchanged).
    for non_default in [28.15f32, 28.17, 10.0, 5.12] {
        let mut custom = short_prompt.clone();
        custom.duration_secs = non_default;
        assert_eq!(npu_256.resolve_segment_duration_ms(&custom), 0, "duration_secs={non_default}");
        assert_eq!(ext_256.resolve_segment_duration_ms(&custom), 0, "duration_secs={non_default}");
    }
}

#[test]
fn intra_song_ov16_redo8_736f_parity() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct ParitySg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        tail_calls: Arc<AtomicUsize>,
    }
    impl CompiledSubgraph for ParitySg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            if self.id == "tail" { self.tail_calls.fetch_add(1, Ordering::SeqCst); }
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "y" if self.id == "head_raw" => {
                        for r in 0..(o.data.len() / LM_VOCAB) { o.data[r * LM_VOCAB + 2] = 10.0; }
                    }
                    "y" if self.id == "tail" => o.data.fill(0.05),
                    _ => {}
                }
            }
            Ok(())
        }
    }
    struct ParityBe { health: Arc<AccelBackendHealth>, tail_calls: Arc<AtomicUsize> }
    impl AccelBackend for ParityBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(ParitySg { id: id.to_string(), health: self.health.clone(), info, tail_calls: self.tail_calls.clone() }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_ov16_736f");
    let (cap, frames, pmax, lmax, budget, fp) = (1152, 256, 128, 128, 250, [0x66; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
        &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
    ));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 1, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    write_dspark_test_audits(&tmp.0, &cfg);

    // 29.44s = 736f -> exactly 3 windows * 2 NFE (dit_steps=1 + RK2) = 6 tail calls.
    let req = MusicRequest {
        prompt: SongPrompt { caption: "ov16 736f".into(), lyrics: "".into(), max_duration_secs: None, duration_secs: 29.44, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
        seed: 13, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None, is_background: false,
    };
    let s_tails = Arc::new(AtomicUsize::new(0));
    let m_tails = Arc::new(AtomicUsize::new(0));
    let s_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(ParityBe { health: Arc::new(AccelBackendHealth::new()), tail_calls: s_tails.clone() }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let m_pipe = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), cfg.clone(),
        Arc::new(ParityBe { health: Arc::new(AccelBackendHealth::new()), tail_calls: m_tails.clone() }),
        Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    m_pipe.resident.lock().unwrap().dual_residency_enabled = false;
    let s_song = s_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    let m_song = m_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
    assert_eq!(s_song.frames, 736);
    assert_eq!((s_tails.load(Ordering::SeqCst), m_tails.load(Ordering::SeqCst)), (6, 6));
    assert_eq!(s_song.music_tokens, m_song.music_tokens);
    assert_eq!(s_song.latents, m_song.latents);
    assert_eq!(s_song.pcm_stereo, m_song.pcm_stereo);
}

#[test]
fn capabilities_and_capacity_safe_duration_clamping() {
    let tmp = crate::TempTestDir::new("pipe_caps_clamp");
    let (pmax, lmax, budget, fp) = (256, 384, 510, [0x79; 16]);
    let mk_cfg = |cap: usize, frames: usize, dspark: bool, short_dit: Option<crate::config::ShortDitMeta>, varlen: bool| AceConfig {
        backend_id: "qnn".into(), target: "v79".into(),
        capacity: cap,
        frames,
        prefill: 16,
        prompt_len: pmax,
        lyrics_len: lmax,
        dit_seq: budget + 2 + frames,
        loop_depth: 1,
        dit_steps: 1,
        dit_cache: 0,
        tokens: frames,
        varlen,
        prompt_max: pmax,
        lyrics_max: lmax,
        text_budget: budget,
        flat_layout: true,
        model_fp: Some(fp),
        dspark: dspark.then_some(crate::config::DsparkMeta {
            block_size: 8,
            verify_n: 8,
            layers: 5,
            kv_heads: 2,
            head_dim: 256,
            width: DIT_HIDDEN_DIM,
            append_seq: Some(1),
            append_seqs: None,
            markov_asset: None,
        }),
        short_dit,
        npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles::default(),
        solver_override: None,
    };
    let meta = synth_test_npu_decoder_meta();
    let be = Arc::new(MockBe {
        health: Arc::new(AccelBackendHealth::new()),
        opened: Arc::new(Mutex::new(Vec::new())),
    });
    let dec = Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0))));

    // 1. ace-v7-like (cap=3072, frames=256, ov=16, dspark=Some, varlen=true, short_dit budget=126).
    let assets_v7 = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("v7.qtts"), 3072, 256, pmax, lmax, budget, fp,
    ));
    let sd_126 = crate::config::ShortDitMeta { frames: 256, dit_seq: 126 + 2 + 256, text_budget: Some(126) };
    let cfg_v7 = mk_cfg(3072, 256, true, Some(sd_126), true);
    let pipe_v7 = Arc::new(AceMusicPipeline::with_backend_and_npu_decoder(
        assets_v7.clone(), tmp.0.clone(), cfg_v7.clone(), be.clone(), meta.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true)));
    let caps_v7 = pipe_v7.capabilities();
    assert_eq!(caps_v7.capacity, 3072);
    assert_eq!(caps_v7.window_frames, 256);
    assert_eq!(caps_v7.window_overlap_frames, 16);
    assert_eq!(caps_v7.window_stride_frames, 240);
    assert_eq!(caps_v7.recommended_segment_ms, 29_440);
    // Wait: mini tokenizer uses byte-level tokenization; verify max_duration_ms is window-aligned
    // and strictly fits prepare_song! (On real Qwen tokenizer min_prefix <= 176 -> 2896f = 115_840ms.)
    assert!(caps_v7.max_duration_ms >= 50 * 40 && caps_v7.max_duration_ms <= 120_000);
    assert_eq!((caps_v7.max_duration_ms as usize / 40 - 256) % 240, 0);
    assert_eq!(caps_v7.prompt_max_tokens, pmax);
    assert_eq!(caps_v7.lyrics_max_tokens, lmax);
    assert_eq!(caps_v7.text_budget_tokens, budget);
    assert_eq!(caps_v7.short_dit_text_budget_tokens, Some(126));
    assert!(caps_v7.uses_npu_decoder);
    assert!(caps_v7.supports_intra_song_streaming);
    assert_eq!(AceLoadedModel::new(pipe_v7.clone(), "ace-v7").capabilities(), caps_v7);

    // Confirm real math formula directly on a capacity matching exact min_prefix + 2896f.
    let probe = SongPrompt {
        caption: "a".into(),
        lyrics: String::new(),
        duration_secs: 2.0,
        max_duration_secs: None,
        bpm: None,
        keyscale: None,
        timesignature: None,
        language: None,
    };
    let min_pref = prepare_song(&probe, assets_v7.tokenizer(), assets_v7.special_tokens(), &cfg_v7, 3000)
        .unwrap()
        .lm_prefix_ids
        .len();
    // 1 token short of "115.84" duration text safely steps down one window (2656f = 106_240 ms).
    let assets_v7_tight = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("v7t.qtts"), min_pref + 2896 + 4, 256, pmax, lmax, budget, fp,
    ));
    let pipe_v7_tight = AceMusicPipeline::with_backend_and_npu_decoder(
        assets_v7_tight, tmp.0.clone(), mk_cfg(min_pref + 2896 + 4, 256, true, None, true), be.clone(), meta.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    assert_eq!(pipe_v7_tight.capabilities().max_duration_ms, 106_240);

    // With headroom for "duration: 115.84" vs "duration: 2", exact 2896f = 115_840 ms fits.
    let assets_v7_exact = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("v7e.qtts"), min_pref + 2896 + 8, 256, pmax, lmax, budget, fp,
    ));
    let pipe_v7_exact = AceMusicPipeline::with_backend_and_npu_decoder(
        assets_v7_exact, tmp.0.clone(), mk_cfg(min_pref + 2896 + 8, 256, true, None, true), be.clone(), meta.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    assert_eq!(pipe_v7_exact.capabilities().max_duration_ms, 115_840);

    // 2. ace-v6-like (cap=1152, frames=256, ov=16): 60s request clamps downward to window-aligned ms.
    let assets_v6 = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("v6.qtts"), 1152, 256, pmax, lmax, budget, fp,
    ));
    let cfg_v6 = mk_cfg(1152, 256, true, None, true);
    let pipe_v6 = AceMusicPipeline::with_backend_and_npu_decoder(
        assets_v6.clone(), tmp.0.clone(), cfg_v6.clone(), be.clone(), meta.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let caps_v6 = pipe_v6.capabilities();
    assert!(caps_v6.max_duration_ms <= 39_040);
    assert_eq!((caps_v6.max_duration_ms as usize / 40 - 256) % 240, 0);
    let req_60 = SongPrompt {
        caption: "warm piano".into(),
        lyrics: String::new(),
        duration_secs: 60.0,
        max_duration_secs: None,
        bpm: Some(90),
        keyscale: Some("C major".into()),
        timesignature: Some("4/4".into()),
        language: None,
    };
    let clamped_60 = pipe_v6.resolve_segment_duration_ms(&req_60);
    assert!(clamped_60 > 0 && clamped_60 <= 39_040, "clamped_60={clamped_60}");
    let mut check_60 = req_60.clone();
    check_60.duration_secs = clamped_60 as f32 / 1000.0;
    assert!(prepare_song(&check_60, assets_v6.tokenizer(), assets_v6.special_tokens(), &cfg_v6, 1152).is_ok());

    // Exact cap = min_pref + 976 + 8 (room for "duration: 39.04" vs "duration: 2") -> 39_040 ms.
    let assets_v6_exact = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("v6e.qtts"), min_pref + 976 + 8, 256, pmax, lmax, budget, fp,
    ));
    let pipe_v6_exact = AceMusicPipeline::with_backend_and_npu_decoder(
        assets_v6_exact, tmp.0.clone(), mk_cfg(min_pref + 976 + 8, 256, true, None, true), be.clone(), meta.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    assert_eq!(pipe_v6_exact.capabilities().max_duration_ms, 39_040);

    // 3. 250-300 Chinese chars on cap=3072: requesting 115.84s clamps safely down to a fitting window.
    let zh_lyrics = "夜风吹过长街灯影轻摇".repeat(28); // 280 chars (840 bytes on byte tokenizer)
    let zh_prompt = SongPrompt {
        caption: "indie ballad".into(),
        lyrics: zh_lyrics,
        duration_secs: 115.84,
        max_duration_secs: None,
        bpm: Some(88),
        keyscale: Some("G major".into()),
        timesignature: Some("4/4".into()),
        language: Some("zh".into()),
    };
    let zh_clamped = pipe_v7.resolve_segment_duration_ms(&zh_prompt);
    if zh_clamped > 0 {
        assert!(zh_clamped < 115_840, "expected downward clamp for 280 Chinese chars");
        let mut zh_check = zh_prompt.clone();
        zh_check.duration_secs = zh_clamped as f32 / 1000.0;
        let max_f = cfg_v7.max_audio_frames();
        let prep = prepare_song(&zh_check, assets_v7.tokenizer(), assets_v7.special_tokens(), &cfg_v7, max_f).unwrap();
        assert!(prep.lm_prefix_ids.len() + prep.target_frames <= cfg_v7.capacity);
    }

    // 4. Already-fitting explicit duration returns 0 (caller duration untouched).
    let req_10 = SongPrompt { duration_secs: 10.0, ..req_60.clone() };
    assert_eq!(pipe_v6.resolve_segment_duration_ms(&req_10), 0);
    assert_eq!(pipe_v7.resolve_segment_duration_ms(&req_10), 0);
    let req_60_v7 = SongPrompt { duration_secs: 60.0, ..req_60.clone() };
    assert_eq!(pipe_v7.resolve_segment_duration_ms(&req_60_v7), 0);

    // 5. Out-of-range duration and over-budget even at 2.0s fail closed with 0.
    let mut too_short = req_60.clone();
    too_short.duration_secs = 1.5;
    assert_eq!(pipe_v7.resolve_segment_duration_ms(&too_short), 0);
    let mut too_long = req_60.clone();
    too_long.duration_secs = 600.5;
    assert_eq!(pipe_v7.resolve_segment_duration_ms(&too_long), 0);
    let assets_tiny = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("tiny.qtts"), 260, 256, pmax, lmax, budget, fp,
    ));
    let pipe_tiny = AceMusicPipeline::with_backend_and_npu_decoder(
        assets_tiny, tmp.0.clone(), mk_cfg(260, 256, false, None, false), be.clone(), meta.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    assert_eq!(pipe_tiny.capabilities().max_duration_ms, 0);
    assert!(!pipe_tiny.capabilities().supports_intra_song_streaming);
    assert_eq!(pipe_tiny.resolve_segment_duration_ms(&req_10), 0);

    // 6. Default 28.16s when even 704f overflows capacity clamps downward cleanly.
    let cap_small = min_pref + 400; // fits 256f (10.24s) but NOT 704f (28.16s)
    let assets_small = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("small.qtts"), cap_small, 256, pmax, lmax, budget, fp,
    ));
    let pipe_small = AceMusicPipeline::with_backend_and_decoder(
        assets_small, tmp.0.clone(), mk_cfg(cap_small, 256, true, None, true), be, dec,
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let def_small = SongPrompt { duration_secs: 28.16, ..probe.clone() };
    let clamped_def = pipe_small.resolve_segment_duration_ms(&def_small);
    assert!(clamped_def > 0 && clamped_def < 28_160, "clamped_def={clamped_def}");

    // 7. Regression for IEEE-754 rounding on 1936f (77.44s) and every aligned 256f window candidate:
    //    `(1936 as f64 / 25.0) as f32` must round-trip to target_frames == 1936 (not 1935), and
    //    clamping a 105s request when 1936f fits (but 2176f does not) must return 77_440 ms.
    let probe_1936 = SongPrompt { duration_secs: 77.44, ..probe.clone() };
    let pref_1936 = prepare_song(
        &probe_1936, assets_v7.tokenizer(), assets_v7.special_tokens(), &cfg_v7, 3072,
    ).unwrap().lm_prefix_ids.len();
    let cap_1936 = pref_1936 + 1936 + 16; // fits 1936f (77.44s) cleanly, cannot fit 2176f (87.04s)
    assert!(pref_1936 + 2176 > cap_1936);
    let assets_1936 = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("c1936.qtts"), cap_1936, 256, pmax, lmax, budget, fp,
    ));
    let pipe_1936 = AceMusicPipeline::with_backend_and_npu_decoder(
        assets_1936, tmp.0.clone(), mk_cfg(cap_1936, 256, true, None, true),
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
        meta.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let req_105 = SongPrompt { duration_secs: 105.0, ..probe.clone() };
    assert_eq!(pipe_1936.resolve_segment_duration_ms(&req_105), 77_440);
    assert_eq!(pipe_1936.capabilities().max_duration_ms, 77_440);

    // 8. Decoupled max_duration_secs: valid ceiling preserves duration_secs probing,
    //    over-capacity duration_secs still clamps downward, invalid ceilings return 0.
    let decoupled_fit = SongPrompt { duration_secs: 48.64, max_duration_secs: Some(77.44), ..probe.clone() };
    assert_eq!(pipe_v7.resolve_segment_duration_ms(&decoupled_fit), 0);
    let decoupled_clamp = SongPrompt { duration_secs: 105.0, max_duration_secs: Some(120.0), ..probe.clone() };
    assert_eq!(pipe_1936.resolve_segment_duration_ms(&decoupled_clamp), 77_440);
    for bad_max in [48.63, f32::NAN, f32::INFINITY, 600.1] {
        let bad = SongPrompt { duration_secs: 48.64, max_duration_secs: Some(bad_max), ..probe.clone() };
        assert_eq!(pipe_v7.resolve_segment_duration_ms(&bad), 0, "bad_max={bad_max}");
    }

    // 9. P1 #1: explicit max_duration_secs in [28.16, 29.44) suppresses default 28.16 -> 29.44 upgrade.
    let def_29 = SongPrompt { duration_secs: 28.16, max_duration_secs: Some(29.0), ..probe.clone() };
    let def_2944 = SongPrompt { duration_secs: 28.16, max_duration_secs: Some(29.44), ..probe.clone() };
    assert_eq!(pipe_v7.resolve_segment_duration_ms(&def_29), 28_160);
    assert_eq!(pipe_v7.resolve_segment_duration_ms(&def_2944), 29_440);

    // 10. P1 #2: non-window-aligned 1900 usable frames clamps 77.44/106.24 to 67.84 (1696f).
    let cap_1900 = pref_1936 + 1900;
    let assets_1900 = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("c1900.qtts"), cap_1900, 256, pmax, lmax, budget, fp,
    ));
    let pipe_1900 = AceMusicPipeline::with_backend_and_npu_decoder(
        assets_1900.clone(), tmp.0.clone(), mk_cfg(cap_1900, 256, true, None, true),
        Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
        meta.clone(),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let req_77_106 = SongPrompt { duration_secs: 77.44, max_duration_secs: Some(106.24), ..probe.clone() };
    assert_eq!(pipe_1900.resolve_segment_duration_ms(&req_77_106), 67_840);
    let clamped_67 = SongPrompt { duration_secs: 67.84, max_duration_secs: Some(67.84), ..probe.clone() };
    assert_eq!(
        prepare_song(&clamped_67, assets_1900.tokenizer(), assets_1900.special_tokens(), &mk_cfg(cap_1900, 256, true, None, true), 2896)
            .unwrap()
            .target_frames,
        1696
    );

    // 11. Dynamic capacity scaling beyond 120s and beyond 16 windows without hardcoded ceilings:
    //     - exact min_pref + 3856f + 8 -> 154_240 ms (16 windows)
    //     - cap=4096 with byte-level test tokenizer -> steps cleanly to 3616f = 144_640 ms
    //     - exact min_pref + 5776f + 8 and cap=6144 -> 5776f = 231_040 ms (24 windows, proving `frames * 16` cap is removed)
    for (cap, exp_max_ms, fit_secs, over_secs) in [
        (min_pref + 3856 + 8, 154_240u32, 144.64f32, 200.0f32),
        (4096usize, 144_640u32, 135.04f32, 200.0f32),
        (min_pref + 5776 + 8, 231_040u32, 211.84f32, 300.0f32),
        (6144usize, 231_040u32, 211.84f32, 300.0f32),
    ] {
        let assets_hi = Arc::new(crate::assets::tests::open_synth_assets(
            &tmp.0.join(format!("hi_{cap}.qtts")), cap, 256, pmax, lmax, budget, fp,
        ));
        let cfg_hi = mk_cfg(cap, 256, true, None, true);
        let pipe_hi = AceMusicPipeline::with_backend_and_npu_decoder(
            assets_hi, tmp.0.clone(), cfg_hi,
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
            meta.clone(),
        ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
        assert_eq!(pipe_hi.capabilities().max_duration_ms, exp_max_ms, "cap={cap}");
        let fit_req = SongPrompt { duration_secs: fit_secs, max_duration_secs: Some(exp_max_ms as f32 / 1000.0), ..probe.clone() };
        assert_eq!(pipe_hi.resolve_segment_duration_ms(&fit_req), 0, "cap={cap} fit_secs={fit_secs}");
        let over_req = SongPrompt { duration_secs: over_secs, max_duration_secs: None, ..probe.clone() };
        assert_eq!(pipe_hi.resolve_segment_duration_ms(&over_req), exp_max_ms, "cap={cap} over_secs={over_secs}");
    }

    // Exhaustive round-trip check across all aligned 256f windows and protocol frame range 50..=15000.
    for frames in 50usize..=15_000 {
        let dur_f32 = ((frames as f64) / 25.0) as f32;
        let roundtrip = crate::frontend::duration_secs_to_frames(dur_f32, 50, 15_000);
        assert_eq!(roundtrip, frames, "f64/25 -> f32 roundtrip failed for frames={frames}");
    }
}

#[test]
fn stateful_lm_early_eos_emits_final_reconciled_progress() {
    struct EosStatefulSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        eos_at: usize,
        prefix_len: usize,
    }
    impl CompiledSubgraph for EosStatefulSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
            for o in outs {
                o.data.fill(0.0);
                if self.id == "music5" && o.name.to_str().unwrap_or("") == "hidden_out" {
                    let rows = o.data.len() / LM_WIDTH;
                    for r in 0..rows {
                        if pos + r >= self.prefix_len && (pos + r - self.prefix_len) >= self.eos_at {
                            o.data[r * LM_WIDTH] = 50.0;
                        }
                    }
                } else if self.id == "head" {
                    o.data[1] = 1.0;
                }
            }
            Ok(())
        }
    }
    struct EosStatefulBe { health: Arc<AccelBackendHealth>, eos_at: usize, prefix_len: usize }
    impl AccelBackend for EosStatefulBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(EosStatefulSg { id: id.to_string(), health: self.health.clone(), info, eos_at: self.eos_at, prefix_len: self.prefix_len }))
        }
    }

    let tmp = crate::TempTestDir::new("stateful_eos_prog");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    let prompt = SongPrompt { caption: "early eos".into(), lyrics: "".into(), duration_secs: 2.0, max_duration_secs: None, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None };
    let lm_prefix_ids = prepare_song(&prompt, assets.tokenizer(), assets.special_tokens(), &cfg, 72).unwrap().lm_prefix_ids;
    let be: Arc<dyn AccelBackend> = Arc::new(EosStatefulBe { health: Arc::new(AccelBackendHealth::new()), eos_at: 4, prefix_len: lm_prefix_ids.len() });
    let exp = ExpectedRecurrent { capacity: cfg.capacity, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
    let flash = Flash::from_backend(
        be, &tmp.0, music::shard_ids(), PerfHint::Burst, Some(exp),
        cfg.flat_layout, cfg.model_fp, Some((assets.model_fp(), assets.dims_tuple())),
    ).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    flash.activate_npu().unwrap();
    let mut prog = Vec::new();
    let mut cb = |cur: usize, tot: usize| prog.push((cur, tot));
    let toks = music::generate_stateful_in_memory(
        &flash, &assets, &cfg, &lm_prefix_ids, 20, 7,
        SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
        Some(&mut cb), &CancelToken::new(),
    ).unwrap();
    assert!(toks.len() < 20 && !toks.is_empty(), "expected early EOS, got len={}", toks.len());
    assert_eq!(prog.last().copied(), Some((toks.len(), toks.len())));
}

#[test]
fn sync_external_decoder_holds_lease_and_cancels_cleanly() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct SeqSg {
        id: String,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        events: Arc<Mutex<Vec<String>>>,
        dec_calls: Arc<AtomicUsize>,
    }
    impl CompiledSubgraph for SeqSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            // Confirm no vocoder call overlaps with a subsequent LM/Flow step after release.
            if self.id == "dspark_draft" && self.dec_calls.load(Ordering::SeqCst) > 0 {
                self.events.lock().unwrap().push("draft_after_dec".to_string());
            }
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head_raw" {
                    let cols = LM_VOCAB;
                    let rows = o.data.len() / cols;
                    for r in 0..rows { o.data[r * cols + 1] = 5.0; }
                } else if self.id == "tail" {
                    o.data.fill(0.1);
                }
            }
            Ok(())
        }
    }
    struct SeqBe {
        health: Arc<AccelBackendHealth>,
        events: Arc<Mutex<Vec<String>>>,
        dec_calls: Arc<AtomicUsize>,
    }
    impl AccelBackend for SeqBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into(),
            };
            Ok(Arc::new(SeqSg {
                id: id.to_string(),
                health: self.health.clone(),
                info,
                events: self.events.clone(),
                dec_calls: self.dec_calls.clone(),
            }))
        }
    }
    struct SeqDec {
        calls: Arc<AtomicUsize>,
        released_before_dec: Arc<AtomicBool>,
        npu_released: Arc<AtomicBool>,
        events: Arc<Mutex<Vec<String>>>,
        main_thread: std::thread::ThreadId,
        ran_on_main_thread: Arc<AtomicBool>,
    }
    impl LatentDecoder for SeqDec {
        fn prefers_sequential_decode(&self) -> bool { true }
        fn decode_128(&self, lat: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            assert_eq!((lat.len(), out.len()), (DECODER_CHUNK_FRAMES * LATENT_DIM, DECODER_SPEC_FLOATS));
            if std::thread::current().id() == self.main_thread {
                self.ran_on_main_thread.store(true, Ordering::SeqCst);
            }
            if self.npu_released.load(Ordering::SeqCst) {
                self.released_before_dec.store(true, Ordering::SeqCst);
            }
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            self.events.lock().unwrap().push(format!("dec_{idx}"));
            out.fill(0.0);
            let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
            for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
            Ok(())
        }
    }

    let tmp = crate::TempTestDir::new("sync_ext_dec");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x66; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
        &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
    ));
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(crate::config::DsparkMeta {
            block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256,
            width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None,
        }),
        short_dit: None, npu_decoder: None, align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &cfg);
    write_dspark_test_audits(&tmp.0, &cfg);

    let make_pipe = || {
        let events = Arc::new(Mutex::new(Vec::new()));
        let dec_calls = Arc::new(AtomicUsize::new(0));
        let npu_released = Arc::new(AtomicBool::new(false));
        let released_before_dec = Arc::new(AtomicBool::new(false));
        let ran_on_main = Arc::new(AtomicBool::new(false));
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(),
            tmp.0.clone(),
            cfg.clone(),
            Arc::new(SeqBe { health: Arc::new(AccelBackendHealth::new()), events: events.clone(), dec_calls: dec_calls.clone() }),
            Arc::new(SeqDec {
                calls: dec_calls.clone(),
                released_before_dec: released_before_dec.clone(),
                npu_released: npu_released.clone(),
                events: events.clone(),
                main_thread: std::thread::current().id(),
                ran_on_main_thread: ran_on_main.clone(),
            }),
        ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
        pipe.resident.lock().unwrap().dual_residency_enabled = true;
        (pipe, events, dec_calls, npu_released, released_before_dec, ran_on_main)
    };

    // 1. Sequential intra-song stream holds lease until final vocoder tile completes.
    let (pipe, events, dec_calls, npu_released, released_before_dec, ran_on_main) = make_pipe();
    let req = MusicRequest {
        prompt: SongPrompt {
            caption: "calm piano".into(), lyrics: "".into(),
            max_duration_secs: None, duration_secs: 6.0, // 150 frames > 72 (triggers intra-song)
            bpm: Some(90), keyscale: Some("C major".into()), timesignature: Some("4/4".into()), language: None,
        },
        seed: 11,
        sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None,
        is_background: false,
    };
    let mut pcm = Vec::new();
    let mut prog = Vec::new();
    let mut modes = Vec::new();
    let mut on_prog = |p| prog.push(p);
    let mut on_pcm = |c: &[f32]| pcm.extend_from_slice(c);
    let mut on_rel = |_: &[f32]| {
        npu_released.store(true, Ordering::SeqCst);
        events.lock().unwrap().push("npu_release".to_string());
    };
    let mut on_mode = |m: bool| modes.push(m);
    let mut hooks = AceStreamHooks::new(&mut on_prog, &mut on_pcm);
    hooks.on_npu_released = Some(&mut on_rel);
    hooks.on_decoder_mode_256 = Some(&mut on_mode);
    let info = pipe.generate_streaming(&req, &CancelToken::new(), &mut hooks).unwrap();

    let expected_samples = info.frames * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS;
    assert_eq!(info.total_samples, expected_samples);
    assert_eq!(pcm.len(), expected_samples);
    assert!(dec_calls.load(Ordering::SeqCst) >= 2);
    assert!(ran_on_main.load(Ordering::SeqCst), "sequential decoder must run on caller thread");
    assert!(!released_before_dec.load(Ordering::SeqCst), "NPU/ANE lease must remain held until final vocoder tile finishes");
    assert!(npu_released.load(Ordering::SeqCst));
    assert_eq!(modes, vec![false]);
    let evs = events.lock().unwrap();
    let rel_pos = evs.iter().position(|e| e == "npu_release").expect("npu_release event");
    assert!(evs[rel_pos + 1..].iter().all(|e| !e.starts_with("dec_")));
    assert_eq!(
        prog.iter().rfind(|p| p.stage == MusicStage::DecodingAudio).map(|p| (p.current, p.total)),
        Some((expected_samples, expected_samples))
    );

    // 2. Cancel inside on_pcm_chunk returns Cancelled, omits final progress, and releases lease.
    let (pipe2, _, dec_calls2, npu_released2, _, _) = make_pipe();
    let cancel = CancelToken::new();
    let mut chunks2 = 0usize;
    let mut prog2 = Vec::new();
    let mut on_prog2 = |p| prog2.push(p);
    let mut on_pcm2 = |_: &[f32]| {
        chunks2 += 1;
        if chunks2 == 1 { cancel.cancel(); }
    };
    let mut on_rel2 = |_: &[f32]| { npu_released2.store(true, Ordering::SeqCst); };
    let mut hooks2 = AceStreamHooks::new(&mut on_prog2, &mut on_pcm2);
    hooks2.on_npu_released = Some(&mut on_rel2);
    let res = pipe2.generate_streaming(&req, &cancel, &mut hooks2);
    assert!(matches!(res, Err(TtsError::Cancelled)));
    assert_eq!(chunks2, 1);
    assert!(dec_calls2.load(Ordering::SeqCst) >= 1);
    assert!(!npu_released2.load(Ordering::SeqCst), "cancelled run must abort without firing on_npu_released");
    assert!(!prog2.iter().any(|p| p.stage == MusicStage::DecodingAudio && p.current == p.total));
}

#[test]
fn sync_external_decoder_monolithic_fallback_and_error_paths() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct MonoBe {
        health: Arc<AccelBackendHealth>,
    }
    impl AccelBackend for MonoBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into(),
            };
            Ok(Arc::new(MockSg { id: id.to_string(), health: self.health.clone(), info }))
        }
    }

    struct OrderDec {
        calls: Arc<AtomicUsize>,
        npu_released: Arc<AtomicBool>,
        released_before_dec: Arc<AtomicBool>,
        events: Arc<Mutex<Vec<String>>>,
        main_thread: std::thread::ThreadId,
        ran_on_main: Arc<AtomicBool>,
        fail_on_call: Option<usize>,
        block_last_call: bool,
    }
    impl LatentDecoder for OrderDec {
        fn prefers_sequential_decode(&self) -> bool { true }
        fn decode_128(&self, lat: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            assert_eq!((lat.len(), out.len()), (DECODER_CHUNK_FRAMES * LATENT_DIM, DECODER_SPEC_FLOATS));
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            if std::thread::current().id() == self.main_thread {
                self.ran_on_main.store(true, Ordering::SeqCst);
            }
            if self.block_last_call && idx >= 1 {
                // Simulate a slow final vocoder tile; `npu_released` must stay false throughout
                // and `timings.flow_ms` must exclude this synchronous decode duration.
                std::thread::sleep(Duration::from_millis(40));
            }
            if self.npu_released.load(Ordering::SeqCst) {
                self.released_before_dec.store(true, Ordering::SeqCst);
            }
            if self.fail_on_call == Some(idx) {
                return Err(TtsError::Internal("simulated vocoder failure".into()));
            }
            self.events.lock().unwrap().push(format!("dec_{idx}"));
            out.fill(0.0);
            let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
            for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
            Ok(())
        }
    }

    let tmp_mono = crate::TempTestDir::new("sync_ext_mono_nods");
    let tmp_ds = crate::TempTestDir::new("sync_ext_mono_ds");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x77; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
        &tmp_mono.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
    ));
    let no_dspark_cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    let dspark_cfg = AceConfig {
        dspark: Some(crate::config::DsparkMeta {
            block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256,
            width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None,
        }),
        ..no_dspark_cfg.clone()
    };
    write_audits(&tmp_mono.0, &no_dspark_cfg);
    write_audits(&tmp_ds.0, &dspark_cfg);
    write_dspark_test_audits(&tmp_ds.0, &dspark_cfg);

    let run_case = |dir: &Path, cfg: &AceConfig, dual_res: bool, secs: f32, fail_on_call: Option<usize>, block_last: bool| {
        let calls = Arc::new(AtomicUsize::new(0));
        let npu_released = Arc::new(AtomicBool::new(false));
        let released_before_dec = Arc::new(AtomicBool::new(false));
        let events = Arc::new(Mutex::new(Vec::new()));
        let ran_on_main = Arc::new(AtomicBool::new(false));
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(),
            dir.to_path_buf(),
            cfg.clone(),
            Arc::new(MonoBe { health: Arc::new(AccelBackendHealth::new()) }),
            Arc::new(OrderDec {
                calls: calls.clone(),
                npu_released: npu_released.clone(),
                released_before_dec: released_before_dec.clone(),
                events: events.clone(),
                main_thread: std::thread::current().id(),
                ran_on_main: ran_on_main.clone(),
                fail_on_call,
                block_last_call: block_last,
            }),
        ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
        pipe.resident.lock().unwrap().dual_residency_enabled = dual_res;
        let req = MusicRequest {
            prompt: SongPrompt {
                caption: "warm synth".into(), lyrics: "".into(),
                max_duration_secs: None, duration_secs: secs,
                bpm: Some(90), keyscale: Some("C major".into()), timesignature: Some("4/4".into()), language: None,
            },
            seed: 9,
            sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None,
            is_background: false,
        };
        let mut pcm = Vec::new();
        let mut prog = Vec::new();
        let mut on_prog = |p| prog.push(p);
        let mut on_pcm = |c: &[f32]| {
            events.lock().unwrap().push("pcm".to_string());
            pcm.extend_from_slice(c);
        };
        let mut on_mode = |m: bool| events.lock().unwrap().push(format!("mode_{m}"));
        let mut on_rel = |_: &[f32]| {
            npu_released.store(true, Ordering::SeqCst);
            events.lock().unwrap().push("npu_release".to_string());
        };
        let mut hooks = AceStreamHooks::new(&mut on_prog, &mut on_pcm);
        hooks.on_decoder_mode_256 = Some(&mut on_mode);
        hooks.on_npu_released = Some(&mut on_rel);
        let res = pipe.generate_streaming(&req, &CancelToken::new(), &mut hooks);
        (res, pcm, events, calls, npu_released, released_before_dec, ran_on_main)
    };

    // 1. Single-window (no DSpark): synchronous on caller thread, mode emitted strictly before first PCM.
    let (res, pcm, evs, calls, rel, rel_early, on_main) = run_case(&tmp_mono.0, &no_dspark_cfg, true, 2.0, None, false);
    let info = res.unwrap();
    assert_eq!(pcm.len(), info.total_samples);
    assert!(calls.load(Ordering::SeqCst) >= 1 && on_main.load(Ordering::SeqCst));
    assert!(rel.load(Ordering::SeqCst) && !rel_early.load(Ordering::SeqCst));
    {
        let e = evs.lock().unwrap();
        let mode_pos = e.iter().position(|s| s == "mode_false").expect("mode_false event");
        let pcm_pos = e.iter().position(|s| s == "pcm").expect("pcm event");
        assert!(mode_pos < pcm_pos, "on_decoder_mode_256 must fire before first PCM chunk: {e:?}");
        let rel_pos = e.iter().position(|s| s == "npu_release").expect("npu_release event");
        assert!(e[rel_pos + 1..].iter().all(|s| !s.starts_with("dec_")));
    }

    // 2. Residency-downgraded multi-window DSpark with blocking final tile: lease held until tile ends
    //    AND `timings.flow_ms` must NOT double-count synchronous `decode_ms`.
    let (res2, pcm2, evs2, calls2, rel2, rel_early2, on_main2) = run_case(&tmp_ds.0, &dspark_cfg, false, 6.0, None, true);
    let info2 = res2.unwrap();
    assert_eq!(pcm2.len(), info2.total_samples);
    assert!(calls2.load(Ordering::SeqCst) >= 2 && on_main2.load(Ordering::SeqCst));
    assert!(rel2.load(Ordering::SeqCst) && !rel_early2.load(Ordering::SeqCst));
    assert!(
        info2.timings.decode_ms >= 35.0,
        "expected injected 40ms decode sleep in decode_ms, got {}",
        info2.timings.decode_ms
    );
    let stage_sum = info2.timings.text_ms
        + info2.timings.lm_ms
        + info2.timings.flow_ms
        + info2.timings.decode_ms;
    assert!(
        stage_sum <= info2.timings.total_ms + 5.0,
        "stage timings must not double-count synchronous decode_ms: sum={stage_sum:.2}ms > total={:.2}ms (flow={:.2}, dec={:.2})",
        info2.timings.total_ms,
        info2.timings.flow_ms,
        info2.timings.decode_ms,
    );
    {
        let e = evs2.lock().unwrap();
        let mode_pos = e.iter().position(|s| s == "mode_false").expect("mode_false event");
        let pcm_pos = e.iter().position(|s| s == "pcm").expect("pcm event");
        assert!(mode_pos < pcm_pos);
        let rel_pos = e.iter().position(|s| s == "npu_release").expect("npu_release event");
        assert!(e[rel_pos + 1..].iter().all(|s| !s.starts_with("dec_")));
    }

    // 3. Final-tile error path: returns Err, does NOT fire on_npu_released, and cleanly releases lease.
    let (res3, _, _, calls3, rel3, _, _) = run_case(&tmp_ds.0, &dspark_cfg, false, 6.0, Some(1), false);
    assert!(res3.is_err());
    assert!(calls3.load(Ordering::SeqCst) >= 2);
    assert!(!rel3.load(Ordering::SeqCst), "error path must not fire on_npu_released");
}

#[test]
fn pipeline_rejects_mismatched_backend_before_opening_subgraphs() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingBe {
        id: &'static str,
        tag: &'static str,
        health: Arc<AccelBackendHealth>,
        opens: Arc<AtomicUsize>,
    }
    impl AccelBackend for CountingBe {
        fn backend_id(&self) -> &str { self.id }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag(self.tag).unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.opens.fetch_add(1, Ordering::SeqCst);
            let info = AccelInfo {
                abi_version: 3, max_batch: 1, flags: 0,
                backend_id: self.id.into(), target_tag: self.tag.into(), backend_name: "mock".into(),
            };
            Ok(Arc::new(MockSg { id: id.to_string(), health: self.health.clone(), info }))
        }
    }

    let tmp = crate::TempTestDir::new("backend_mismatch");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x88; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(
        &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp,
    ));
    let qnn_cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    let coreml_cfg = AceConfig { backend_id: "coreml".into(), target: "ane".into(), ..qnn_cfg.clone() };
    write_audits(&tmp.0, &qnn_cfg);

    let req = MusicRequest {
        prompt: SongPrompt {
            caption: "test mismatch".into(), lyrics: "".into(),
            max_duration_secs: None, duration_secs: 2.0,
            bpm: Some(90), keyscale: Some("C major".into()), timesignature: Some("4/4".into()), language: None,
        },
        seed: 1,
        sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None,
        is_background: false,
    };

    for (cfg, be_id, be_tag) in [
        (&coreml_cfg, "qnn", "qnn:v79"),
        (&qnn_cfg, "coreml", "coreml:ane"),
        (&qnn_cfg, "qnn", "qnn:v73"),
    ] {
        let opens = Arc::new(AtomicUsize::new(0));
        let be = Arc::new(CountingBe {
            id: be_id, tag: be_tag, health: Arc::new(AccelBackendHealth::new()), opens: opens.clone(),
        });
        // open_with_backend fails fast with InvalidArgument before opening anything.
        let open_res = AceMusicPipeline::open_with_backend(
            assets.clone(), None, tmp.0.clone(), cfg.clone(), 0, Some(be.clone()),
        );
        assert!(matches!(open_res, Err(TtsError::InvalidArgument(_))), "expected InvalidArgument for {be_id}/{be_tag}");
        assert_eq!(opens.load(Ordering::SeqCst), 0);

        // open_group (via generate_song on with_backend_and_decoder) also rejects before opening any subgraph.
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(), be, Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
        let run_res = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {});
        assert!(matches!(run_res, Err(TtsError::InvalidArgument(_))), "expected InvalidArgument in open_group for {be_id}/{be_tag}");
        assert_eq!(opens.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn serial_pipeline_fires_lyric_alignment_before_pcm_and_returns_none_without_align_attn() {
    use crate::config::AlignAttnMeta;
    use voice_align::lyric_align::LyricAlignmentTimeline;

    const ALIGN_CAP: usize = 256;
    struct AlignPipeSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo }
    impl CompiledSubgraph for AlignPipeSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], p: &AccelRunParams) -> Result<(), String> {
            let pos = (p.seq_pos & 0x00FF_FFFF) as usize;
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "y" if self.id == "head" => o.data[1] = 5.0,
                    "y" if self.id == "tail" => o.data.fill(0.1),
                    "align_attn" => {
                        let cols = o.dims[1] as usize;
                        let rows = o.dims[0] as usize;
                        for r in 0..rows {
                            let row = &mut o.data[r * cols..(r + 1) * cols];
                            // Light up the lyrics token window strongly across frames.
                            let fill_hi = if (pos + r).is_multiple_of(2) { 0.9 } else { 0.8 };
                            for slot in row.iter_mut().take(ALIGN_CAP) {
                                *slot = fill_hi;
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
    }
    struct AlignPipeBe { health: Arc<AccelBackendHealth> }
    impl AccelBackend for AlignPipeBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(AlignPipeSg { id: id.to_string(), health: self.health.clone(), info }))
        }
    }

    let tmp = crate::TempTestDir::new("pipe_align");
    let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
    let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
    let base_cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None, npu_decoder: None,
        align_attn: None, render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_audits(&tmp.0, &base_cfg);
    let req = MusicRequest {
        prompt: SongPrompt {
            caption: "bright pop".into(),
            lyrics: "[Chorus]\nHello world\nShine bright".into(),
            max_duration_secs: None, duration_secs: 2.0,
            bpm: Some(120), keyscale: Some("C major".into()), timesignature: Some("4/4".into()), language: None,
        },
        seed: 3, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
        quality_profile: None, dit_steps: None, dit_cache: None, loop_depth: None,
        is_background: false,
    };

    // 1. Bundle without align_attn returns None and never fires on_lyric_alignment.
    let pipe_none = AceMusicPipeline::with_backend_and_decoder(
        assets.clone(), tmp.0.clone(), base_cfg.clone(),
        Arc::new(AlignPipeBe { health: Arc::new(AccelBackendHealth::new()) }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let mut fired_none = false;
    let mut on_align_none = |_: Option<&LyricAlignmentTimeline>| { fired_none = true; };
    let mut noop_prog = |_| {};
    let mut noop_pcm = |_: &[f32]| {};
    let info_none = pipe_none.generate_streaming(
        &req, &CancelToken::new(),
        &mut AceStreamHooks::new(&mut noop_prog, &mut noop_pcm).with_lyric_alignment(&mut on_align_none),
    ).unwrap();
    assert!(!fired_none && info_none.lyric_alignment.is_none());

    // 2. Bundle with align_attn on music4 emits timeline BEFORE first PCM chunk.
    let cw = base_cfg.ctrl_width().unwrap();
    std::fs::write(tmp.0.join("music4.audit.json"), format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[8,128],"k_in":[4,{cap},128],"v_in":[4,{cap},128]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"align_attn":[1,{ALIGN_CAP}]}}}}"#
    )).unwrap();
    let align_cfg = AceConfig {
        align_attn: Some(AlignAttnMeta { shard: "music4".into(), prefix_cap: ALIGN_CAP, lookahead_ms: 0, blank_prob: 0.20 }),
        ..base_cfg
    };
    let pipe_al = AceMusicPipeline::with_backend_and_decoder(
        assets, tmp.0.clone(), align_cfg,
        Arc::new(AlignPipeBe { health: Arc::new(AccelBackendHealth::new()) }),
        Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
    ).with_npu(voice_hal::NpuCapability::qualcomm(79, true));
    let events = std::cell::RefCell::new(Vec::new());
    let mut captured: Option<LyricAlignmentTimeline> = None;
    let mut on_align = |tl: Option<&LyricAlignmentTimeline>| {
        if let Some(t) = tl {
            events.borrow_mut().push("align");
            captured = Some(t.clone());
        }
    };
    let mut on_pcm = |_: &[f32]| events.borrow_mut().push("pcm");
    let mut noop_prog2 = |_| {};
    let info_al = pipe_al.generate_streaming(
        &req, &CancelToken::new(),
        &mut AceStreamHooks::new(&mut noop_prog2, &mut on_pcm).with_lyric_alignment(&mut on_align),
    ).unwrap();
    let tl = info_al.lyric_alignment.expect("expected lyric_alignment");
    assert_eq!(captured.as_ref(), Some(&tl));
    assert_eq!(tl.lines.len(), 2);
    assert_eq!(tl.lines[0].text, "Hello world");
    assert_eq!(tl.lines[1].text, "Shine bright");
    let ev = events.borrow();
    assert_eq!(ev.first().copied(), Some("align"), "alignment callback must fire before PCM finishes");
    assert!(ev.contains(&"pcm"));

    // 3. Cancel inside final ComposingLm progress callback MUST return Cancelled and NOT fire on_lyric_alignment.
    let cancel_tok = CancelToken::new();
    let mut fired_after_cancel = false;
    let mut on_cancel_align = |_: Option<&LyricAlignmentTimeline>| { fired_after_cancel = true; };
    let mut on_cancel_prog = |p: MusicProgress| {
        if p.stage == MusicStage::ComposingLm && p.current == p.total {
            cancel_tok.cancel();
        }
    };
    let mut noop_pcm_c = |_: &[f32]| {};
    let cancel_res = pipe_al.generate_streaming(
        &req, &cancel_tok,
        &mut AceStreamHooks::new(&mut on_cancel_prog, &mut noop_pcm_c).with_lyric_alignment(&mut on_cancel_align),
    );
    assert!(matches!(cancel_res, Err(TtsError::Cancelled)));
    assert!(!fired_after_cancel, "on_lyric_alignment must never fire after cancellation");
}
