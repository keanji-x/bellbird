use super::*;
use std::ffi::CString;
use std::ptr;
use std::sync::atomic::AtomicBool;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use crate::ffi::{
    bellbird_model_modality, bellbird_music_capabilities_json, bellbird_music_get_progress,
    bellbird_music_open_self_check, bellbird_music_open_stream, bellbird_music_read_pcm_into,
    bellbird_music_recommended_duration_ms, bellbird_music_resolve_duration_ms,
    bellbird_music_stream_free, voice_free_string, VoiceChunkMeta, VoiceStatus,
};
use crate::{
    current_engine, is_htp_active, list_voices, output_sample_rate, runtime, unload_model,
    DefaultMusicBinding, ModelModality, ModelSourceKey, DEFAULT_MUSIC_SLOT, DEFAULT_TTS_SLOT,
    INIT_MUTEX, TEST_GLOBAL_SERVICE_LOCK,
};
use voice_runtime::{LoadedModel, MemoryFootprint, NpuPolicy, ResidencyState};

struct DummyMusicModel {
    healthy: AtomicBool,
}
impl LoadedModel for DummyMusicModel {
    fn model_id(&self) -> &str { "dummy-ace" }
    fn arch(&self) -> &str { "ace_music" }
    fn npu_policy(&self) -> NpuPolicy { NpuPolicy::ExclusiveNpu }
    fn residency(&self) -> ResidencyState { ResidencyState::Active }
    fn memory_footprint(&self) -> MemoryFootprint { MemoryFootprint::default() }
    fn park_npu(&self) -> Result<(), TtsError> { Ok(()) }
    fn activate_npu(&self) -> Result<(), TtsError> { Ok(()) }
    fn is_healthy(&self) -> bool { self.healthy.load(std::sync::atomic::Ordering::Acquire) }
    fn as_any(&self) -> &dyn std::any::Any { self }
    fn into_any_arc(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync> { self }
}

struct FakeMusicRunner {
    chunks: usize,
    chunk_frames: usize,
    wait_cancel: bool,
    seen_caption: Mutex<String>,
}
impl MusicRunner for FakeMusicRunner {
    fn run_streaming(
        &self,
        params: &MusicRequestParams,
        cancel: &CancelToken,
        hooks: &mut MusicStreamHooks<'_>,
    ) -> Result<(), TtsError> {
        *self.seen_caption.lock().unwrap() = params.caption.clone();
        (hooks.on_progress)(MUSIC_STAGE_ENCODING_TEXT, 2, 2);
        (hooks.on_progress)(MUSIC_STAGE_COMPOSING_LM, 1, 4);
        if self.wait_cancel {
            while !cancel.is_cancelled() {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            return Err(TtsError::Cancelled);
        }
        let buf = vec![0.5f32; self.chunk_frames * 2];
        for i in 0..self.chunks {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            (hooks.on_progress)(MUSIC_STAGE_DECODING_AUDIO, (i + 1) as u32, self.chunks as u32);
            (hooks.on_pcm_f32)(&buf);
        }
        Ok(())
    }
}

#[test]
fn request_json_validation_and_pcm_conversion() {
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0}"#).is_ok());
    assert_eq!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0}"#).unwrap().max_duration_secs, None);
    assert_eq!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":48.64,"max_duration_secs":77.44}"#).unwrap().max_duration_secs, Some(77.44));
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":28.16,"max_duration_secs":29.0}"#).is_ok());
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":67.84,"max_duration_secs":67.84}"#).is_ok());
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":48.64,"max_duration_secs":48.64}"#).is_ok());
    for bad_max in ["48.63", "1.9", "600.1", "-5.0", "null_bad"] {
        if bad_max == "null_bad" {
            assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":48.64,"max_duration_secs":"77.44"}"#).is_err());
        } else {
            let j = format!(r#"{{"caption":"lofi","duration_secs":48.64,"max_duration_secs":{bad_max}}}"#);
            assert!(parse_music_request_json(&j).is_err(), "max_duration_secs={bad_max} should fail");
        }
    }
    let bad_nan = MusicRequestParams { max_duration_secs: Some(f32::NAN), ..MusicRequestParams::self_check() };
    let bad_inf = MusicRequestParams { max_duration_secs: Some(f32::INFINITY), ..MusicRequestParams::self_check() };
    assert!(bad_nan.validate().is_err() && bad_inf.validate().is_err());
    #[cfg(feature = "ace")]
    {
        let p = parse_music_request_json(r#"{"caption":"lofi","duration_secs":48.64,"max_duration_secs":77.44}"#).unwrap();
        let ace_req = params_to_ace_request(&p).unwrap();
        assert_eq!((ace_req.prompt.duration_secs, ace_req.prompt.max_duration_secs), (48.64, Some(77.44)));
    }
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"bpm":90}"#).is_ok());
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"bpm":0}"#).is_err());
    assert!(parse_music_request_json(r#"{"caption":"  ","duration_secs":10.0}"#).is_err());
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":1.9}"#).is_err());
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":231.04,"max_duration_secs":240.0}"#).is_ok());
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":600.0}"#).is_ok());
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":600.1}"#).is_err());
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":0}"#).is_err());
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":65}"#).is_err());
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":1}"#).is_ok());
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":64}"#).is_ok());
    for mode in [0, 3, 4] {
        let json = format!(r#"{{"caption":"lofi","duration_secs":10.0,"dit_cache":{mode}}}"#);
        assert!(parse_music_request_json(&json).is_ok(), "dit_cache={mode} should be valid");
    }
    for bad_mode in [1, 2, 5] {
        let json = format!(r#"{{"caption":"lofi","duration_secs":10.0,"dit_cache":{bad_mode}}}"#);
        assert!(parse_music_request_json(&json).is_err(), "dit_cache={bad_mode} should be rejected");
    }
    assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"loop_depth":3}"#).is_err());
    for tier in ["fast", "balanced", "studio"] {
        let json = format!(r#"{{"caption":"lofi","duration_secs":10.0,"quality_profile":"{tier}"}}"#);
        let parsed = parse_music_request_json(&json).unwrap();
        assert_eq!(parsed.quality_profile.as_deref(), Some(tier));
        #[cfg(feature = "ace")]
        {
            let ace_req = params_to_ace_request(&parsed).unwrap();
            assert_eq!(ace_req.quality_profile.map(|p| p.as_str()), Some(tier));
        }
    }
    for bad_tier in ["", " ", "FAST", "extreme", "turbo", "ultra"] {
        let json = format!(r#"{{"caption":"lofi","duration_secs":10.0,"quality_profile":"{bad_tier}"}}"#);
        assert!(
            matches!(parse_music_request_json(&json), Err(TtsError::InvalidArgument(_))),
            "quality_profile={bad_tier:?} must be rejected"
        );
    }
    assert!(MusicRequestParams::self_check().quality_profile.is_none());
    let huge = format!(r#"{{"caption":"{}","duration_secs":10.0}}"#, "a".repeat(MAX_MUSIC_REQUEST_JSON_BYTES));
    assert!(parse_music_request_json(&huge).is_err());
    // Legacy Rolling Latent JSON fields from older clients are silently ignored.
    assert!(parse_music_request_json(
        r#"{"caption":"lofi","duration_secs":10.0,"continue_rolling":false,"rolling_session_id":"legacy-session"}"#
    )
    .is_ok());
    assert!(parse_music_request_json(
        r#"{"caption":"lofi","duration_secs":10.0,"continue_rolling":true,"rolling_session_id":"legacy-session"}"#
    )
    .is_ok());

    let mut out = Vec::new();
    // Includes clipping bounds, NaN safety, and dangling odd sample drop.
    f32_stereo_to_pcm16_le(&[2.0, -2.0, f32::NAN, 0.5, 0.25], &mut out);
    assert_eq!(out.len(), 8);
    let s = |i: usize| i16::from_le_bytes([out[i * 2], out[i * 2 + 1]]);
    assert_eq!((s(0), s(1), s(2)), (32767, -32767, 0));
    assert!(s(3) > 16380);
}

#[test]
fn music_modality_routing_alignment_progress_cancel_and_self_check() {
    let _serial = TEST_GLOBAL_SERVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_tts = {
        let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
    };
    let prev_music = {
        let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
    };

    let model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
    let protected = runtime().register_protected(Arc::clone(&model) as Arc<dyn LoadedModel>).unwrap();
    let handle_id = protected.handle();
    let runner = Arc::new(FakeMusicRunner {
        chunks: 3,
        chunk_frames: 6,
        wait_cancel: false,
        seen_caption: Mutex::new(String::new()),
    });
    {
        let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
        *slot = Some(DefaultMusicBinding {
            protected,
            model: Arc::clone(&model) as Arc<dyn LoadedModel>,
            runner: Arc::clone(&runner) as Arc<dyn MusicRunner>,
            thermal: runtime().thermal().clone(),
            source: ModelSourceKey::Path("ace_test.qtts".into()),
            active_streams: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        });
    }

    assert_eq!(bellbird_model_modality(), ModelModality::Music as u8);
    assert_eq!(bellbird_music_recommended_duration_ms(), 0);
    unsafe {
        let req = CString::new(r#"{"caption":"lofi","duration_secs":28.16}"#).unwrap();
        assert_eq!(bellbird_music_resolve_duration_ms(req.as_ptr()), 0);
    }
    assert_eq!(output_sample_rate(), MUSIC_SAMPLE_RATE);
    assert!(is_htp_active());
    assert!(list_voices().is_empty());
    assert!(matches!(current_engine(), Err(TtsError::InvalidModel(msg)) if msg.contains("music")));

    model.healthy.store(false, std::sync::atomic::Ordering::Release);
    assert!(!is_htp_active());
    model.healthy.store(true, std::sync::atomic::Ordering::Release);

    // Open stream via C-ABI and read with odd buffer length (10 bytes -> aligned to 8 bytes).
    let req_json = CString::new(r#"{"caption":"night rain piano","duration_secs":8.0,"bpm":90}"#).unwrap();
    let mut h: *mut MusicStreamHandle = ptr::null_mut();
    unsafe {
        assert_eq!(bellbird_music_open_stream(req_json.as_ptr(), ptr::null(), &mut h), VoiceStatus::Ok);
        assert!(!h.is_null());

        // Buffer < 4 bytes rejected.
        let mut tiny = [0u8; 3];
        let mut meta = VoiceChunkMeta { bytes_written: 9, is_final: 1 };
        assert_eq!(bellbird_music_read_pcm_into(h, tiny.as_mut_ptr(), tiny.len(), &mut meta), VoiceStatus::ErrInvalidArg);
        assert_eq!((meta.bytes_written, meta.is_final), (0, 0));

        let mut buf = [0u8; 10];
        let mut total_bytes = 0usize;
        loop {
            let st = bellbird_music_read_pcm_into(h, buf.as_mut_ptr(), buf.len(), &mut meta);
            assert_eq!(st, VoiceStatus::Ok);
            assert_eq!(meta.bytes_written as usize % MUSIC_FRAME_BYTES, 0);
            total_bytes += meta.bytes_written as usize;
            if meta.is_final != 0 {
                break;
            }
        }
        assert_eq!(total_bytes, 3 * 6 * MUSIC_FRAME_BYTES);
        let mut prog = BellbirdMusicProgress::default();
        assert_eq!(bellbird_music_get_progress(h, &mut prog), VoiceStatus::Ok);
        assert_eq!(prog.stage, MUSIC_STAGE_DONE);
        assert_eq!(prog.emitted_samples, (3 * 6 * 2) as u64);
        bellbird_music_stream_free(h);
    }

    // Verify self-check uses fixed public caption.
    unsafe {
        let mut sc: *mut MusicStreamHandle = ptr::null_mut();
        assert_eq!(bellbird_music_open_self_check(ptr::null(), &mut sc), VoiceStatus::Ok);
        let mut buf = [0u8; 64];
        let mut meta = VoiceChunkMeta { bytes_written: 0, is_final: 0 };
        while meta.is_final == 0 {
            assert_eq!(bellbird_music_read_pcm_into(sc, buf.as_mut_ptr(), buf.len(), &mut meta), VoiceStatus::Ok);
        }
        bellbird_music_stream_free(sc);
    }
    assert_eq!(runner.seen_caption.lock().unwrap().as_str(), SELF_CHECK_CAPTION);

    // Unload clears DEFAULT_MUSIC_SLOT cleanly.
    unload_model(handle_id).unwrap();
    assert_eq!(bellbird_model_modality(), ModelModality::Unknown as u8);
    assert_eq!(bellbird_music_recommended_duration_ms(), 0);
    assert_eq!(output_sample_rate(), 0);

    // Verify bellbird_music_recommended_duration_ms and bellbird_music_resolve_duration_ms
    // delegate to the active music binding and fail closed on invalid/duplicate-key/non-default JSON.
    struct FixedDurationRunner(u32);
    impl MusicRunner for FixedDurationRunner {
        fn run_streaming(
            &self,
            _: &MusicRequestParams,
            _: &CancelToken,
            _: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            Ok(())
        }
        fn recommended_duration_ms(&self) -> u32 {
            self.0
        }
        fn resolve_duration_ms(&self, params: &MusicRequestParams) -> u32 {
            if (params.duration_secs - 28.16f32).abs() <= 1e-4 {
                if params.lyrics.len() > 200 {
                    28_160
                } else {
                    self.0
                }
            } else {
                0
            }
        }
    }
    unsafe {
        assert_eq!(bellbird_music_resolve_duration_ms(ptr::null()), 0);
    }
    for expected in [28_160u32, 29_440u32] {
        let dur_model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
        let dur_prot = runtime().register_protected(Arc::clone(&dur_model) as Arc<dyn LoadedModel>).unwrap();
        let dur_handle = dur_prot.handle();
        {
            let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(DefaultMusicBinding {
                protected: dur_prot,
                model: Arc::clone(&dur_model) as Arc<dyn LoadedModel>,
                runner: Arc::new(FixedDurationRunner(expected)),
                thermal: runtime().thermal().clone(),
                source: ModelSourceKey::Path("ace_dur_test.qtts".into()),
                active_streams: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            });
        }
        assert_eq!(bellbird_music_recommended_duration_ms(), expected);
        unsafe {
            let def_req = CString::new(r#"{"caption":"lofi","duration_secs":28.16}"#).unwrap();
            assert_eq!(bellbird_music_resolve_duration_ms(def_req.as_ptr()), expected);

            let long_lyrics = "a".repeat(220);
            let long_req = CString::new(format!(
                r#"{{"caption":"lofi","lyrics":"{long_lyrics}","duration_secs":28.16}}"#
            ))
            .unwrap();
            assert_eq!(bellbird_music_resolve_duration_ms(long_req.as_ptr()), 28_160);

            for bad_or_non_default in [
                r#"{"caption":"lofi","duration_secs":28.15}"#,
                r#"{"caption":"lofi","duration_secs":28.17}"#,
                r#"{"caption":"lofi","duration_secs":10.0}"#,
                r#"{"caption":"lofi","duration_secs":5.12}"#,
                r#"{"caption":"lofi","duration_secs":28.16,"duration_secs":28.16}"#,
                r#"{"caption":"lofi","duration_secs":"28.16"}"#,
                r#"{malformed"#,
            ] {
                let c = CString::new(bad_or_non_default).unwrap();
                assert_eq!(
                    bellbird_music_resolve_duration_ms(c.as_ptr()),
                    0,
                    "input={bad_or_non_default}"
                );
            }
        }
        unload_model(dur_handle).unwrap();
        assert_eq!(bellbird_music_recommended_duration_ms(), 0);
        unsafe {
            let def_req = CString::new(r#"{"caption":"lofi","duration_secs":28.16}"#).unwrap();
            assert_eq!(bellbird_music_resolve_duration_ms(def_req.as_ptr()), 0);
        }
    }

    // Cancellation test with waiting worker.
    let cancel_model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
    let cancel_prot = runtime().register_protected(Arc::clone(&cancel_model) as Arc<dyn LoadedModel>).unwrap();
    let cancel_hid = cancel_prot.handle();
    let cancel_runner = Arc::new(FakeMusicRunner {
        chunks: 1,
        chunk_frames: 4,
        wait_cancel: true,
        seen_caption: Mutex::new(String::new()),
    });
    {
        let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
        *slot = Some(DefaultMusicBinding {
            protected: cancel_prot,
            model: cancel_model,
            runner: cancel_runner,
            thermal: runtime().thermal().clone(),
            source: ModelSourceKey::Path("ace_cancel.qtts".into()),
            active_streams: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        });
    }
    let tok = CancelToken::new();
    let s = crate::open_music_stream(MusicRequestParams::self_check(), tok.clone()).unwrap();
    tok.cancel();
    let mut buf = [0u8; 16];
    assert_eq!(s.read_pcm_into(&mut buf).unwrap_err(), TtsError::Cancelled);
    drop(s);
    unload_model(cancel_hid).unwrap();

    if let Some(binding) = prev_music {
        *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
    }
    if let Some(binding) = prev_tts {
        *DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
    }
}


#[cfg(feature = "ace")]
#[test]
fn ace_runner_adapter_maps_stages_and_audio() {
    struct MockAce;
    impl voice_ace::AceMusicRunner for MockAce {
        fn generate_streaming(
            &self,
            req: &voice_ace::MusicRequest,
            _cancel: &CancelToken,
            hooks: &mut voice_ace::AceStreamHooks<'_>,
        ) -> Result<voice_ace::GeneratedSongInfo, TtsError> {
            assert_eq!(req.prompt.caption, "test synth");
            (hooks.on_progress)(voice_ace::MusicProgress {
                stage: voice_ace::MusicStage::RenderingFlow,
                current: 2,
                total: 5,
            });
            (hooks.on_pcm_chunk)(&[0.25, -0.25]);
            Ok(voice_ace::GeneratedSongInfo {
                sample_rate: MUSIC_SAMPLE_RATE,
                channels: 2,
                frames: 1,
                total_samples: 2,
                music_tokens: vec![],
                latents: vec![],
                timings: voice_ace::StageTimings::default(),
                resolved_language: "en".into(),
                lyric_alignment: None,
            })
        }
    }
    let adapter = AceRunnerAdapter(Arc::new(MockAce));
    let params = parse_music_request_json(r#"{"caption":"test synth","duration_secs":4.0}"#).unwrap();
    let (mut seen_stage, mut seen_pcm) = (None, 0usize);
    let mut on_prog = |st, cur, tot| seen_stage = Some((st, cur, tot));
    let mut on_pcm = |pcm: &[f32]| seen_pcm += pcm.len();
    adapter
        .run_streaming(
            &params,
            &CancelToken::new(),
            &mut MusicStreamHooks::new(&mut on_prog, &mut on_pcm),
        )
        .unwrap();
    assert_eq!(seen_stage, Some((MUSIC_STAGE_RENDERING_FLOW, 2, 5)));
    assert_eq!(seen_pcm, 2);
}

#[test]
fn worker_panic_returns_internal_error_instead_of_eof() {
    struct PanicRunner;
    impl MusicRunner for PanicRunner {
        fn run_streaming(
            &self,
            _params: &MusicRequestParams,
            _cancel: &CancelToken,
            _hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            panic!("simulated worker crash");
        }
    }
    let handle = MusicStreamHandle::spawn(
        Arc::new(PanicRunner),
        MusicRequestParams::self_check(),
        CancelToken::new(),
        None,
    )
    .unwrap();
    let mut buf = [0u8; 16];
    let err = handle.read_pcm_into(&mut buf).unwrap_err();
    assert!(matches!(err, TtsError::Internal(msg) if msg.contains("unexpectedly")));
}

#[test]
fn concurrent_read_and_progress_poll_are_consistent_and_deadlock_free() {
    struct SlowChunkRunner;
    impl MusicRunner for SlowChunkRunner {
        fn run_streaming(
            &self,
            _params: &MusicRequestParams,
            _cancel: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            let pcm = vec![0.25f32; 8 * 2];
            for i in 0..6u32 {
                (hooks.on_progress)(MUSIC_STAGE_DECODING_AUDIO, i + 1, 6);
                (hooks.on_pcm_f32)(&pcm);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Ok(())
        }
    }
    let handle = Arc::new(
        MusicStreamHandle::spawn(
            Arc::new(SlowChunkRunner),
            MusicRequestParams::self_check(),
            CancelToken::new(),
            None,
        )
        .unwrap(),
    );
    let done = Arc::new(AtomicBool::new(false));
    let poll_handle = Arc::clone(&handle);
    let poll_done = Arc::clone(&done);
    let poller = std::thread::spawn(move || {
        let mut max_emitted = 0u64;
        while !poll_done.load(std::sync::atomic::Ordering::Acquire) {
            let p = poll_handle.progress();
            assert!(p.emitted_samples >= max_emitted);
            max_emitted = p.emitted_samples;
            std::thread::yield_now();
        }
        max_emitted
    });
    let mut total_bytes = 0usize;
    let mut buf = [0u8; 32];
    while let Some(meta) = handle.read_pcm_into(&mut buf).unwrap() {
        total_bytes += meta.bytes_written as usize;
    }
    done.store(true, std::sync::atomic::Ordering::Release);
    let _ = poller.join().unwrap();
    let final_prog = handle.progress();
    assert_eq!(total_bytes, 6 * 8 * MUSIC_FRAME_BYTES);
    assert_eq!(final_prog.stage, MUSIC_STAGE_DONE);
    assert_eq!(final_prog.emitted_samples, (6 * 8 * 2) as u64);
}

#[test]
fn open_music_stream_when_uninitialized_does_not_deadlock() {
    let _serial = TEST_GLOBAL_SERVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_music = {
        let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
    };
    let err = crate::open_music_stream(MusicRequestParams::self_check(), CancelToken::new()).err().unwrap();
    assert!(matches!(err, TtsError::NotInitialized | TtsError::InvalidModel(_)));
    if let Some(binding) = prev_music {
        *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
    }
}

struct WaitGate {
    open: Mutex<bool>,
    cv: Condvar,
}
impl WaitGate {
    fn new() -> Self {
        Self { open: Mutex::new(false), cv: Condvar::new() }
    }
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

#[test]
fn bellbird_music_progress_layout_and_npu_released_flag() {
    assert_eq!(std::mem::size_of::<BellbirdMusicProgress>(), 24);
    assert_eq!(std::mem::align_of::<BellbirdMusicProgress>(), 8);
    assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, stage), 0);
    assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, flags), 1);
    assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, current), 4);
    assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, total), 8);
    assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, emitted_samples), 16);

    let gate = Arc::new(WaitGate::new());
    struct HookRunner {
        gate: Arc<WaitGate>,
    }
    impl MusicRunner for HookRunner {
        fn run_streaming(
            &self,
            _: &MusicRequestParams,
            _: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            (hooks.on_progress)(MUSIC_STAGE_RENDERING_FLOW, 2, 2);
            let lat = vec![0.25f32; 4 * 128];
            if let Some(cb) = hooks.on_npu_released.as_deref_mut() {
                cb(&lat);
            }
            assert!(self.gate.wait_timeout(Duration::from_secs(5)));
            (hooks.on_pcm_f32)(&[0.1, -0.1, 0.2, -0.2]);
            Ok(())
        }
    }
    let handle = MusicStreamHandle::spawn(
        Arc::new(HookRunner { gate: Arc::clone(&gate) }),
        MusicRequestParams::self_check(),
        CancelToken::new(),
        None,
    )
    .unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while handle.progress().flags & MUSIC_FLAG_NPU_RELEASED == 0 {
        assert!(std::time::Instant::now() < deadline, "flag not set in time");
        std::thread::yield_now();
    }
    assert_eq!(handle.progress().stage, MUSIC_STAGE_RENDERING_FLOW);
    assert_eq!(handle.progress().flags, MUSIC_FLAG_NPU_RELEASED);
    gate.open();

    let mut buf = [0u8; 32];
    while handle.read_pcm_into(&mut buf).unwrap().is_some() {}
    let done = handle.progress();
    assert_eq!(done.stage, MUSIC_STAGE_DONE);
    assert_eq!(done.flags, MUSIC_FLAG_NPU_RELEASED);
}

#[test]
fn decoder_256_flag_is_set_only_when_entered_and_cleared_on_fallback() {
    use std::sync::atomic::{AtomicBool, Ordering};
    struct Dec256Runner {
        supports_256: AtomicBool,
        enters_256: bool,
    }
    impl MusicRunner for Dec256Runner {
        fn run_streaming(
            &self,
            _: &MusicRequestParams,
            _: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            (hooks.on_progress)(MUSIC_STAGE_COMPOSING_LM, 10, 100);
            if let Some(cb) = hooks.on_npu_released.as_deref_mut() {
                cb(&vec![0.1f32; 4 * 128]);
            }
            if let Some(cb) = hooks.on_decoder_mode_256.as_deref_mut() {
                cb(self.enters_256);
            }
            (hooks.on_pcm_f32)(&[0.0, 0.0, 0.1, -0.1]);
            Ok(())
        }
        fn decoder_supports_256(&self) -> bool {
            self.supports_256.load(Ordering::Relaxed)
        }
    }

    // Stream that actually enters 256f sets MUSIC_FLAG_DECODER_256.
    let r = Arc::new(Dec256Runner { supports_256: AtomicBool::new(true), enters_256: true });
    let h = MusicStreamHandle::spawn(r.clone(), MusicRequestParams::self_check(), CancelToken::new(), None).unwrap();
    let mut buf = [0u8; 32];
    while h.read_pcm_into(&mut buf).unwrap().is_some() {}
    assert_eq!(h.progress().flags, MUSIC_FLAG_NPU_RELEASED | MUSIC_FLAG_DECODER_256);

    // Short clip (<= 128f / 128f decode) must NOT set MUSIC_FLAG_DECODER_256 even when
    // decoder_supports_256() is true.
    let r_short = Arc::new(Dec256Runner { supports_256: AtomicBool::new(true), enters_256: false });
    let h_short = MusicStreamHandle::spawn(r_short, MusicRequestParams::self_check(), CancelToken::new(), None).unwrap();
    while h_short.read_pcm_into(&mut buf).unwrap().is_some() {}
    assert_eq!(h_short.progress().flags, MUSIC_FLAG_NPU_RELEASED);

    // Unset mode (e.g. short clip finished without ever reporting 256f) also stays 0 even when
    // decoder_supports_256() is true.
    struct StaticCapOnlyRunner;
    impl MusicRunner for StaticCapOnlyRunner {
        fn run_streaming(
            &self,
            _: &MusicRequestParams,
            _: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            (hooks.on_progress)(MUSIC_STAGE_COMPOSING_LM, 10, 100);
            (hooks.on_pcm_f32)(&[0.0, 0.0, 0.1, -0.1]);
            Ok(())
        }
        fn decoder_supports_256(&self) -> bool {
            true
        }
    }
    let h_static = MusicStreamHandle::spawn(Arc::new(StaticCapOnlyRunner), MusicRequestParams::self_check(), CancelToken::new(), None).unwrap();
    assert_eq!(h_static.progress().flags & MUSIC_FLAG_DECODER_256, 0);
    while h_static.read_pcm_into(&mut buf).unwrap().is_some() {}
    assert_eq!(h_static.progress().flags & MUSIC_FLAG_DECODER_256, 0);

    // Runtime fallback from 256f to 128f clears MUSIC_FLAG_DECODER_256 before PCM emission.
    struct FallbackRunner {
        supports_256: AtomicBool,
    }
    impl MusicRunner for FallbackRunner {
        fn run_streaming(
            &self,
            _: &MusicRequestParams,
            _: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            if let Some(cb) = hooks.on_decoder_mode_256.as_deref_mut() {
                cb(true);
            }
            self.supports_256.store(false, Ordering::Relaxed);
            if let Some(cb) = hooks.on_decoder_mode_256.as_deref_mut() {
                cb(false);
            }
            (hooks.on_progress)(MUSIC_STAGE_DECODING_AUDIO, 1, 10);
            if let Some(cb) = hooks.on_npu_released.as_deref_mut() {
                cb(&vec![0.1f32; 4 * 128]);
            }
            (hooks.on_pcm_f32)(&[0.0, 0.0, 0.1, -0.1]);
            Ok(())
        }
        fn decoder_supports_256(&self) -> bool {
            self.supports_256.load(Ordering::Relaxed)
        }
    }
    let h2 = MusicStreamHandle::spawn(
        Arc::new(FallbackRunner { supports_256: AtomicBool::new(true) }),
        MusicRequestParams::self_check(),
        CancelToken::new(),
        None,
    ).unwrap();
    while h2.read_pcm_into(&mut buf).unwrap().is_some() {}
    assert_eq!(h2.progress().flags, MUSIC_FLAG_NPU_RELEASED);
}

#[test]
fn queue_does_not_deadlock_before_npu_release_and_cancels_promptly_when_full() {
    // 1. Multi-window Stream A emits > MUSIC_CHANNEL_DEPTH (16) chunks while holding NPU;
    //    reader does NOT read Stream A until Stream B acquires NPU and finishes.
    let npu_busy = Arc::new(Mutex::new(false));
    let b_done = Arc::new(WaitGate::new());

    struct BurstRunner {
        chunks: usize,
        release_after_burst: bool,
        npu_busy: Arc<Mutex<bool>>,
        signal_done: Option<Arc<WaitGate>>,
        hold_after_release: Option<Arc<WaitGate>>,
    }
    impl MusicRunner for BurstRunner {
        fn run_streaming(
            &self,
            _: &MusicRequestParams,
            cancel: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            let pcm = vec![0.1f32; 8 * 2];
            if self.release_after_burst {
                // Stream A: emit >8 chunks before releasing NPU (must NOT block!).
                *self.npu_busy.lock().unwrap() = true;
                for _ in 0..self.chunks {
                    (hooks.on_pcm_f32)(&pcm);
                }
                if let Some(cb) = hooks.on_npu_released.as_deref_mut() {
                    cb(&vec![0.1f32; 4 * 128]);
                }
                *self.npu_busy.lock().unwrap() = false;
                if let Some(g) = &self.hold_after_release {
                    assert!(g.wait_timeout(Duration::from_secs(5)));
                }
                for _ in 0..self.chunks {
                    if cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    (hooks.on_pcm_f32)(&pcm);
                }
                Ok(())
            } else {
                // Stream B: wait briefly for Stream A to release NPU, emit, signal done.
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while *self.npu_busy.lock().unwrap() {
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::yield_now();
                }
                if let Some(cb) = hooks.on_npu_released.as_deref_mut() {
                    cb(&vec![0.2f32; 4 * 128]);
                }
                (hooks.on_pcm_f32)(&pcm);
                if let Some(s) = &self.signal_done {
                    s.open();
                }
                Ok(())
            }
        }
    }

    let ha = MusicStreamHandle::spawn(
        Arc::new(BurstRunner {
            chunks: MUSIC_CHANNEL_DEPTH * 2,
            release_after_burst: true,
            npu_busy: Arc::clone(&npu_busy),
            signal_done: None,
            hold_after_release: Some(Arc::clone(&b_done)),
        }),
        MusicRequestParams::self_check(),
        CancelToken::new(),
        None,
    )
    .unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while ha.progress().flags & MUSIC_FLAG_NPU_RELEASED == 0 {
        assert!(std::time::Instant::now() < deadline, "Stream A deadlocked before releasing NPU");
        std::thread::yield_now();
    }

    let hb = MusicStreamHandle::spawn(
        Arc::new(BurstRunner {
            chunks: 1,
            release_after_burst: false,
            npu_busy,
            signal_done: Some(Arc::clone(&b_done)),
            hold_after_release: None,
        }),
        MusicRequestParams::self_check(),
        CancelToken::new(),
        None,
    )
    .unwrap();

    let mut buf = [0u8; 64];
    while hb.read_pcm_into(&mut buf).unwrap().is_some() {}
    assert!(b_done.wait_timeout(Duration::from_secs(5)));
    while ha.read_pcm_into(&mut buf).unwrap().is_some() {}

    // 2. Full-queue cancel during GPU drain exits in < 100 ms.
    let cancel_drain = CancelToken::new();
    let hd = MusicStreamHandle::spawn(
        Arc::new(BurstRunner {
            chunks: 64,
            release_after_burst: true,
            npu_busy: Arc::new(Mutex::new(false)),
            signal_done: None,
            hold_after_release: None,
        }),
        MusicRequestParams::self_check(),
        cancel_drain.clone(),
        None,
    )
    .unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while hd.progress().flags & MUSIC_FLAG_NPU_RELEASED == 0 {
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(15));
    let t0 = std::time::Instant::now();
    cancel_drain.cancel();
    let err = hd.read_pcm_into(&mut buf).unwrap_err();
    drop(hd);
    assert_eq!(err, TtsError::Cancelled);
    assert!(t0.elapsed() < Duration::from_millis(100), "cancel+join took {:?}", t0.elapsed());
}

#[test]
fn warmup_only_returns_zero_pcm_sets_npu_released_and_honors_cancel() {
    use std::sync::atomic::AtomicUsize;

    struct WarmupTestRunner {
        run_calls: AtomicUsize,
        warmup_calls: AtomicUsize,
        wait_cancel: bool,
    }
    impl MusicRunner for WarmupTestRunner {
        fn run_streaming(
            &self,
            _params: &MusicRequestParams,
            _cancel: &CancelToken,
            _hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            self.run_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
        fn warmup(
            &self,
            _params: &MusicRequestParams,
            cancel: &CancelToken,
        ) -> Result<(), TtsError> {
            self.warmup_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.wait_cancel {
                while !cancel.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(5));
                }
                return Err(TtsError::Cancelled);
            }
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            Ok(())
        }
    }

    let parsed = parse_music_request_json(r#"{"caption":"lofi","duration_secs":28.16,"warmup_only":true}"#).unwrap();
    assert!(parsed.warmup_only);
    let parsed_default = parse_music_request_json(r#"{"caption":"lofi","duration_secs":28.16}"#).unwrap();
    assert!(!parsed_default.warmup_only);

    let runner = Arc::new(WarmupTestRunner {
        run_calls: AtomicUsize::new(0),
        warmup_calls: AtomicUsize::new(0),
        wait_cancel: false,
    });
    let h = MusicStreamHandle::spawn(
        Arc::clone(&runner) as Arc<dyn MusicRunner>,
        parsed.clone(),
        CancelToken::new(),
        None,
    )
    .unwrap();
    let mut buf = [0u8; 64];
    assert_eq!(h.read_pcm_into(&mut buf).unwrap(), None);
    let prog = h.progress();
    assert_eq!(prog.stage, MUSIC_STAGE_DONE);
    assert_ne!(prog.flags & MUSIC_FLAG_NPU_RELEASED, 0);
    assert_eq!(prog.emitted_samples, 0);
    drop(h);

    assert_eq!(runner.warmup_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(runner.run_calls.load(std::sync::atomic::Ordering::SeqCst), 0);

    // Cancelled warmup_only returns Cancelled.
    let cancel_runner = Arc::new(WarmupTestRunner {
        run_calls: AtomicUsize::new(0),
        warmup_calls: AtomicUsize::new(0),
        wait_cancel: true,
    });
    let tok = CancelToken::new();
    let h_cancel = MusicStreamHandle::spawn(
        Arc::clone(&cancel_runner) as Arc<dyn MusicRunner>,
        parsed,
        tok.clone(),
        None,
    )
    .unwrap();
    tok.cancel();
    assert_eq!(h_cancel.read_pcm_into(&mut buf).unwrap_err(), TtsError::Cancelled);
    drop(h_cancel);
}

#[test]
fn request_json_is_background_defaults_false_and_forwards_to_ace() {
    let fg_json = r#"{"caption":"lofi piano","duration_secs":28.16}"#;
    let fg_params = parse_music_request_json(fg_json).unwrap();
    assert!(!fg_params.is_background);
    #[cfg(feature = "ace")]
    assert!(!params_to_ace_request(&fg_params).unwrap().is_background);

    let bg_json = r#"{"caption":"lofi piano","duration_secs":28.16,"is_background":true}"#;
    let bg_params = parse_music_request_json(bg_json).unwrap();
    assert!(bg_params.is_background);
    #[cfg(feature = "ace")]
    assert!(params_to_ace_request(&bg_params).unwrap().is_background);

    assert!(!MusicRequestParams::self_check().is_background);
}

#[test]
fn reset_and_unload_reject_while_music_stream_active_without_clearing_slot() {
    let _serial = TEST_GLOBAL_SERVICE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let prev_tts = {
        let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
    };
    let prev_music = {
        let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
    };

    let model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
    let protected = runtime()
        .register_protected(Arc::clone(&model) as Arc<dyn LoadedModel>)
        .unwrap();
    let handle_id = protected.handle();
    let active_streams = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let runner = Arc::new(FakeMusicRunner {
        chunks: 1,
        chunk_frames: 4,
        wait_cancel: true,
        seen_caption: Mutex::new(String::new()),
    });
    {
        let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
        *slot = Some(DefaultMusicBinding {
            protected,
            model: Arc::clone(&model) as Arc<dyn LoadedModel>,
            runner: Arc::clone(&runner) as Arc<dyn MusicRunner>,
            thermal: runtime().thermal().clone(),
            source: ModelSourceKey::Path("ace_busy.qtts".into()),
            active_streams: Arc::clone(&active_streams),
        });
    }

    let tok = CancelToken::new();
    let stream = crate::open_music_stream(MusicRequestParams::self_check(), tok.clone()).unwrap();
    assert_eq!(active_streams.load(std::sync::atomic::Ordering::Acquire), 1);

    // Both current_engine_with_stream_guard() and reset/unload must preserve the active music slot.
    assert!(matches!(
        crate::current_engine_with_stream_guard(),
        Err(TtsError::InvalidModel(msg)) if msg.contains("music")
    ));
    assert!(matches!(
        crate::reset_default_engine(),
        Err(TtsError::Internal(msg)) if msg.contains("music stream is active")
    ));
    assert!(DEFAULT_MUSIC_SLOT.read().unwrap_or_else(|e| e.into_inner()).is_some());
    assert!(matches!(
        unload_model(handle_id),
        Err(TtsError::Internal(msg)) if msg.contains("music stream is active")
    ));
    assert!(DEFAULT_MUSIC_SLOT.read().unwrap_or_else(|e| e.into_inner()).is_some());

    // Simulate a reader observing the slot even under an explicit extra active counter while
    // `MusicStreamHandle` has exited; dropping the handle decrements to 0 and allows unload.
    drop(stream);
    assert_eq!(active_streams.load(std::sync::atomic::Ordering::Acquire), 0);
    unload_model(handle_id).unwrap();
    assert!(DEFAULT_MUSIC_SLOT.read().unwrap_or_else(|e| e.into_inner()).is_none());

    if let Some(binding) = prev_music {
        *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
    }
    if let Some(binding) = prev_tts {
        *DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
    }
}

#[test]
fn music_capabilities_json_and_explicit_duration_clamping_ffi() {
    let _serial = TEST_GLOBAL_SERVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_tts = {
        let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
    };
    let prev_music = {
        let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
    };

    // Uninitialized -> NULL.
    assert!(bellbird_music_capabilities_json().is_null());
    assert!(crate::music_capabilities_json().is_none());

    struct CapAndClampRunner;
    impl MusicRunner for CapAndClampRunner {
        fn run_streaming(
            &self,
            _: &MusicRequestParams,
            _: &CancelToken,
            _: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            Ok(())
        }
        fn resolve_duration_ms(&self, params: &MusicRequestParams) -> u32 {
            if params.duration_secs > 39.04 {
                39_040
            } else {
                0
            }
        }
        fn capabilities(&self) -> Option<String> {
            Some(r#"{"capacity":3072,"maxDurationMs":115840,"usesNpuDecoder":true}"#.into())
        }
    }

    let model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
    let prot = runtime().register_protected(Arc::clone(&model) as Arc<dyn LoadedModel>).unwrap();
    let hid = prot.handle();
    {
        let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
        *slot = Some(DefaultMusicBinding {
            protected: prot,
            model,
            runner: Arc::new(CapAndClampRunner),
            thermal: runtime().thermal().clone(),
            source: ModelSourceKey::Path("ace_caps.qtts".into()),
            active_streams: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        });
    }

    unsafe {
        let ptr = bellbird_music_capabilities_json();
        assert!(!ptr.is_null());
        let text = std::ffi::CStr::from_ptr(ptr).to_str().unwrap().to_string();
        voice_free_string(ptr);
        assert_eq!(text, r#"{"capacity":3072,"maxDurationMs":115840,"usesNpuDecoder":true}"#);

        // Explicit non-default 60.0s now reaches runner.resolve_duration_ms instead of short-circuiting.
        let req_60 = CString::new(r#"{"caption":"lofi","duration_secs":60.0}"#).unwrap();
        assert_eq!(bellbird_music_resolve_duration_ms(req_60.as_ptr()), 39_040);

        let req_10 = CString::new(r#"{"caption":"lofi","duration_secs":10.0}"#).unwrap();
        assert_eq!(bellbird_music_resolve_duration_ms(req_10.as_ptr()), 0);
    }

    unload_model(hid).unwrap();
    assert!(bellbird_music_capabilities_json().is_null());

    if let Some(binding) = prev_music {
        *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
    }
    if let Some(binding) = prev_tts {
        *DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
    }
}

#[test]
fn sha256_hex_nist_vectors_and_lyric_normalization() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_eq!(
        normalize_lyrics_for_hash("  Line 1\r\nLine 2\rLine 3  \n"),
        "Line 1\nLine 2\nLine 3"
    );
    assert_eq!(
        sha256_hex(normalize_lyrics_for_hash("  Line 1\r\nLine 2  ").as_bytes()),
        sha256_hex(b"Line 1\nLine 2")
    );
}

#[test]
fn lyric_alignment_flag_ordering_schema_and_cancel_guard() {
    use voice_align::lyric_align::{AlignedLyricLine, AlignedLyricWord, LyricAlignmentTimeline};

    struct AlignRunner {
        timeline: LyricAlignmentTimeline,
        cancel_before_emit: bool,
        hold_open: Option<Arc<WaitGate>>,
    }
    impl MusicRunner for AlignRunner {
        fn run_streaming(
            &self,
            _params: &MusicRequestParams,
            cancel: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            if self.cancel_before_emit {
                cancel.cancel();
            }
            if let Some(cb) = hooks.on_lyric_alignment.as_deref_mut() {
                cb(Some(&self.timeline));
            }
            if let Some(gate) = &self.hold_open {
                let _ = gate.wait_timeout(Duration::from_secs(2));
            }
            let pcm = vec![0.25f32; 8 * 2];
            (hooks.on_pcm_f32)(&pcm);
            Ok(())
        }
    }

    let sample_tl = LyricAlignmentTimeline {
        duration_ms: 12_000,
        confidence: 0.87,
        lines: vec![
            AlignedLyricLine {
                line_index: 0,
                text: "Hello world".into(),
                sung: true,
                start_ms: 1_200,
                end_ms: 3_500,
                words: vec![
                    AlignedLyricWord { text: "Hello".into(), start_ms: 1_200, end_ms: 2_100 },
                    AlignedLyricWord { text: "world".into(), start_ms: 2_200, end_ms: 3_500 },
                ],
            },
            AlignedLyricLine {
                line_index: 1,
                text: "Unsung".into(),
                sung: false,
                start_ms: 0,
                end_ms: 0,
                words: vec![],
            },
        ],
    };

    let params = parse_music_request_json(
        r#"{"caption":"pop","lyrics":"  Hello world\r\nUnsung  ","duration_secs":12.0}"#,
    )
    .unwrap();
    let gate = Arc::new(WaitGate::new());
    let handle = MusicStreamHandle::spawn(
        Arc::new(AlignRunner {
            timeline: sample_tl.clone(),
            cancel_before_emit: false,
            hold_open: Some(Arc::clone(&gate)),
        }),
        params.clone(),
        CancelToken::new(),
        None,
    )
    .unwrap();

    // Flag observed -> JSON must already be readable and valid.
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    loop {
        if (handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY) != 0 {
            let json = handle
                .lyric_alignment_json()
                .expect("JSON must be set strictly before MUSIC_FLAG_LYRIC_ALIGNMENT_READY");
            let v: serde_json::Value = serde_json::from_str(&json).unwrap();
            assert_eq!(v["version"], 1);
            assert_eq!(v["source"], "ace_lm");
            assert_eq!(v["lyricsSha256"], sha256_hex(b"Hello world\nUnsung"));
            assert_eq!(v["durationMs"], 12_000);
            assert_eq!(v["lines"].as_array().unwrap().len(), 2);
            assert_eq!(v["lines"][0]["lineIndex"], 0);
            assert_eq!(v["lines"][0]["text"], "Hello world");
            assert_eq!(v["lines"][0]["sung"], true);
            assert_eq!(v["lines"][0]["startMs"], 1_200);
            assert_eq!(v["lines"][0]["endMs"], 3_500);
            assert_eq!(v["lines"][0]["words"][0]["text"], "Hello");
            assert_eq!(v["lines"][1]["sung"], false);
            break;
        }
        assert!(std::time::Instant::now() < deadline, "timed out waiting for alignment flag");
        std::thread::yield_now();
    }
    gate.open();
    let mut buf = [0u8; 64];
    let _ = handle.read_pcm_into(&mut buf);

    // Cancelled before emit -> neither flag nor JSON published.
    let cancelled_handle = MusicStreamHandle::spawn(
        Arc::new(AlignRunner {
            timeline: sample_tl,
            cancel_before_emit: true,
            hold_open: None,
        }),
        params.clone(),
        CancelToken::new(),
        None,
    )
    .unwrap();
    let _ = cancelled_handle.read_pcm_into(&mut buf);
    assert_eq!(cancelled_handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
    assert!(cancelled_handle.lyric_alignment_json().is_none());

    // Empty timeline -> neither flag nor JSON published.
    let empty_handle = MusicStreamHandle::spawn(
        Arc::new(AlignRunner {
            timeline: LyricAlignmentTimeline { duration_ms: 4_000, confidence: f32::NAN, lines: vec![] },
            cancel_before_emit: false,
            hold_open: None,
        }),
        params,
        CancelToken::new(),
        None,
    )
    .unwrap();
    while empty_handle.read_pcm_into(&mut buf).unwrap().is_some() {}
    assert_eq!(empty_handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
    assert!(empty_handle.lyric_alignment_json().is_none());

    // Non-finite confidence serializes cleanly as 0.0.
    let nan_tl = LyricAlignmentTimeline {
        duration_ms: 4_000,
        confidence: f32::NAN,
        lines: vec![AlignedLyricLine { line_index: 0, text: "A".into(), sung: true, start_ms: 100, end_ms: 500, words: vec![] }],
    };
    let nan_json = serialize_lyric_alignment_json(&nan_tl, "deadbeef").unwrap();
    let nan_val: serde_json::Value = serde_json::from_str(&nan_json).unwrap();
    assert_eq!(nan_val["confidence"], 0.0);
}

#[test]
fn lyric_alignment_mid_publication_cancel_never_exposes_json_or_flag() {
    use std::sync::mpsc;
    use voice_align::lyric_align::{AlignedLyricLine, LyricAlignmentTimeline};

    struct MidPublishRunner {
        timeline: LyricAlignmentTimeline,
        serialized_tx: Mutex<Option<mpsc::Sender<()>>>,
        proceed_rx: Mutex<Option<mpsc::Receiver<()>>>,
        done_tx: Mutex<Option<mpsc::Sender<()>>>,
    }
    impl MusicRunner for MidPublishRunner {
        fn run_streaming(
            &self,
            _params: &MusicRequestParams,
            _cancel: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            let stx = self.serialized_tx.lock().unwrap().take().unwrap();
            let prx = self.proceed_rx.lock().unwrap().take().unwrap();
            super::stream::set_before_align_commit_hook(Some(Box::new(move || {
                let _ = stx.send(());
                let _ = prx.recv();
            })));
            if let Some(cb) = hooks.on_lyric_alignment.as_deref_mut() {
                cb(Some(&self.timeline));
            }
            if let Some(dtx) = self.done_tx.lock().unwrap().take() {
                let _ = dtx.send(());
            }
            Ok(())
        }
    }

    let (serialized_tx, serialized_rx) = mpsc::channel();
    let (proceed_tx, proceed_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let cancel = CancelToken::new();
    let params = parse_music_request_json(r#"{"caption":"pop","lyrics":"Line","duration_secs":6.0}"#).unwrap();
    let handle = MusicStreamHandle::spawn(
        Arc::new(MidPublishRunner {
            timeline: LyricAlignmentTimeline {
                duration_ms: 6_000,
                confidence: 0.9,
                lines: vec![AlignedLyricLine {
                    line_index: 0,
                    text: "Line".into(),
                    sung: true,
                    start_ms: 500,
                    end_ms: 1_500,
                    words: vec![],
                }],
            },
            serialized_tx: Mutex::new(Some(serialized_tx)),
            proceed_rx: Mutex::new(Some(proceed_rx)),
            done_tx: Mutex::new(Some(done_tx)),
        }),
        params,
        cancel.clone(),
        None,
    )
    .unwrap();

    // Synchronize strictly between JSON serialization and state lock commit.
    serialized_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    cancel.cancel();
    proceed_tx.send(()).unwrap();
    done_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    // Inspect raw locked state directly so getter masking cannot hide a publication bug.
    let raw = handle.progress_state.lock().unwrap();
    assert_eq!(raw.progress.flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
    assert!(raw.lyric_alignment_json.is_none());
    drop(raw);
    assert_eq!(handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
    assert!(handle.lyric_alignment_json().is_none());
}

#[test]
fn lyric_alignment_ready_then_cancel_masks_flag_and_clears_getter() {
    use voice_align::lyric_align::{AlignedLyricLine, LyricAlignmentTimeline};

    struct HoldAfterReadyRunner {
        timeline: LyricAlignmentTimeline,
        release: Arc<WaitGate>,
    }
    impl MusicRunner for HoldAfterReadyRunner {
        fn run_streaming(
            &self,
            _params: &MusicRequestParams,
            _cancel: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            if let Some(cb) = hooks.on_lyric_alignment.as_deref_mut() {
                cb(Some(&self.timeline));
            }
            let _ = self.release.wait_timeout(Duration::from_secs(2));
            Ok(())
        }
    }

    let release = Arc::new(WaitGate::new());
    let cancel = CancelToken::new();
    let params = parse_music_request_json(r#"{"caption":"pop","lyrics":"Line","duration_secs":6.0}"#).unwrap();
    let mut handle = MusicStreamHandle::spawn(
        Arc::new(HoldAfterReadyRunner {
            timeline: LyricAlignmentTimeline {
                duration_ms: 6_000,
                confidence: 0.9,
                lines: vec![AlignedLyricLine {
                    line_index: 0,
                    text: "Line".into(),
                    sung: true,
                    start_ms: 500,
                    end_ms: 1_500,
                    words: vec![],
                }],
            },
            release: Arc::clone(&release),
        }),
        params,
        cancel.clone(),
        None,
    )
    .unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while (handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY) == 0 {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for READY flag");
        std::thread::yield_now();
    }
    assert!(handle.lyric_alignment_json().is_some());

    cancel.cancel();
    assert_eq!(handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
    assert!(handle.lyric_alignment_json().is_none());
    release.open();
    handle.join_worker();
    let raw = handle.progress_state.lock().unwrap();
    assert_eq!(raw.progress.flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
    assert!(raw.lyric_alignment_json.is_none());
}

#[cfg(feature = "ace")]
#[test]
fn ace_runner_adapter_forwards_lyric_alignment_callback() {
    use voice_align::lyric_align::{AlignedLyricLine, LyricAlignmentTimeline};
    struct AlignAce;
    impl voice_ace::AceMusicRunner for AlignAce {
        fn generate_streaming(
            &self,
            _req: &voice_ace::MusicRequest,
            _cancel: &CancelToken,
            hooks: &mut voice_ace::AceStreamHooks<'_>,
        ) -> Result<voice_ace::GeneratedSongInfo, TtsError> {
            let tl = LyricAlignmentTimeline {
                duration_ms: 5_000,
                confidence: 0.9,
                lines: vec![AlignedLyricLine { line_index: 0, text: "Hi".into(), sung: true, start_ms: 500, end_ms: 1_500, words: vec![] }],
            };
            if let Some(cb) = hooks.on_lyric_alignment.as_deref_mut() {
                cb(Some(&tl));
            }
            Ok(voice_ace::GeneratedSongInfo {
                sample_rate: MUSIC_SAMPLE_RATE,
                channels: 2,
                frames: 1,
                total_samples: 2,
                music_tokens: vec![],
                latents: vec![],
                timings: voice_ace::StageTimings::default(),
                resolved_language: "en".into(),
                lyric_alignment: Some(tl),
            })
        }
    }
    let adapter = AceRunnerAdapter(Arc::new(AlignAce));
    let params = parse_music_request_json(r#"{"caption":"pop","lyrics":"Hi","duration_secs":5.0}"#).unwrap();
    let mut seen_lines = 0usize;
    let mut on_prog = |_, _, _| {};
    let mut on_pcm = |_: &[f32]| {};
    let mut on_align = |tl: Option<&LyricAlignmentTimeline>| {
        seen_lines = tl.map_or(0, |t| t.lines.len());
    };
    adapter
        .run_streaming(
            &params,
            &CancelToken::new(),
            &mut MusicStreamHooks::new(&mut on_prog, &mut on_pcm).with_lyric_alignment(&mut on_align),
        )
        .unwrap();
    assert_eq!(seen_lines, 1);
}

#[test]
fn lyric_alignment_multiple_callbacks_overwrite_json_keeping_ready_flag() {
    use voice_align::lyric_align::{AlignedLyricLine, LyricAlignmentTimeline};

    struct MultiAlignRunner {
        partial: LyricAlignmentTimeline,
        final_tl: LyricAlignmentTimeline,
        proceed_to_final: Arc<WaitGate>,
    }
    impl MusicRunner for MultiAlignRunner {
        fn run_streaming(
            &self,
            _params: &MusicRequestParams,
            _cancel: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            if let Some(cb) = hooks.on_lyric_alignment.as_deref_mut() {
                cb(Some(&self.partial));
            }
            assert!(self.proceed_to_final.wait_timeout(Duration::from_secs(2)));
            if let Some(cb) = hooks.on_lyric_alignment.as_deref_mut() {
                cb(Some(&self.final_tl));
            }
            (hooks.on_pcm_f32)(&[0.1, -0.1, 0.2, -0.2]);
            Ok(())
        }
    }

    let partial = LyricAlignmentTimeline {
        duration_ms: 8_000,
        confidence: 0.80,
        lines: vec![
            AlignedLyricLine { line_index: 0, text: "First".into(), sung: true, start_ms: 1_000, end_ms: 3_000, words: vec![] },
            AlignedLyricLine { line_index: 1, text: "Second".into(), sung: false, start_ms: 0, end_ms: 0, words: vec![] },
        ],
    };
    let final_tl = LyricAlignmentTimeline {
        duration_ms: 16_000,
        confidence: 0.92,
        lines: vec![
            AlignedLyricLine { line_index: 0, text: "First".into(), sung: true, start_ms: 1_000, end_ms: 3_000, words: vec![] },
            AlignedLyricLine { line_index: 1, text: "Second".into(), sung: true, start_ms: 9_000, end_ms: 12_000, words: vec![] },
        ],
    };
    let gate = Arc::new(WaitGate::new());
    let params = parse_music_request_json(r#"{"caption":"pop","lyrics":"First\nSecond","duration_secs":16.0}"#).unwrap();
    let handle = MusicStreamHandle::spawn(
        Arc::new(MultiAlignRunner { partial, final_tl, proceed_to_final: Arc::clone(&gate) }),
        params,
        CancelToken::new(),
        None,
    )
    .unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while (handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY) == 0 {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for partial READY flag");
        std::thread::yield_now();
    }
    let v1: serde_json::Value = serde_json::from_str(&handle.lyric_alignment_json().unwrap()).unwrap();
    assert_eq!(v1["durationMs"], 8_000);
    assert_eq!(v1["lines"][0]["sung"], true);
    assert_eq!(v1["lines"][1]["sung"], false);

    gate.open();
    let mut buf = [0u8; 64];
    while handle.read_pcm_into(&mut buf).unwrap().is_some() {}
    assert_ne!(handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
    let v2: serde_json::Value = serde_json::from_str(&handle.lyric_alignment_json().unwrap()).unwrap();
    assert_eq!(v2["durationMs"], 16_000);
    assert_eq!(v2["lines"][0]["sung"], true);
    assert_eq!(v2["lines"][1]["sung"], true);
}

#[test]
fn lyric_alignment_error_and_panic_after_snapshot_clear_json_and_flag() {
    use voice_align::lyric_align::{AlignedLyricLine, LyricAlignmentTimeline};

    struct FailAfterAlignRunner {
        timeline: LyricAlignmentTimeline,
        proceed: Arc<WaitGate>,
        do_panic: bool,
    }
    impl MusicRunner for FailAfterAlignRunner {
        fn run_streaming(
            &self,
            _params: &MusicRequestParams,
            _cancel: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            if let Some(cb) = hooks.on_lyric_alignment.as_deref_mut() {
                cb(Some(&self.timeline));
            }
            assert!(self.proceed.wait_timeout(Duration::from_secs(2)));
            if self.do_panic {
                panic!("simulated crash after snapshot");
            }
            Err(TtsError::Internal("mid-stream failure".into()))
        }
    }

    let tl = LyricAlignmentTimeline {
        duration_ms: 8_000,
        confidence: 0.85,
        lines: vec![AlignedLyricLine {
            line_index: 0,
            text: "Hello".into(),
            sung: true,
            start_ms: 1_000,
            end_ms: 3_000,
            words: vec![],
        }],
    };
    let params = parse_music_request_json(r#"{"caption":"pop","lyrics":"Hello","duration_secs":8.0}"#).unwrap();

    for do_panic in [false, true] {
        let gate = Arc::new(WaitGate::new());
        let handle = MusicStreamHandle::spawn(
            Arc::new(FailAfterAlignRunner {
                timeline: tl.clone(),
                proceed: Arc::clone(&gate),
                do_panic,
            }),
            params.clone(),
            CancelToken::new(),
            None,
        )
        .unwrap();

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while (handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY) == 0 {
            assert!(std::time::Instant::now() < deadline, "timed out waiting for READY flag");
            std::thread::yield_now();
        }
        assert!(handle.lyric_alignment_json().is_some());

        gate.open();
        let mut buf = [0u8; 64];
        let err = handle.read_pcm_into(&mut buf).unwrap_err();
        assert!(matches!(err, TtsError::Internal(_)), "expected Internal error, got {err:?}");

        let raw = handle.progress_state.lock().unwrap();
        assert_eq!(raw.progress.flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
        assert!(raw.lyric_alignment_json.is_none());
        drop(raw);
        assert_eq!(handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
        assert!(handle.lyric_alignment_json().is_none());
    }
}

#[test]
fn lyric_alignment_none_retracts_previously_published_partial_before_done() {
    use voice_align::lyric_align::{AlignedLyricLine, LyricAlignmentTimeline};

    struct RetractAlignRunner {
        partial: LyricAlignmentTimeline,
        proceed: Arc<WaitGate>,
    }
    impl MusicRunner for RetractAlignRunner {
        fn run_streaming(
            &self,
            _params: &MusicRequestParams,
            _cancel: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<(), TtsError> {
            if let Some(cb) = hooks.on_lyric_alignment.as_deref_mut() {
                cb(Some(&self.partial));
            }
            assert!(self.proceed.wait_timeout(Duration::from_secs(2)));
            if let Some(cb) = hooks.on_lyric_alignment.as_deref_mut() {
                cb(None);
            }
            (hooks.on_pcm_f32)(&[0.1, -0.1, 0.2, -0.2]);
            Ok(())
        }
    }

    let partial = LyricAlignmentTimeline {
        duration_ms: 8_000,
        confidence: 0.85,
        lines: vec![AlignedLyricLine {
            line_index: 0,
            text: "First".into(),
            sung: true,
            start_ms: 1_000,
            end_ms: 3_000,
            words: vec![],
        }],
    };
    let gate = Arc::new(WaitGate::new());
    let params = parse_music_request_json(r#"{"caption":"pop","lyrics":"First","duration_secs":8.0}"#).unwrap();
    let handle = MusicStreamHandle::spawn(
        Arc::new(RetractAlignRunner { partial, proceed: Arc::clone(&gate) }),
        params,
        CancelToken::new(),
        None,
    )
    .unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while (handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY) == 0 {
        assert!(std::time::Instant::now() < deadline, "timed out waiting for partial READY flag");
        std::thread::yield_now();
    }
    assert!(handle.lyric_alignment_json().is_some());

    gate.open();
    let mut buf = [0u8; 64];
    while handle.read_pcm_into(&mut buf).unwrap().is_some() {}
    assert_eq!(handle.progress().stage, MUSIC_STAGE_DONE);
    assert_eq!(handle.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
    assert!(handle.lyric_alignment_json().is_none());

    let raw = handle.progress_state.lock().unwrap();
    assert_eq!(raw.progress.flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
    assert!(raw.lyric_alignment_json.is_none());
}
