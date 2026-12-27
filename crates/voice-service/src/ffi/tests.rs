use super::*;
use voice_contract::TtsError;
use crate::StreamHandle;

#[test]
fn observation_bounds_and_inventory() {
    let mut out = [0.; 1024];
    unsafe {
        assert_eq!(bellbird_observation(ptr::null(), ptr::null_mut(), 0), 0);
        assert_eq!(bellbird_observation(ptr::null(), out.as_mut_ptr(), 2), 0);
        let len = bellbird_observation(ptr::null(), out.as_mut_ptr(), out.len());
        assert_eq!(out[0], 2.);
        assert_eq!(len, (out[1] + out[2] * out[3]) as usize);
        #[cfg(unix)]
        assert_eq!(bellbird_install_breadcrumb(-1), -1);
    }
}

#[test]
fn audiobook_adapter_checks_handle_and_propagates_stream_rejection() {
    struct Started;
    impl voice_runtime::stream::PcmStream for Started {
        fn configure_buffering(
            &mut self,
            _: voice_runtime::buffering::Buffering,
        ) -> Result<(), TtsError> {
            Err(TtsError::InvalidArgument("already reading".into()))
        }
        fn read_pcm_into(
            &mut self,
            _: &mut [u8],
        ) -> Result<Option<voice_contract::ChunkMeta>, TtsError> {
            unreachable!()
        }
    }
    let mut stream = StreamHandle {
        inner: Box::new(Started),
        alignment: Default::default(),
        _active_stream: None,
        _lease: None,
    };
    unsafe {
        for handle in [ptr::null_mut(), &mut stream as *mut _] {
            assert_eq!(
                bellbird_stream_enable_audiobook(handle),
                VoiceStatus::ErrInvalidArg
            );
        }
    }
}

#[test]
fn rejects_nulls_and_bad_fd() {
    unsafe {
        assert_eq!(
            voice_init_from_path(ptr::null(), ptr::null()),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            voice_init_from_fd(-1, 0, 1, c".".as_ptr()),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            voice_synthesize_stream(
                ptr::null(),
                ptr::null(),
                1.0,
                ptr::null(),
                ptr::null_mut()
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            voice_read_pcm_into(ptr::null_mut(), ptr::null_mut(), 0, ptr::null_mut()),
            VoiceStatus::ErrInvalidArg
        );
        voice_cancel(ptr::null());
        voice_cancel_token_free(ptr::null_mut());
        voice_stream_free(ptr::null_mut());
    }
}

#[test]
fn ffi_propagates_stream_failure_and_clears_metadata() {
    struct Failed;
    impl voice_runtime::stream::PcmStream for Failed {
        fn read_pcm_into(
            &mut self,
            _: &mut [u8],
        ) -> Result<Option<voice_contract::ChunkMeta>, TtsError> {
            Err(TtsError::Internal("worker failed".into()))
        }
    }
    let mut handle = StreamHandle {
        inner: Box::new(Failed),
        alignment: Default::default(),
        _active_stream: None,
        _lease: None,
    };
    let mut meta = VoiceChunkMeta {
        bytes_written: 9,
        is_final: 1,
    };
    let mut buf = [0; 2];
    unsafe {
        for n in [1, usize::MAX] {
            assert_eq!(
                voice_read_pcm_into(&mut handle, buf.as_mut_ptr(), n, &mut meta),
                VoiceStatus::ErrInvalidArg
            );
        }
        assert_eq!(
            voice_read_pcm_into(&mut handle, buf.as_mut_ptr(), 2, &mut meta),
            VoiceStatus::ErrInternal
        );
    }
    assert_eq!((meta.bytes_written, meta.is_final), (0, 0));
}

#[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
#[test]
fn ffi_init_identity_unknown_voice_and_cancel() {
    use std::ffi::CStr;
    use crate::MAX_BATCH_SENTENCES;

    let _serial = crate::TEST_GLOBAL_SERVICE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    unsafe {
        let cache = c".".as_ptr();
        for _ in 0..2 {
            assert_eq!(
                voice_init_from_path(c"mock.qtts".as_ptr(), cache),
                VoiceStatus::Ok
            );
        }
        assert_eq!(bellbird_output_sample_rate(), voice_contract::AUDIO_SAMPLE_RATE);
        // Reopening the same source cannot silently change the PCM contract.
        assert_eq!(
            bellbird_init_native(c"mock.qtts".as_ptr(), -1, 0, 0, cache),
            VoiceStatus::ErrInvalidModel
        );
        assert_eq!(
            voice_init_from_path(c"other.qtts".as_ptr(), cache),
            VoiceStatus::ErrInvalidModel
        );
        let token = voice_cancel_token_new();
        let mut handle = ptr::null_mut();
        assert_eq!(
            voice_synthesize_stream(c"text".as_ptr(), c"bad".as_ptr(), 1.0, token, &mut handle),
            VoiceStatus::ErrUnknownVoice
        );
        assert!(handle.is_null());
        assert_eq!(
            voice_synthesize_stream(
                c"text".as_ptr(),
                c"zh_story_warm".as_ptr(),
                1.0,
                token,
                &mut handle
            ),
            VoiceStatus::Ok
        );
        assert_eq!(bellbird_stream_enable_audiobook(handle), VoiceStatus::Ok);
        voice_cancel(token);
        voice_cancel_token_free(token);
        let mut meta = VoiceChunkMeta {
            bytes_written: 0,
            is_final: 0,
        };
        let mut buf = [0; 2];
        assert_eq!(
            voice_read_pcm_into(handle, buf.as_mut_ptr(), 2, &mut meta),
            VoiceStatus::ErrCancelled
        );
        voice_stream_free(handle);

        // Private style preset & control-prompt C adapters
        let presets_ptr = bellbird_list_style_presets_json();
        assert!(!presets_ptr.is_null());
        let presets_json = CStr::from_ptr(presets_ptr).to_str().expect("valid UTF-8");
        assert!(presets_json.starts_with('[') && presets_json.ends_with(']'));
        assert!(presets_json.contains("\"id\":\"natural\""));
        assert!(presets_json.contains("\"id\":\"fast_crisp\""));
        voice_free_string(presets_ptr);

        assert_eq!(bellbird_supports_style_control(), 0); // mock backend reports false

        // Null out_handle rejected cleanly
        assert_eq!(
            bellbird_synthesize_stream_with_control(
                c"text".as_ptr(),
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                ptr::null(),
                ptr::null_mut()
            ),
            VoiceStatus::ErrInvalidArg
        );

        let mut h2 = ptr::null_mut();
        let bad_utf8: [u8; 2] = [0xFF, 0x00];
        assert_eq!(
            bellbird_synthesize_stream_with_control(
                c"text".as_ptr(),
                c"zh_story_warm".as_ptr(),
                1.0,
                bad_utf8.as_ptr().cast::<c_char>(),
                ptr::null(),
                &mut h2
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert!(h2.is_null());

        // Null, empty, and UTF-8 Chinese control prompts all succeed cleanly
        for ctrl in [ptr::null(), c"".as_ptr(), c"语速很快，紧凑利落".as_ptr()] {
            assert_eq!(
                bellbird_synthesize_stream_with_control(
                    c"text".as_ptr(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    ctrl,
                    ptr::null(),
                    &mut h2
                ),
                VoiceStatus::Ok
            );
            assert!(!h2.is_null());
            voice_stream_free(h2);
            h2 = ptr::null_mut();
        }

        // Explicit intent modes: 0=ManualOverride, 1=FollowSettings, 2=VoiceDesignPreview
        // (with both non-empty prompt and null/empty fallback) succeed; >=3 rejected.
        for (mode, ctrl) in [
            (0u8, c"沉稳克制".as_ptr()),
            (1u8, c"温柔舒缓".as_ptr()),
            (2u8, c"年轻甜美少女，嗓音清脆软萌".as_ptr()),
            (2u8, ptr::null()),
            (2u8, c"   ".as_ptr()),
        ] {
            assert_eq!(
                bellbird_synthesize_stream_with_intent(
                    c"text".as_ptr(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    mode,
                    ctrl,
                    ptr::null(),
                    &mut h2
                ),
                VoiceStatus::Ok
            );
            assert!(!h2.is_null());
            voice_stream_free(h2);
            h2 = ptr::null_mut();
        }
        for invalid_mode in [3u8, 4u8, 255u8] {
            assert_eq!(
                bellbird_synthesize_stream_with_intent(
                    c"text".as_ptr(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    invalid_mode,
                    c"温柔舒缓".as_ptr(),
                    ptr::null(),
                    &mut h2
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert!(h2.is_null());
        }

        // Private voice-cloning C adapters (null / bounds / unsupported checks on mock)
        assert_eq!(bellbird_set_voices_dir(ptr::null()), VoiceStatus::ErrInvalidArg);
        assert_eq!(
            bellbird_set_voices_dir(bad_utf8.as_ptr().cast::<c_char>()),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(bellbird_set_voices_dir(c".".as_ptr()), VoiceStatus::Ok);
        assert_eq!(bellbird_supports_voice_cloning(), 0);

        let custom_ptr = bellbird_list_custom_voices_json();
        assert!(!custom_ptr.is_null());
        let custom_json = CStr::from_ptr(custom_ptr).to_str().expect("valid UTF-8");
        assert_eq!(custom_json, "[]");
        voice_free_string(custom_ptr);

        let dummy_pcm: [i16; 16] = [1000; 16];
        let mut created_json: *mut c_char = ptr::null_mut();
        assert_eq!(
            bellbird_create_voice_from_pcm(
                c"test".as_ptr(),
                dummy_pcm.as_ptr(),
                dummy_pcm.len(),
                16000,
                ptr::null(),
                ptr::null(),
                ptr::null_mut()
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_create_voice_from_pcm(
                c"test".as_ptr(),
                ptr::null(),
                16,
                16000,
                ptr::null(),
                ptr::null(),
                &mut created_json
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_create_voice_from_pcm(
                c"test".as_ptr(),
                dummy_pcm.as_ptr(),
                0,
                16000,
                ptr::null(),
                ptr::null(),
                &mut created_json
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_create_voice_from_pcm(
                c"test".as_ptr(),
                dummy_pcm.as_ptr(),
                dummy_pcm.len(),
                16000,
                ptr::null(),
                ptr::null(),
                &mut created_json
            ),
            VoiceStatus::ErrInvalidModel
        );
        assert!(created_json.is_null());

        // Voice design anchor C adapter (null / UTF-8 / unsupported pipeline checks on mock)
        let mut designed_json: *mut c_char = ptr::null_mut();
        assert_eq!(
            bellbird_create_voice_from_style(
                c"test".as_ptr(),
                c"温柔舒缓".as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut()
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_create_voice_from_style(
                ptr::null(),
                c"温柔舒缓".as_ptr(),
                ptr::null(),
                ptr::null(),
                &mut designed_json
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_create_voice_from_style(
                c"test".as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &mut designed_json
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_create_voice_from_style(
                bad_utf8.as_ptr().cast::<c_char>(),
                c"温柔舒缓".as_ptr(),
                ptr::null(),
                ptr::null(),
                &mut designed_json
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_create_voice_from_style(
                c"test".as_ptr(),
                bad_utf8.as_ptr().cast::<c_char>(),
                ptr::null(),
                ptr::null(),
                &mut designed_json
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_create_voice_from_style(
                c"test".as_ptr(),
                c"温柔舒缓".as_ptr(),
                bad_utf8.as_ptr().cast::<c_char>(),
                ptr::null(),
                &mut designed_json
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_create_voice_from_style(
                c"test".as_ptr(),
                c"温柔舒缓".as_ptr(),
                ptr::null(),
                ptr::null(),
                &mut designed_json
            ),
            VoiceStatus::ErrInvalidModel
        );
        assert!(designed_json.is_null());

        assert_eq!(
            bellbird_delete_custom_voice(ptr::null()),
            VoiceStatus::ErrInvalidArg
        );
        let mut imported_json: *mut c_char = ptr::null_mut();
        let dummy_wav = [0u8; 64];
        assert_eq!(
            bellbird_import_anchor_wav(ptr::null(), 64, ptr::null(), ptr::null(), &mut imported_json),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_import_anchor_wav(dummy_wav.as_ptr(), 0, ptr::null(), ptr::null(), &mut imported_json),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_import_anchor_wav(dummy_wav.as_ptr(), 64, ptr::null(), ptr::null(), ptr::null_mut()),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_import_anchor_wav(
                dummy_wav.as_ptr(),
                64,
                bad_utf8.as_ptr().cast::<c_char>(),
                ptr::null(),
                &mut imported_json
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_import_anchor_wav(dummy_wav.as_ptr(), 64, ptr::null(), ptr::null(), &mut imported_json),
            VoiceStatus::ErrInvalidModel
        );
        assert!(imported_json.is_null());

        let mut exp_buf = [0u8; 64];
        let mut exp_len: usize = 0;
        assert_eq!(
            bellbird_export_anchor_wav(ptr::null(), 0, exp_buf.as_mut_ptr(), exp_buf.len(), &mut exp_len),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_export_anchor_wav(c"custom_a".as_ptr(), 0, ptr::null_mut(), 64, &mut exp_len),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_export_anchor_wav(c"custom_a".as_ptr(), 0, exp_buf.as_mut_ptr(), 64, ptr::null_mut()),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_export_anchor_wav(c"custom_a".as_ptr(), 0, exp_buf.as_mut_ptr(), exp_buf.len(), &mut exp_len),
            VoiceStatus::ErrInvalidModel
        );
        assert_eq!(
            bellbird_delete_custom_voice(c"custom_nonexistent".as_ptr()),
            VoiceStatus::ErrUnknownVoice
        );

        let mut renamed_json: *mut c_char = ptr::null_mut();
        assert_eq!(
            bellbird_rename_custom_voice(c"custom_x".as_ptr(), c"new".as_ptr(), ptr::null_mut()),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_rename_custom_voice(
                c"custom_nonexistent".as_ptr(),
                c"new".as_ptr(),
                &mut renamed_json
            ),
            VoiceStatus::ErrUnknownVoice
        );
        assert!(renamed_json.is_null());

        // Runtime HTP active query (mock backend has no HTP)
        assert_eq!(bellbird_is_htp_active(), 0);

        // Batch FFI null/bounds/validation rejection
        let valid_s1 = c"第一句话。".as_ptr();
        let valid_s2 = c"...".as_ptr();
        let valid_s3 = c"第三句话。".as_ptr();
        let valid_arr = [valid_s1, valid_s2, valid_s3];
        let mut bh = ptr::null_mut();

        assert_eq!(
            bellbird_synthesize_batch_stream(
                valid_arr.as_ptr(),
                valid_arr.len(),
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                ptr::null(),
                ptr::null_mut()
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_synthesize_batch_stream(
                ptr::null(),
                1,
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                ptr::null(),
                &mut bh
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_synthesize_batch_stream(
                valid_arr.as_ptr(),
                0,
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                ptr::null(),
                &mut bh
            ),
            VoiceStatus::ErrInvalidArg
        );
        // Oversized sentence_count > MAX_BATCH_SENTENCES rejected cleanly
        let oversized = vec![valid_s1; MAX_BATCH_SENTENCES + 1];
        assert_eq!(
            bellbird_synthesize_batch_stream(
                oversized.as_ptr(),
                oversized.len(),
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                ptr::null(),
                &mut bh
            ),
            VoiceStatus::ErrInvalidArg
        );
        // Non-finite speech_rate rejected cleanly
        for bad_rate in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                bellbird_synthesize_batch_stream(
                    valid_arr.as_ptr(),
                    valid_arr.len(),
                    c"zh_story_warm".as_ptr(),
                    bad_rate,
                    ptr::null(),
                    ptr::null(),
                    &mut bh
                ),
                VoiceStatus::ErrInvalidArg
            );
        }
        // Unknown voice_id rejected cleanly
        assert_eq!(
            bellbird_synthesize_batch_stream(
                valid_arr.as_ptr(),
                valid_arr.len(),
                c"nonexistent_voice".as_ptr(),
                1.0,
                ptr::null(),
                ptr::null(),
                &mut bh
            ),
            VoiceStatus::ErrUnknownVoice
        );
        // Null item inside sentences array rejected cleanly
        let with_null = [valid_s1, ptr::null()];
        assert_eq!(
            bellbird_synthesize_batch_stream(
                with_null.as_ptr(),
                with_null.len(),
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                ptr::null(),
                &mut bh
            ),
            VoiceStatus::ErrInvalidArg
        );

        // Valid batch stream yields per-sentence boundaries (0 bytes for punctuation-only) and final marker
        assert_eq!(
            bellbird_synthesize_batch_stream(
                valid_arr.as_ptr(),
                valid_arr.len(),
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                ptr::null(),
                &mut bh
            ),
            VoiceStatus::Ok
        );
        assert!(!bh.is_null());
        let mut bmeta = BellbirdBatchChunkMeta::default();
        let mut bbuf = [0u8; 4096];
        // Null / tiny buffer rejection on batch read
        assert_eq!(
            bellbird_batch_read_pcm_into(ptr::null_mut(), bbuf.as_mut_ptr(), bbuf.len(), &mut bmeta),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_batch_read_pcm_into(bh, bbuf.as_mut_ptr(), 1, &mut bmeta),
            VoiceStatus::ErrInvalidArg
        );
        let mut per_sentence_bytes = [0u64; 3];
        let mut saw_done = [false; 3];
        let mut chunks = 0usize;
        loop {
            assert_eq!(
                bellbird_batch_read_pcm_into(bh, bbuf.as_mut_ptr(), bbuf.len(), &mut bmeta),
                VoiceStatus::Ok
            );
            if bmeta.is_final != 0 {
                break;
            }
            chunks += 1;
            let idx = bmeta.sentence_index as usize;
            per_sentence_bytes[idx] += bmeta.bytes_written as u64;
            if bmeta.sentence_done != 0 {
                saw_done[idx] = true;
            }
        }
        assert!(chunks > 0);
        assert!(saw_done.iter().all(|&d| d));
        assert!(per_sentence_bytes[0] > 0);
        assert_eq!(per_sentence_bytes[1], 0);
        assert!(per_sentence_bytes[2] > 0);
        bellbird_batch_stream_free(bh);

        // Batch stream cancellation propagates ErrCancelled (never Ok(is_final=1))
        let btok = voice_cancel_token_new();
        let mut bh_cancel = ptr::null_mut();
        assert_eq!(
            bellbird_synthesize_batch_stream(
                valid_arr.as_ptr(),
                valid_arr.len(),
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                btok,
                &mut bh_cancel
            ),
            VoiceStatus::Ok
        );
        voice_cancel(btok);
        assert_eq!(
            bellbird_batch_read_pcm_into(bh_cancel, bbuf.as_mut_ptr(), bbuf.len(), &mut bmeta),
            VoiceStatus::ErrCancelled
        );
        bellbird_batch_stream_free(bh_cancel);
        voice_cancel_token_free(btok);
        bellbird_batch_stream_free(ptr::null_mut());

        // Hot-reload reset unloads the active default engine and permits re-initializing
        // a different model path in the same process.
        assert_eq!(bellbird_reset_engine(), VoiceStatus::Ok);
        assert_eq!(bellbird_output_sample_rate(), 0);
        // Resetting when already idle is a safe idempotent no-op.
        assert_eq!(bellbird_reset_engine(), VoiceStatus::Ok);
        assert_eq!(
            voice_init_from_path(c"/mock/reloaded.qtts".as_ptr(), cache),
            VoiceStatus::Ok
        );
        assert!(bellbird_output_sample_rate() > 0);
        assert_eq!(bellbird_reset_engine(), VoiceStatus::Ok);
        assert_eq!(bellbird_output_sample_rate(), 0);
    }
}

#[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
#[test]
fn bellbird_reset_engine_rejects_active_npu_lease_and_preserves_engine() {
    use std::sync::Arc;
    use voice_models::factory::OutputMode;
    use voice_models::mock::MockPipeline;
    use voice_models::VoicePipeline;
    use voice_runtime::{LoadedModel, NpuPolicy};

    let _serial = crate::TEST_GLOBAL_SERVICE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let prev = {
        let _init = crate::INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        crate::DEFAULT_TTS_SLOT
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    };

    let exclusive_mock = Arc::new(
        MockPipeline::new()
            .with_model_id("ffi_exclusive_hot_reload_mock")
            .with_npu_policy(NpuPolicy::ExclusiveNpu),
    );
    let protected = crate::runtime()
        .register_protected(Arc::clone(&exclusive_mock) as Arc<dyn LoadedModel>)
        .expect("register protected exclusive mock");
    {
        let mut slot = crate::DEFAULT_TTS_SLOT
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *slot = Some(crate::DefaultTtsBinding {
            protected,
            output: OutputMode::Contract,
            pipeline: Arc::clone(&exclusive_mock) as Arc<dyn VoicePipeline>,
            thermal: crate::runtime().thermal().clone(),
            source: crate::source_key::ModelSourceKey::Path("exclusive_hot_reload.qtts".into()),
            active_streams: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        });
    }

    unsafe {
        let mut handle = ptr::null_mut();
        assert_eq!(
            voice_synthesize_stream(
                c"active stream holds lease".as_ptr(),
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                &mut handle
            ),
            VoiceStatus::Ok
        );
        assert!(!handle.is_null());

        // Busy reset must fail cleanly and leave the original engine bound and usable.
        assert_eq!(bellbird_reset_engine(), VoiceStatus::ErrInternal);
        assert_eq!(
            bellbird_output_sample_rate(),
            voice_contract::AUDIO_SAMPLE_RATE
        );

        voice_stream_free(handle);

        // Engine remains usable immediately after the rejected reset.
        let mut handle2 = ptr::null_mut();
        assert_eq!(
            voice_synthesize_stream(
                c"engine still healthy".as_ptr(),
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                &mut handle2
            ),
            VoiceStatus::Ok
        );
        voice_stream_free(handle2);

        // Once no stream holds the lease, reset unloads cleanly and stays idempotent.
        assert_eq!(bellbird_reset_engine(), VoiceStatus::Ok);
        assert_eq!(bellbird_output_sample_rate(), 0);
        assert_eq!(bellbird_reset_engine(), VoiceStatus::Ok);
    }

    if let Some(binding) = prev {
        let mut slot = crate::DEFAULT_TTS_SLOT
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *slot = Some(binding);
    }
}

#[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
#[test]
fn bellbird_reset_engine_rejects_default_non_exclusive_mock_stream_and_preserves_voices_dir() {
    let _serial = crate::TEST_GLOBAL_SERVICE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    unsafe {
        let cache = c".".as_ptr();
        assert_eq!(bellbird_reset_engine(), VoiceStatus::Ok);
        assert_eq!(
            voice_init_from_path(c"mock_non_exclusive.qtts".as_ptr(), cache),
            VoiceStatus::Ok
        );
        assert_eq!(bellbird_set_voices_dir(c".".as_ptr()), VoiceStatus::Ok);

        let mut handle = ptr::null_mut();
        assert_eq!(
            voice_synthesize_stream(
                c"default mock stream".as_ptr(),
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                &mut handle
            ),
            VoiceStatus::Ok
        );
        assert!(!handle.is_null());

        // Even without ExclusiveNpu, active_streams rejects reset without clearing the slot.
        assert_eq!(bellbird_reset_engine(), VoiceStatus::ErrInternal);
        assert_eq!(
            bellbird_output_sample_rate(),
            voice_contract::AUDIO_SAMPLE_RATE
        );
        assert_eq!(bellbird_set_voices_dir(c".".as_ptr()), VoiceStatus::Ok);

        // Batch stream also pins the engine.
        voice_stream_free(handle);
        let s_arr = [c"批处理一句。".as_ptr()];
        let mut bh = ptr::null_mut();
        assert_eq!(
            bellbird_synthesize_batch_stream(
                s_arr.as_ptr(),
                s_arr.len(),
                c"zh_story_warm".as_ptr(),
                1.0,
                ptr::null(),
                ptr::null(),
                &mut bh
            ),
            VoiceStatus::Ok
        );
        assert_eq!(bellbird_reset_engine(), VoiceStatus::ErrInternal);
        assert_eq!(
            bellbird_output_sample_rate(),
            voice_contract::AUDIO_SAMPLE_RATE
        );
        bellbird_batch_stream_free(bh);

        assert_eq!(bellbird_reset_engine(), VoiceStatus::Ok);
        assert_eq!(bellbird_output_sample_rate(), 0);
    }
}

#[test]
fn format_init_error_log_omits_freeform_paths_and_filenames() {
    let cases = [
        (
            TtsError::InvalidModel("/data/user/0/secret dir/my voice.qtts bad header".into()),
            "bellbird_init_native failed: kind=InvalidModel status=3",
        ),
        (
            TtsError::InvalidArgument("C:\\Users\\Alice\\private model.qtts".into()),
            "bellbird_init_native failed: kind=InvalidArgument status=2",
        ),
        (
            TtsError::Internal("io error reading /sdcard/my secret.qtts".into()),
            "bellbird_init_native failed: kind=Internal status=99",
        ),
        (
            TtsError::UnknownVoice("custom_secret_voice".into()),
            "bellbird_init_native failed: kind=UnknownVoice status=4",
        ),
        (
            TtsError::NotInitialized,
            "bellbird_init_native failed: kind=NotInitialized status=1",
        ),
        (
            TtsError::AlreadyInitialized,
            "bellbird_init_native failed: kind=AlreadyInitialized status=3",
        ),
        (
            TtsError::Cancelled,
            "bellbird_init_native failed: kind=Cancelled status=5",
        ),
    ];
    for (err, expected) in cases {
        let formatted = super::format_init_error_log(&err);
        assert_eq!(formatted, expected);
        assert!(!formatted.contains("secret"));
        assert!(!formatted.contains(".qtts"));
        assert!(!formatted.contains('/'));
        assert!(!formatted.contains('\\'));
    }
}

#[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
#[test]
fn reset_default_engine_rejected_during_active_custom_voice_operation() {
    use std::path::Path;
    use std::sync::{Arc, Barrier};
    use voice_contract::{CancelToken, SynthesisRequest, ThermalLevel, VoiceInfo};
    use voice_models::factory::OutputMode;
    use voice_models::mock::MockPipeline;
    use voice_models::voice_store::StoredVoiceMeta;
    use voice_models::{VoiceAnchorStore, VoicePipeline};
    use voice_runtime::stream::PcmStream;
    use voice_runtime::{LoadedModel, MemoryFootprint, NpuPolicy, ResidencyState};

    struct BlockingStore {
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
    }

    impl VoiceAnchorStore for BlockingStore {
        fn supports_voice_cloning(&self) -> bool {
            true
        }
        fn set_voices_dir(&self, _dir: &Path) -> Result<(), TtsError> {
            Ok(())
        }
        fn list_custom_voices(&self) -> Vec<StoredVoiceMeta> {
            Vec::new()
        }
        fn create_voice_from_pcm(
            &self,
            _: &str,
            _: &[i16],
            _: u32,
            _: Option<&str>,
            _: &CancelToken,
        ) -> Result<StoredVoiceMeta, TtsError> {
            Err(TtsError::Internal("unused".into()))
        }
        fn create_voice_from_style(
            &self,
            _: &str,
            _: &str,
            _: Option<&str>,
            _: &CancelToken,
        ) -> Result<StoredVoiceMeta, TtsError> {
            Err(TtsError::Internal("unused".into()))
        }
        fn delete_custom_voice(&self, _voice_id: &str) -> Result<bool, TtsError> {
            self.entered.wait();
            self.release.wait();
            Ok(true)
        }
        fn rename_custom_voice(&self, _: &str, _: &str) -> Result<StoredVoiceMeta, TtsError> {
            Err(TtsError::Internal("unused".into()))
        }
        fn import_anchor_wav(
            &self,
            _: &[u8],
            _: Option<&str>,
            _: &CancelToken,
        ) -> Result<StoredVoiceMeta, TtsError> {
            Err(TtsError::Internal("unused".into()))
        }
        fn export_anchor_wav(&self, _: &str, _: bool) -> Result<Vec<u8>, TtsError> {
            Err(TtsError::Internal("unused".into()))
        }
    }

    struct PipelineWithBlockingStore {
        inner: MockPipeline,
        store: BlockingStore,
    }

    impl LoadedModel for PipelineWithBlockingStore {
        fn model_id(&self) -> &str {
            "blocking_voice_store_mock"
        }
        fn arch(&self) -> &str {
            "mock"
        }
        fn npu_policy(&self) -> NpuPolicy {
            NpuPolicy::CoResident
        }
        fn residency(&self) -> ResidencyState {
            ResidencyState::Active
        }
        fn memory_footprint(&self) -> MemoryFootprint {
            MemoryFootprint::default()
        }
        fn park_npu(&self) -> Result<(), TtsError> {
            Ok(())
        }
        fn activate_npu(&self) -> Result<(), TtsError> {
            Ok(())
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn into_any_arc(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync> {
            self
        }
    }

    impl VoicePipeline for PipelineWithBlockingStore {
        fn pipeline_name(&self) -> &'static str {
            "blocking_voice_store_mock"
        }
        fn output_sample_rate(&self) -> u32 {
            self.inner.output_sample_rate()
        }
        fn list_voices(&self) -> Vec<VoiceInfo> {
            self.inner.list_voices()
        }
        fn synthesize_stream(
            &self,
            req: SynthesisRequest,
            cancel: CancelToken,
            thermal: ThermalLevel,
        ) -> Result<Box<dyn PcmStream>, TtsError> {
            self.inner.synthesize_stream(req, cancel, thermal)
        }
        fn voice_store(&self) -> Option<&dyn VoiceAnchorStore> {
            Some(&self.store)
        }
    }

    let _serial = crate::TEST_GLOBAL_SERVICE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let prev = {
        let _init = crate::INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        crate::DEFAULT_TTS_SLOT
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    };

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let model = Arc::new(PipelineWithBlockingStore {
        inner: MockPipeline::new().with_npu_policy(NpuPolicy::CoResident),
        store: BlockingStore {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        },
    });
    let protected = crate::runtime()
        .register_protected(Arc::clone(&model) as Arc<dyn LoadedModel>)
        .expect("register blocking voice store mock");
    {
        let mut slot = crate::DEFAULT_TTS_SLOT
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *slot = Some(crate::DefaultTtsBinding {
            protected,
            output: OutputMode::Contract,
            pipeline: Arc::clone(&model) as Arc<dyn VoicePipeline>,
            thermal: crate::runtime().thermal().clone(),
            source: crate::source_key::ModelSourceKey::Path("blocking_store.qtts".into()),
            active_streams: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        });
    }

    let worker = std::thread::spawn(|| crate::delete_custom_voice("custom_1"));
    entered.wait();
    // While delete_custom_voice holds ActiveStreamGuard, reset_default_engine must reject.
    assert!(matches!(
        crate::reset_default_engine(),
        Err(TtsError::Internal(_))
    ));
    // unload_model(default_handle) must enforce the same active_streams guard.
    let active_handle = crate::DEFAULT_TTS_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .unwrap()
        .protected
        .handle();
    assert!(matches!(
        crate::unload_model(active_handle),
        Err(TtsError::Internal(_))
    ));
    assert_eq!(
        bellbird_output_sample_rate(),
        voice_contract::AUDIO_SAMPLE_RATE
    );
    release.wait();
    assert!(worker.join().unwrap().unwrap());

    assert!(crate::unload_model(active_handle).is_ok());
    assert_eq!(bellbird_output_sample_rate(), 0);

    if let Some(binding) = prev {
        let mut slot = crate::DEFAULT_TTS_SLOT
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *slot = Some(binding);
    }
}

#[test]
fn bridge_header_declares_all_bellbird_exports_and_matches_layout() {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let header_path = manifest_dir.join("include/bellbird_bridge.h");
    let header = fs::read_to_string(&header_path).expect("read bellbird_bridge.h");

    // Collect every `bellbird_*` symbol declared in `bellbird_bridge.h`.
    let mut header_syms = BTreeSet::new();
    for line in header.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("/*") || trimmed.starts_with('*') || trimmed.starts_with('#') {
            continue;
        }
        let mut rest = trimmed;
        while let Some(idx) = rest.find("bellbird_") {
            let after = &rest[idx..];
            let end = after
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .unwrap_or(after.len());
            if after[end..].trim_start().starts_with('(') {
                header_syms.insert(after[..end].to_owned());
            }
            rest = &after[end..];
        }
    }

    // Collect every `extern "C" fn bellbird_*` exported in `src/ffi/*.rs`.
    let ffi_dir = manifest_dir.join("src/ffi");
    let mut rust_syms = BTreeSet::new();
    for entry in fs::read_dir(&ffi_dir).expect("read src/ffi dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|s| s.to_str()) != Some("rs") {
            continue;
        }
        if path.file_name().and_then(|s| s.to_str()) == Some("tests.rs") {
            continue;
        }
        let src = fs::read_to_string(&path).expect("read ffi source file");
        for line in src.lines() {
            if let Some(idx) = line.find("extern \"C\" fn bellbird_") {
                let after = &line[idx + "extern \"C\" fn ".len()..];
                let end = after
                    .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .unwrap_or(after.len());
                rust_syms.insert(after[..end].to_owned());
            }
        }
    }

    assert!(!rust_syms.is_empty(), "expected bellbird_* exports in src/ffi");
    let missing_in_header: Vec<_> = rust_syms.difference(&header_syms).cloned().collect();
    let stale_in_header: Vec<_> = header_syms.difference(&rust_syms).cloned().collect();
    assert!(
        missing_in_header.is_empty() && stale_in_header.is_empty(),
        "bellbird_bridge.h drift detected: missing={missing_in_header:?}, stale={stale_in_header:?}"
    );

    // Assert BellbirdBatchChunkMeta layout matches the C struct definition in bellbird_bridge.h.
    assert_eq!(std::mem::size_of::<BellbirdBatchChunkMeta>(), 12);
    assert_eq!(std::mem::align_of::<BellbirdBatchChunkMeta>(), 4);
    assert_eq!(std::mem::offset_of!(BellbirdBatchChunkMeta, bytes_written), 0);
    assert_eq!(std::mem::offset_of!(BellbirdBatchChunkMeta, sentence_index), 4);
    assert_eq!(std::mem::offset_of!(BellbirdBatchChunkMeta, sentence_done), 8);
    assert_eq!(std::mem::offset_of!(BellbirdBatchChunkMeta, is_final), 9);

    // Assert BellbirdMusicProgress layout AND exact ordered C field declarations match bellbird_bridge.h.
    use crate::music::BellbirdMusicProgress;
    assert_eq!(std::mem::size_of::<BellbirdMusicProgress>(), 24);
    assert_eq!(std::mem::align_of::<BellbirdMusicProgress>(), 8);
    assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, stage), 0);
    assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, flags), 1);
    assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, current), 4);
    assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, total), 8);
    assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, emitted_samples), 16);
    let progress_start = header
        .find("typedef struct BellbirdMusicProgress {")
        .expect("BellbirdMusicProgress struct definition missing from bellbird_bridge.h");
    let progress_body_start = progress_start + "typedef struct BellbirdMusicProgress {".len();
    let progress_end = header[progress_body_start..]
        .find("} BellbirdMusicProgress;")
        .expect("BellbirdMusicProgress closing typedef missing from bellbird_bridge.h");
    let progress_fields: Vec<String> = header[progress_body_start..progress_body_start + progress_end]
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        progress_fields,
        vec![
            "uint8_t stage;",
            "uint8_t flags;",
            "uint8_t _pad[2];",
            "uint32_t current;",
            "uint32_t total;",
            "uint32_t _pad2;",
            "uint64_t emitted_samples;",
        ],
        "BellbirdMusicProgress C field order/types drifted in bellbird_bridge.h"
    );

    // Assert BellbirdPcmHealth layout AND exact ordered C field declarations match bellbird_bridge.h.
    assert_eq!(std::mem::size_of::<BellbirdPcmHealth>(), 40);
    assert_eq!(std::mem::align_of::<BellbirdPcmHealth>(), 8);
    assert_eq!(std::mem::offset_of!(BellbirdPcmHealth, frame_count), 0);
    assert_eq!(std::mem::offset_of!(BellbirdPcmHealth, clip_count), 8);
    assert_eq!(std::mem::offset_of!(BellbirdPcmHealth, hard_jump_count), 16);
    assert_eq!(std::mem::offset_of!(BellbirdPcmHealth, rms_db), 24);
    assert_eq!(std::mem::offset_of!(BellbirdPcmHealth, peak_abs), 32);
    assert_eq!(std::mem::offset_of!(BellbirdPcmHealth, is_silent), 36);
    assert_eq!(std::mem::offset_of!(BellbirdPcmHealth, is_clipped), 37);
    assert_eq!(std::mem::offset_of!(BellbirdPcmHealth, is_healthy), 38);
    assert_eq!(std::mem::offset_of!(BellbirdPcmHealth, _pad), 39);
    let health_start = header
        .find("typedef struct BellbirdPcmHealth {")
        .expect("BellbirdPcmHealth struct definition missing from bellbird_bridge.h");
    let health_body_start = health_start + "typedef struct BellbirdPcmHealth {".len();
    let health_end = header[health_body_start..]
        .find("} BellbirdPcmHealth;")
        .expect("BellbirdPcmHealth closing typedef missing from bellbird_bridge.h");
    let health_fields: Vec<String> = header[health_body_start..health_body_start + health_end]
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        health_fields,
        vec![
            "uint64_t frame_count;",
            "uint64_t clip_count;",
            "uint64_t hard_jump_count;",
            "double rms_db;",
            "uint32_t peak_abs;",
            "uint8_t is_silent;",
            "uint8_t is_clipped;",
            "uint8_t is_healthy;",
            "uint8_t _pad;",
        ],
        "BellbirdPcmHealth C field order/types drifted in bellbird_bridge.h"
    );

    // Assert BellbirdMusicRenderResult layout AND exact ordered C field declarations match bellbird_bridge.h.
    assert_eq!(std::mem::size_of::<BellbirdMusicRenderResult>(), 56);
    assert_eq!(std::mem::align_of::<BellbirdMusicRenderResult>(), 8);
    assert_eq!(std::mem::offset_of!(BellbirdMusicRenderResult, pcm_bytes_written), 0);
    assert_eq!(std::mem::offset_of!(BellbirdMusicRenderResult, sample_rate), 8);
    assert_eq!(std::mem::offset_of!(BellbirdMusicRenderResult, duration_ms), 12);
    assert_eq!(std::mem::offset_of!(BellbirdMusicRenderResult, health), 16);
    let render_start = header
        .find("typedef struct BellbirdMusicRenderResult {")
        .expect("BellbirdMusicRenderResult struct definition missing from bellbird_bridge.h");
    let render_body_start = render_start + "typedef struct BellbirdMusicRenderResult {".len();
    let render_end = header[render_body_start..]
        .find("} BellbirdMusicRenderResult;")
        .expect("BellbirdMusicRenderResult closing typedef missing from bellbird_bridge.h");
    let render_fields: Vec<String> = header[render_body_start..render_body_start + render_end]
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        render_fields,
        vec![
            "uint64_t pcm_bytes_written;",
            "uint32_t sample_rate;",
            "uint32_t duration_ms;",
            "BellbirdPcmHealth health;",
        ],
        "BellbirdMusicRenderResult C field order/types drifted in bellbird_bridge.h"
    );

    // Assert modality & music stage/flag macros match Rust enums/constants.
    assert!(header.contains(&format!(
        "#define BELLBIRD_MODALITY_UNKNOWN  {}u",
        crate::ModelModality::Unknown as u8
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MODALITY_TTS      {}u",
        crate::ModelModality::Tts as u8
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MODALITY_MUSIC    {}u",
        crate::ModelModality::Music as u8
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MUSIC_STAGE_ENCODING_TEXT  {}u",
        crate::music::MUSIC_STAGE_ENCODING_TEXT
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MUSIC_STAGE_COMPOSING_LM   {}u",
        crate::music::MUSIC_STAGE_COMPOSING_LM
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MUSIC_STAGE_RENDERING_FLOW {}u",
        crate::music::MUSIC_STAGE_RENDERING_FLOW
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MUSIC_STAGE_DECODING_AUDIO {}u",
        crate::music::MUSIC_STAGE_DECODING_AUDIO
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MUSIC_STAGE_DONE           {}u",
        crate::music::MUSIC_STAGE_DONE
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MUSIC_FLAG_NPU_RELEASED    {}u",
        crate::music::MUSIC_FLAG_NPU_RELEASED
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MUSIC_FLAG_DECODER_256     {}u",
        crate::music::MUSIC_FLAG_DECODER_256
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MUSIC_FLAG_LYRIC_ALIGNMENT_READY {}u",
        crate::music::MUSIC_FLAG_LYRIC_ALIGNMENT_READY
    )));

    // Assert key numeric macros in bellbird_bridge.h match Rust constants.
    assert!(header.contains(&format!(
        "#define BELLBIRD_MAX_BATCH_SENTENCES    {}",
        crate::MAX_BATCH_SENTENCES
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MAX_BATCH_TOTAL_BYTES  ({}u * 1024u)",
        crate::MAX_BATCH_TOTAL_BYTES / 1024
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MAX_ANCHOR_WAV_BYTES   {}u",
        voice_models::voice_store::MAX_ANCHOR_WAV_BYTES
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_ALIGNMENT_WORD_DSP     {}",
        voice_align::AlignmentMode::WordDsp as u8
    )));
    assert!(header.contains(&format!(
        "#define BELLBIRD_MAX_ALIGNMENT_INTS     ({} * 3)",
        voice_align::MAX_TOKENS
    )));
    assert_eq!(voice_align::MAX_TOKEN_INTS, 384 * 3);
    assert!(header.contains("#define BELLBIRD_MAX_OBSERVATION_LEN    1024"));
    assert!(header.contains("void bellbird_perf_capture_set(uint8_t enabled);"));
    assert!(header.contains("uint8_t bellbird_perf_enabled_v1(void);"));
    assert!(header.contains("uint8_t bellbird_perf_emit_v1(const char* line);"));
    assert!(header.contains("size_t bellbird_perf_drain(uint8_t* out_buf, size_t out_cap);"));
}

#[test]
fn bellbird_perf_bridge_roundtrip_validation_and_truncation() {
    struct CaptureGuard;
    impl Drop for CaptureGuard {
        fn drop(&mut self) {
            bellbird_perf_capture_set(0);
            let _ = voice_runtime::diagnostics::drain_capture_lines();
        }
    }

    let _serial = crate::TEST_GLOBAL_SERVICE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _guard = CaptureGuard;
    let env_on = std::env::var_os("VOICE_PROFILE").as_deref() == Some(std::ffi::OsStr::new("1"));

    bellbird_perf_capture_set(0);
    let _ = voice_runtime::diagnostics::drain_capture_lines();
    if !env_on {
        assert_eq!(bellbird_perf_enabled_v1(), 0);
        unsafe {
            assert_eq!(bellbird_perf_emit_v1(ptr::null()), 0);
            assert_eq!(bellbird_perf_emit_v1(c"ev=seg_start seg=0".as_ptr()), 0);
        }
    }

    bellbird_perf_capture_set(1);
    assert_eq!(bellbird_perf_enabled_v1(), 1);
    unsafe {
        assert_eq!(bellbird_perf_emit_v1(ptr::null()), 0);
        assert_eq!(bellbird_perf_emit_v1(c"ev=stage path=/data/secret".as_ptr()), 0);
        assert_eq!(bellbird_perf_emit_v1(c"ev=stage text=hello".as_ptr()), 0);
        assert_eq!(bellbird_perf_emit_v1(c"ev=stage name=你好".as_ptr()), 0);
        assert_eq!(bellbird_perf_emit_v1(c"ev=stage backend=aa:bb:cc:dd:ee:ff".as_ptr()), 0);
        let oversize = std::ffi::CString::new(format!("ev={}", "x".repeat(520))).unwrap();
        assert_eq!(bellbird_perf_emit_v1(oversize.as_ptr()), 0);
        assert_eq!(bellbird_perf_emit_v1(c"ev=seg_start seg=1".as_ptr()), 1);
        assert_eq!(bellbird_perf_emit_v1(c"ev=seg_start seg=2".as_ptr()), 1);
        assert_eq!(bellbird_perf_emit_v1(c"ev=seg_start seg=3".as_ptr()), 1);

        // Null / zero cap / >isize::MAX do not drain buffered lines.
        let mut buf = [0u8; 64];
        assert_eq!(bellbird_perf_drain(ptr::null_mut(), 64), 0);
        assert_eq!(bellbird_perf_drain(buf.as_mut_ptr(), 0), 0);
        assert_eq!(bellbird_perf_drain(buf.as_mut_ptr(), (isize::MAX as usize) + 1), 0);

        // Whole-line boundary truncation (fits first two lines = 37 bytes, drops third).
        let mut small = [0u8; 45];
        let n = bellbird_perf_drain(small.as_mut_ptr(), small.len());
        let text = std::str::from_utf8(&small[..n]).expect("utf8");
        assert_eq!(text, "ev=seg_start seg=1\nev=seg_start seg=2");

        // Re-draining when empty returns 0.
        assert_eq!(bellbird_perf_drain(buf.as_mut_ptr(), buf.len()), 0);

        // Capacity smaller than the first line returns 0 cleanly.
        assert_eq!(bellbird_perf_emit_v1(c"ev=seg_start seg=12345".as_ptr()), 1);
        let mut tiny = [0u8; 4];
        assert_eq!(bellbird_perf_drain(tiny.as_mut_ptr(), tiny.len()), 0);

        // Full ring drains 100% of its lines into a MAX_CAPTURE_BYTES buffer with zero loss.
        let max_bytes = voice_runtime::diagnostics::MAX_CAPTURE_BYTES;
        let payload = "a".repeat(32);
        let mut total_pushed = 0usize;
        for i in 0..500usize {
            let line = std::ffi::CString::new(format!(
                "ev=stage t_ms={i:07} stage=locdit backend=qnn-htp-v79 calls=1000 total_us=4000000 max_us=1200000 name={payload} cat=npu role=pri delegate=npu sg=voxcpm2.locdit.layer01.block02 target=qnn:v79 htp_shared=ok component=decode anomaly=silent_output decode_hint=Sustained state=gate_open reason=none outcome=done model=voxcpm action=retry_cpu_only eff=1"
            ))
            .unwrap();
            assert_eq!(bellbird_perf_emit_v1(line.as_ptr()), 1);
            total_pushed += 1;
        }
        let mut full = vec![0u8; max_bytes];
        let drained = bellbird_perf_drain(full.as_mut_ptr(), full.len());
        assert!(drained > 0 && drained <= max_bytes);
        // Ring MUST now be empty (all lines fit in MAX_CAPTURE_BYTES).
        assert_eq!(bellbird_perf_drain(buf.as_mut_ptr(), buf.len()), 0);
        let drained_str = std::str::from_utf8(&full[..drained]).expect("utf8");
        let last_line = drained_str.lines().last().unwrap();
        assert!(last_line.contains(&format!("t_ms={:07}", total_pushed - 1)));
    }
}

#[test]
fn music_dsp_and_atomic_wav_ffi_bounds_and_roundtrip() {
    use std::ffi::CString;

    fn make_const_stereo(frames: usize, l: i16, r: i16) -> Vec<u8> {
        let mut out = Vec::with_capacity(frames * 4);
        for _ in 0..frames {
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&r.to_le_bytes());
        }
        out
    }

    let tmp_dir = std::env::temp_dir().join(format!(
        "voice_service_music_dsp_ffi_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let a = make_const_stereo(32, 10_000, -10_000);
    let b = make_const_stereo(32, 0, 12_000);
    let mut out = vec![0u8; 32 * 4];
    let mut out_len: usize = 999;
    let mut health = BellbirdPcmHealth::default();

    unsafe {
        // Crossfade error bounds
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                a.as_ptr(), a.len(), b.as_ptr(), b.len(), 32, out.as_mut_ptr(), out.len(), ptr::null_mut()
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                ptr::null(), 4, b.as_ptr(), b.len(), 32, out.as_mut_ptr(), out.len(), &mut out_len
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(out_len, 0);
        // Unaligned length
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                a.as_ptr(), 3, b.as_ptr(), b.len(), 32, out.as_mut_ptr(), out.len(), &mut out_len
            ),
            VoiceStatus::ErrInvalidArg
        );
        // Oversized length (> isize::MAX)
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                a.as_ptr(), (isize::MAX as usize) + 1, b.as_ptr(), b.len(), 32, out.as_mut_ptr(), out.len(), &mut out_len
            ),
            VoiceStatus::ErrInvalidArg
        );
        // Insufficient output capacity
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                a.as_ptr(), a.len(), b.as_ptr(), b.len(), 16, out.as_mut_ptr(), 8, &mut out_len
            ),
            VoiceStatus::ErrInvalidArg
        );
        // Crossfade aliasing / overlap rejection (full and partial overlap with tail_a / head_b)
        let mut alias_buf = make_const_stereo(64, 5_000, -5_000);
        let len_half = 32 * 4;
        // Complete overlap with tail_a
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                alias_buf.as_ptr(), len_half, b.as_ptr(), b.len(), 16, alias_buf.as_mut_ptr(), len_half, &mut out_len
            ),
            VoiceStatus::ErrInvalidArg
        );
        // Partial overlap with tail_a (out starts mid-tail_a)
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                alias_buf.as_ptr(), len_half, b.as_ptr(), b.len(), 16, alias_buf.as_mut_ptr().add(16), len_half, &mut out_len
            ),
            VoiceStatus::ErrInvalidArg
        );
        // Complete overlap with head_b
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                a.as_ptr(), a.len(), alias_buf.as_ptr(), len_half, 16, alias_buf.as_mut_ptr(), len_half, &mut out_len
            ),
            VoiceStatus::ErrInvalidArg
        );
        // Partial overlap with head_b (tail of out overlaps head_b)
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                a.as_ptr(), a.len(), alias_buf.as_ptr().add(len_half), len_half, 16, alias_buf.as_mut_ptr(), len_half + 16, &mut out_len
            ),
            VoiceStatus::ErrInvalidArg
        );

        // Misaligned typed pointer rejection (out_len, out_health)
        #[repr(align(16))]
        struct AlignedBytes([u8; 128]);
        let mut unaligned = AlignedBytes([0u8; 128]);
        let bad_ptr = unaligned.0.as_mut_ptr().add(1);
        assert!(std::mem::align_of::<usize>() > 1);
        assert!(std::mem::align_of::<BellbirdPcmHealth>() > 1);
        assert!(std::mem::align_of::<BellbirdMusicRenderResult>() > 1);
        assert!(std::mem::align_of::<voice_contract::CancelToken>() > 1);
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                a.as_ptr(), a.len(), b.as_ptr(), b.len(), 16, out.as_mut_ptr(), out.len(), bad_ptr.cast::<usize>()
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_music_dsp_check_pcm_health(a.as_ptr(), a.len(), bad_ptr.cast::<BellbirdPcmHealth>()),
            VoiceStatus::ErrInvalidArg
        );

        // Crossfade out_len aliasing rejection (out_len overlapping tail_a, head_b, or out_buf)
        let mut out_len_alias = AlignedBytes([0x5Au8; 128]);
        let alias_word_ptr = out_len_alias.0.as_mut_ptr().cast::<usize>();
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                out_len_alias.0.as_ptr(), 32, b.as_ptr(), b.len(), 8, out.as_mut_ptr(), out.len(), alias_word_ptr
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(out_len_alias.0[0], 0x5A, "out_len aliasing tail_a must not mutate input");
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                a.as_ptr(), a.len(), out_len_alias.0.as_ptr(), 32, 8, out.as_mut_ptr(), out.len(), alias_word_ptr
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(out_len_alias.0[0], 0x5A, "out_len aliasing head_b must not mutate input");
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                a.as_ptr(), a.len(), b.as_ptr(), b.len(), 8, out_len_alias.0.as_mut_ptr(), 64, alias_word_ptr
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(out_len_alias.0[0], 0x5A, "out_len aliasing out_buf must not mutate output");

        // Valid crossfade into genuinely uninitialized MaybeUninit output buffer
        let mut uninit_out = std::mem::MaybeUninit::<[u8; 16 * 4]>::uninit();
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                a.as_ptr(), a.len(), b.as_ptr(), b.len(), 16, uninit_out.as_mut_ptr().cast::<u8>(), 16 * 4, &mut out_len
            ),
            VoiceStatus::Ok
        );
        assert_eq!(out_len, 16 * 4);
        let init_out = uninit_out.assume_init();
        assert_eq!(i16::from_le_bytes([init_out[0], init_out[1]]), 10_000);

        // Valid crossfade
        assert_eq!(
            bellbird_music_dsp_crossfade_pcm16(
                a.as_ptr(), a.len(), b.as_ptr(), b.len(), 16, out.as_mut_ptr(), out.len(), &mut out_len
            ),
            VoiceStatus::Ok
        );
        assert_eq!(out_len, 16 * 4);

        // Fade in/out bounds & valid execution
        assert_eq!(bellbird_music_dsp_fade_in_pcm16(ptr::null_mut(), 4, 0, 10), VoiceStatus::ErrInvalidArg);
        assert_eq!(bellbird_music_dsp_fade_in_pcm16(out.as_mut_ptr(), 3, 0, 10), VoiceStatus::ErrInvalidArg);
        assert_eq!(bellbird_music_dsp_fade_out_pcm16(ptr::null_mut(), 4, 10), VoiceStatus::ErrInvalidArg);
        assert_eq!(bellbird_music_dsp_fade_out_pcm16(out.as_mut_ptr(), 5, 10), VoiceStatus::ErrInvalidArg);
        let mut fade_buf = make_const_stereo(20, 16_000, -16_000);
        assert_eq!(bellbird_music_dsp_fade_in_pcm16(fade_buf.as_mut_ptr(), fade_buf.len(), 0, 10), VoiceStatus::Ok);
        assert_eq!(i16::from_le_bytes([fade_buf[0], fade_buf[1]]), 0);
        assert_eq!(bellbird_music_dsp_fade_out_pcm16(fade_buf.as_mut_ptr(), fade_buf.len(), 10), VoiceStatus::Ok);
        assert_eq!(i16::from_le_bytes([fade_buf[fade_buf.len() - 4], fade_buf[fade_buf.len() - 3]]), 0);

        // Health check bounds & valid execution
        assert_eq!(bellbird_music_dsp_check_pcm_health(a.as_ptr(), a.len(), ptr::null_mut()), VoiceStatus::ErrInvalidArg);
        assert_eq!(bellbird_music_dsp_check_pcm_health(ptr::null(), 4, &mut health), VoiceStatus::ErrInvalidArg);
        assert_eq!(bellbird_music_dsp_check_pcm_health(a.as_ptr(), 3, &mut health), VoiceStatus::ErrInvalidArg);
        assert_eq!(bellbird_music_dsp_check_pcm_health(a.as_ptr(), a.len(), &mut health), VoiceStatus::Ok);
        assert_eq!(health.frame_count, 32);
        assert_eq!(health.is_healthy, 1);
        assert_eq!(health.is_silent, 0);
        assert_eq!(health.is_clipped, 0);
        assert_eq!(health._pad, 0);

        // Atomic WAV write bounds & roundtrip
        let wav_path = tmp_dir.join("helper.wav");
        let wav_cstr = CString::new(wav_path.to_str().unwrap()).unwrap();
        assert_eq!(bellbird_music_write_wav_atomic(ptr::null(), a.as_ptr(), a.len(), 48_000), VoiceStatus::ErrInvalidArg);
        assert_eq!(bellbird_music_write_wav_atomic(c"".as_ptr(), a.as_ptr(), a.len(), 48_000), VoiceStatus::ErrInvalidArg);
        assert_eq!(bellbird_music_write_wav_atomic(wav_cstr.as_ptr(), a.as_ptr(), 3, 48_000), VoiceStatus::ErrInvalidArg);
        assert_eq!(bellbird_music_write_wav_atomic(wav_cstr.as_ptr(), a.as_ptr(), a.len(), 0), VoiceStatus::ErrInvalidArg);
        assert_eq!(bellbird_music_write_wav_atomic(wav_cstr.as_ptr(), a.as_ptr(), a.len(), 48_000), VoiceStatus::Ok);
        let written = std::fs::read(&wav_path).unwrap();
        let info = voice_dsp::music_dsp::parse_stereo_wav_header(&written).unwrap();
        assert_eq!(info.sample_rate, 48_000);
        assert_eq!(&written[info.data_offset..], a.as_slice());

        // bellbird_music_render_to_wav null / empty / invalid args
        let mut res = BellbirdMusicRenderResult::default();
        assert_eq!(
            bellbird_music_render_to_wav(ptr::null(), wav_cstr.as_ptr(), ptr::null(), None, ptr::null_mut(), &mut res),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_music_render_to_wav(c"{}".as_ptr(), ptr::null(), ptr::null(), None, ptr::null_mut(), &mut res),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_music_render_to_wav(c"{}".as_ptr(), wav_cstr.as_ptr(), ptr::null(), None, ptr::null_mut(), ptr::null_mut()),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_music_render_to_wav(c"{}".as_ptr(), c"".as_ptr(), ptr::null(), None, ptr::null_mut(), &mut res),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_music_render_to_wav(
                c"{}".as_ptr(), wav_cstr.as_ptr(), ptr::null(), None, ptr::null_mut(), bad_ptr.cast::<BellbirdMusicRenderResult>()
            ),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_music_render_to_wav(
                c"{}".as_ptr(), wav_cstr.as_ptr(), bad_ptr.cast::<voice_contract::CancelToken>(), None, ptr::null_mut(), &mut res
            ),
            VoiceStatus::ErrInvalidArg
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn render_music_stream_to_wav_atomic_publish_cancel_and_health_gates() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use voice_contract::CancelToken;
    use crate::music::{MusicRequestParams, MusicRunner, MusicStreamHandle, MusicStreamHooks, RollingLatentTail};

    struct ScriptedRunner {
        chunks: Vec<Vec<f32>>,
        fail_after: Option<TtsError>,
    }

    impl MusicRunner for ScriptedRunner {
        fn run_streaming(
            &self,
            _params: &MusicRequestParams,
            cancel: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<Option<RollingLatentTail>, TtsError> {
            for (idx, chunk) in self.chunks.iter().enumerate() {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                (hooks.on_progress)(2, (idx + 1) as u32, self.chunks.len() as u32);
                (hooks.on_pcm_f32)(chunk);
            }
            if let Some(ref err) = self.fail_after {
                return Err(err.clone());
            }
            Ok(None)
        }
    }

    fn sine_chunk(frames: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 48_000.0).sin() * 0.5;
            out.push(v);
            out.push(v);
        }
        out
    }

    let tmp_dir = std::env::temp_dir().join(format!(
        "voice_service_render_wav_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Healthy stream reaches EOF and publishes valid WAV with progress callbacks.
    let ok_path = tmp_dir.join("ok.wav");
    let cancel = CancelToken::new();
    let runner = Arc::new(ScriptedRunner {
        chunks: vec![sine_chunk(2_400), sine_chunk(2_400)],
        fail_after: None,
    });
    let stream = MusicStreamHandle::spawn(runner, MusicRequestParams::self_check(), cancel.clone(), None, None).unwrap();
    let mut snapshots = Vec::new();
    let summary = render_music_stream_to_wav(&stream, &ok_path, &cancel, |p| {
        snapshots.push(*p);
    })
    .expect("healthy render should succeed");
    assert!(snapshots.len() >= 2, "expected initial + final progress callbacks, got {}", snapshots.len());
    for pair in snapshots.windows(2) {
        assert!(
            pair[0].emitted_samples <= pair[1].emitted_samples,
            "emitted_samples must be monotonically non-decreasing: {} -> {}",
            pair[0].emitted_samples,
            pair[1].emitted_samples
        );
    }
    assert!(
        snapshots.last().unwrap().emitted_samples > 0,
        "final progress snapshot should report emitted samples > 0"
    );
    assert_eq!(summary.sample_rate, 48_000);
    assert_eq!(summary.pcm_bytes_written, 4_800 * 4);
    assert_eq!(summary.duration_ms, 100);
    assert_eq!(summary.health.is_healthy, 1);
    assert_eq!(summary.health.frame_count, 4_800);
    let disk = std::fs::read(&ok_path).unwrap();
    let info = voice_dsp::music_dsp::parse_stereo_wav_header(&disk).unwrap();
    assert_eq!(info.data_bytes as u64, summary.pcm_bytes_written);

    // 2. Cancelled token refuses to publish or leave temp files.
    let cancel_path = tmp_dir.join("cancelled.wav");
    let pre_cancel = CancelToken::new();
    pre_cancel.cancel();
    let runner_c = Arc::new(ScriptedRunner { chunks: vec![sine_chunk(512)], fail_after: None });
    let stream_c = MusicStreamHandle::spawn(runner_c, MusicRequestParams::self_check(), CancelToken::new(), None, None).unwrap();
    assert_eq!(
        render_music_stream_to_wav(&stream_c, &cancel_path, &pre_cancel, |_| {}).unwrap_err(),
        VoiceStatus::ErrCancelled
    );
    assert!(!cancel_path.exists());

    // 3. Stream error cleans up temp file and never publishes partial WAV.
    let err_path = tmp_dir.join("errored.wav");
    let runner_e = Arc::new(ScriptedRunner {
        chunks: vec![sine_chunk(512)],
        fail_after: Some(TtsError::Internal("boom".into())),
    });
    let stream_e = MusicStreamHandle::spawn(runner_e, MusicRequestParams::self_check(), CancelToken::new(), None, None).unwrap();
    assert_eq!(
        render_music_stream_to_wav(&stream_e, &err_path, &CancelToken::new(), |_| {}).unwrap_err(),
        VoiceStatus::ErrInternal
    );
    assert!(!err_path.exists());

    // 4. Silent output rejected by health gate.
    let silent_path = tmp_dir.join("silent.wav");
    let runner_s = Arc::new(ScriptedRunner {
        chunks: vec![vec![0.0f32; 1024]],
        fail_after: None,
    });
    let stream_s = MusicStreamHandle::spawn(runner_s, MusicRequestParams::self_check(), CancelToken::new(), None, None).unwrap();
    assert_eq!(
        render_music_stream_to_wav(&stream_s, &silent_path, &CancelToken::new(), |_| {}).unwrap_err(),
        VoiceStatus::ErrInternal
    );
    assert!(!silent_path.exists());

    // 5. Clipped output rejected by health gate.
    let clip_path = tmp_dir.join("clipped.wav");
    let runner_cl = Arc::new(ScriptedRunner {
        chunks: vec![vec![1.0f32; 1024]],
        fail_after: None,
    });
    let stream_cl = MusicStreamHandle::spawn(runner_cl, MusicRequestParams::self_check(), CancelToken::new(), None, None).unwrap();
    assert_eq!(
        render_music_stream_to_wav(&stream_cl, &clip_path, &CancelToken::new(), |_| {}).unwrap_err(),
        VoiceStatus::ErrInternal
    );
    assert!(!clip_path.exists());

    // 6. Empty EOF stream rejected and no temp files left behind.
    let empty_path = tmp_dir.join("empty.wav");
    let runner_em = Arc::new(ScriptedRunner { chunks: vec![], fail_after: None });
    let stream_em = MusicStreamHandle::spawn(runner_em, MusicRequestParams::self_check(), CancelToken::new(), None, None).unwrap();
    assert_eq!(
        render_music_stream_to_wav(&stream_em, &empty_path, &CancelToken::new(), |_| {}).unwrap_err(),
        VoiceStatus::ErrInternal
    );
    assert!(!empty_path.exists());

    // 7. Cancel triggered on the 3rd (post-EOF final) progress callback refuses to publish WAV.
    let late_cancel_path = tmp_dir.join("late_cancel.wav");
    let late_cancel = CancelToken::new();
    let runner_lc = Arc::new(ScriptedRunner {
        chunks: vec![sine_chunk(2_400)],
        fail_after: None,
    });
    let stream_lc = MusicStreamHandle::spawn(runner_lc, MusicRequestParams::self_check(), late_cancel.clone(), None, None).unwrap();
    let lc_calls = AtomicUsize::new(0);
    let saw_done_on_third = AtomicBool::new(false);
    assert_eq!(
        render_music_stream_to_wav(&stream_lc, &late_cancel_path, &late_cancel, |p| {
            if lc_calls.fetch_add(1, Ordering::Relaxed) == 2 {
                assert_eq!(p.stage, crate::music::MUSIC_STAGE_DONE);
                saw_done_on_third.store(true, Ordering::Relaxed);
                late_cancel.cancel();
            }
        })
        .unwrap_err(),
        VoiceStatus::ErrCancelled
    );
    assert_eq!(lc_calls.load(Ordering::Relaxed), 3);
    assert!(
        saw_done_on_third.load(Ordering::Relaxed),
        "expected MUSIC_STAGE_DONE on 3rd (post-EOF) progress callback"
    );
    assert!(!late_cancel_path.exists());

    // 8. Post-EOF, post-sync_all prepare + rename-time commit_if cancellation never publishes or leaves .tmp.
    let commit_cancel_path = tmp_dir.join("commit_cancel.wav");
    let commit_cancel = CancelToken::new();
    let pcm_bytes = vec![0u8; 64 * 4];
    let hdr = voice_dsp::music_dsp::encode_stereo_wav_header(pcm_bytes.len(), 48_000).unwrap();
    let mut temp = voice_dsp::music_dsp::AtomicWavTemp::create(&commit_cancel_path).unwrap();
    let temp_path = temp.temp_path().to_path_buf();
    temp.write_all(&[0u8; 44]).unwrap();
    temp.write_all(&pcm_bytes).unwrap();
    temp.prepare_with_header(&hdr).unwrap();
    commit_cancel.cancel();
    assert!(!temp.commit_if(|| !commit_cancel.is_cancelled()).unwrap());
    assert!(!commit_cancel_path.exists());
    assert!(!temp_path.exists());

    let remaining: Vec<_> = std::fs::read_dir(&tmp_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(remaining, vec!["ok.wav"], "no leftover .tmp files allowed");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn ffi_music_stream_lyric_alignment_json_null_unavailable_and_ready() {
    use std::ffi::CStr;
    use std::sync::Arc;
    use voice_align::lyric_align::{AlignedLyricLine, LyricAlignmentTimeline};
    use voice_contract::CancelToken;
    use crate::ffi::{bellbird_music_stream_lyric_alignment_json, voice_free_string};
    use crate::music::{
        MusicRequestParams, MusicRunner, MusicStreamHandle, MusicStreamHooks,
        MUSIC_FLAG_LYRIC_ALIGNMENT_READY,
    };

    unsafe {
        assert!(bellbird_music_stream_lyric_alignment_json(ptr::null()).is_null());
    }

    struct OptionalAlignRunner(Option<LyricAlignmentTimeline>);
    impl MusicRunner for OptionalAlignRunner {
        fn run_streaming(
            &self,
            _params: &MusicRequestParams,
            _cancel: &CancelToken,
            hooks: &mut MusicStreamHooks<'_>,
        ) -> Result<Option<crate::music::RollingLatentTail>, TtsError> {
            if let (Some(tl), Some(cb)) = (&self.0, hooks.on_lyric_alignment.as_deref_mut()) {
                cb(tl);
            }
            (hooks.on_pcm_f32)(&[0.1f32; 8]);
            Ok(None)
        }
    }

    let mut buf = [0u8; 32];
    let no_align = MusicStreamHandle::spawn(
        Arc::new(OptionalAlignRunner(None)),
        MusicRequestParams::self_check(),
        CancelToken::new(),
        None,
        None,
    )
    .unwrap();
    while no_align.read_pcm_into(&mut buf).unwrap().is_some() {}
    unsafe {
        assert!(bellbird_music_stream_lyric_alignment_json(&no_align).is_null());
    }

    let with_align_cancel = CancelToken::new();
    let with_align = MusicStreamHandle::spawn(
        Arc::new(OptionalAlignRunner(Some(LyricAlignmentTimeline {
            duration_ms: 8_000,
            confidence: 0.92,
            lines: vec![AlignedLyricLine {
                line_index: 0,
                text: "Sky".into(),
                sung: true,
                start_ms: 700,
                end_ms: 2_000,
                words: vec![],
            }],
        }))),
        MusicRequestParams { lyrics: "Sky".into(), ..MusicRequestParams::self_check() },
        with_align_cancel.clone(),
        None,
        None,
    )
    .unwrap();
    while with_align.read_pcm_into(&mut buf).unwrap().is_some() {}
    assert_ne!(with_align.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
    unsafe {
        let raw = bellbird_music_stream_lyric_alignment_json(&with_align);
        assert!(!raw.is_null());
        let text = CStr::from_ptr(raw).to_str().unwrap().to_string();
        voice_free_string(raw);
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["version"], 1);
        assert_eq!(v["source"], "ace_lm");
        assert_eq!(v["lines"][0]["text"], "Sky");
    }
    // Cancelling after READY hides both flag and C-ABI JSON pointer.
    with_align_cancel.cancel();
    assert_eq!(with_align.progress().flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY, 0);
    unsafe {
        assert!(bellbird_music_stream_lyric_alignment_json(&with_align).is_null());
    }
}
