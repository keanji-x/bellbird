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
}
