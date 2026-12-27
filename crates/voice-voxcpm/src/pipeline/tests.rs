use super::anchor::{
    canonical_anchor_text, select_cold_anchor_candidate_attributed,
    select_cold_anchor_candidate_with, ColdAnchorPolicy, ColdAnchorSelection,
    CANONICAL_BUILTIN_ANCHOR_TEXT, COLD_ANCHOR_SEED_OFFSETS, MIN_BUILTIN_ANCHOR_PATCHES,
};
use super::batch::{
    plan_batch_segments, wait_for_batch_start, BatchChannelStream, BatchStreamItem,
    PlannedBatchSegment, MAX_BATCH_SEGMENT_CHARS,
};
use super::custom_voices::{
    create_voice_from_style_impl, load_builtin_anchors_into_cache, load_custom_voices_into_cache,
    AnchorCacheEnv, DesignedVoiceReq, VoiceStoreEnv,
};
use super::resident::{recover_prepared_resident, BuiltinAnchorGate, ResidentRecoveryCtx};
use super::super::voice_cache::{canonicalize_patches_f16, save_vcache};
use super::super::{
    prompt_cache_key, VoxCpmTokenizer, MAX_STYLE_PROMPT_CACHE_ENTRIES, STYLE_PROMPT_KEY_SEP,
};
use super::*;
use voice_models::voice_store::{
    load_all_custom_anchor_metas, load_custom_anchor_wav, save_anchor_wav_atomic,
    save_builtin_anchor_wav_atomic,
};
use voice_models::BatchPcmStream;

#[test]
fn cancelling_before_first_read_releases_worker_with_stream_alive() {
    let cancel = CancelToken::new();
    let worker_cancel = cancel.clone();
    let (start, wait) = mpsc::channel();
    let (tx, rx) = mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        assert!(!wait_for_batch_start(&wait, &worker_cancel));
        drop(tx);
    });
    let mut stream = BatchChannelStream::new(rx, cancel.clone(), worker);
    stream.start = Some(start);

    let output = stream.rx.as_ref().unwrap();
    assert!(matches!(
        output.recv_timeout(std::time::Duration::from_millis(50)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    cancel.cancel();
    assert!(matches!(
        output.recv_timeout(std::time::Duration::from_secs(2)),
        Err(mpsc::RecvTimeoutError::Disconnected)
    ));
    stream.worker.take().unwrap().join().unwrap();
    assert!(matches!(
        stream.read_pcm_into(&mut [0; 2]),
        Err(TtsError::Cancelled)
    ));
}

#[test]
fn dropping_before_first_read_releases_waiting_worker() {
    let (start, wait) = mpsc::channel();
    let (tx, rx) = mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        assert!(wait.recv().is_err());
        drop(tx);
    });
    let mut stream = BatchChannelStream::new(rx, CancelToken::new(), worker);
    stream.start = Some(start);
    drop(stream);
}

#[test]
fn batch_channel_stream_propagates_cancel_error_and_panic() {
    // 1. External CancelToken -> MUST return Err(TtsError::Cancelled), never Ok(is_final=true).
    {
        let cancel = CancelToken::new();
        let (_tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
        let worker = std::thread::spawn(|| {});
        let mut stream = BatchChannelStream::new(rx, cancel.clone(), worker);
        cancel.cancel();
        let mut buf = [0u8; 64];
        assert_eq!(stream.read_pcm_into(&mut buf), Err(TtsError::Cancelled));
    }

    // 2. Worker sending BatchStreamItem::Error(Cancelled) -> MUST return Err(Cancelled).
    {
        let cancel = CancelToken::new();
        let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
        let worker = std::thread::spawn(move || {
            let _ = tx.send(BatchStreamItem::Error(TtsError::Cancelled));
        });
        let mut stream = BatchChannelStream::new(rx, cancel, worker);
        let mut buf = [0u8; 64];
        assert_eq!(stream.read_pcm_into(&mut buf), Err(TtsError::Cancelled));
    }

    // 3. Worker error -> propagates Err(Internal).
    {
        let cancel = CancelToken::new();
        let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
        let worker = std::thread::spawn(move || {
            let _ = tx.send(BatchStreamItem::Error(TtsError::Internal(
                "decoder failed".into(),
            )));
        });
        let mut stream = BatchChannelStream::new(rx, cancel, worker);
        let mut buf = [0u8; 64];
        assert!(matches!(
            stream.read_pcm_into(&mut buf),
            Err(TtsError::Internal(msg)) if msg.contains("decoder failed")
        ));
    }

    // 4. Unexpected worker panic/disconnect without Done -> MUST return Err(Internal), never Ok(is_final=true).
    {
        let cancel = CancelToken::new();
        let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
        let worker = std::thread::spawn(move || {
            let _tx = tx;
            panic!("simulated batch worker panic");
        });
        let mut stream = BatchChannelStream::new(rx, cancel, worker);
        let mut buf = [0u8; 64];
        assert!(matches!(
            stream.read_pcm_into(&mut buf),
            Err(TtsError::Internal(msg)) if msg.contains("exited unexpectedly")
        ));
    }

    // 5. Drop unblocks a worker stuck on a full SyncSender without deadlocking.
    {
        let cancel = CancelToken::new();
        let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(1);
        tx.send(BatchStreamItem::Pcm {
            sentence_idx: 0,
            bytes: vec![1, 2, 3, 4],
            sentence_done: false,
        })
        .unwrap();
        let worker = std::thread::spawn(move || {
            // Blocks until receiver is dropped in BatchChannelStream::drop!
            let _ = tx.send(BatchStreamItem::Pcm {
                sentence_idx: 0,
                bytes: vec![5, 6, 7, 8],
                sentence_done: true,
            });
        });
        let stream = BatchChannelStream::new(rx, cancel, worker);
        drop(stream);
    }
}

#[test]
fn empty_prompt_tokens_guard_catches_audio_start_only_tokens() {
    // encode_tts_prompt("") still appends VOXCPM15_AUDIO_START_TOKEN (101) with text_len=0.
    assert!(super::super::is_empty_prompt_tokens(&[101], 0));
    assert!(super::super::is_empty_prompt_tokens(&[], 0));
    assert!(!super::super::is_empty_prompt_tokens(&[42, 101], 1));
}

#[test]
fn plan_batch_segments_skips_empty_punctuation_and_splits_oversized() {
    let oversized = "甲".repeat(250);
    let inputs = vec![
        "你好世界。".to_string(),
        "...".to_string(),
        "！？   ".to_string(),
        "".to_string(),
        oversized,
        "再见。".to_string(),
    ];
    let plan = plan_batch_segments(&inputs);

    // Indices 1, 2, 3 (punctuation/empty) must produce ZERO segments (no gibberish).
    assert!(plan.segments.iter().all(|s| !matches!(s.owner_idx, 1..=3)));
    assert_eq!(plan.segments[0].owner_idx, 0);
    assert!(plan.segments[0].is_last_for_owner);

    // Oversized index 4 must be split into multiple bounded segments, with only the last marked final.
    let owner4: Vec<&PlannedBatchSegment> =
        plan.segments.iter().filter(|s| s.owner_idx == 4).collect();
    assert!(owner4.len() >= 3);
    assert!(owner4
        .iter()
        .all(|s| s.text.chars().count() <= MAX_BATCH_SEGMENT_CHARS));
    for (i, seg) in owner4.iter().enumerate() {
        assert_eq!(seg.is_last_for_owner, i + 1 == owner4.len());
    }

    let last = plan.segments.last().unwrap();
    assert_eq!(last.owner_idx, 5);
    assert!(last.is_last_for_owner);
}

fn tiny_shared_cache() -> VoxCpmSharedCache {
    let json = r#"{
        "added_tokens": [{"id": 0, "content": "<unk>", "special": true}],
        "model": {"type": "BPE", "unk_token": "<unk>", "vocab": {"<unk>": 0, "a": 1}, "merges": []}
    }"#;
    let tok = VoxCpmTokenizer::from_json_bytes(json.as_bytes()).expect("parse tiny tokenizer");
    VoxCpmSharedCache::with_tokenizer(tok)
}

#[test]
fn custom_voice_snapshot_rejects_missing_prompt_and_disallows_ghost_publish() {
    let shared = tiny_shared_cache();
    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
    }];
    let custom_id = "custom_0123456789abcdef";
    assert!(is_valid_custom_voice_id(custom_id));
    let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
        schema_version: ANCHOR_SCHEMA_VERSION,
        origin: Default::default(),
        voice_id: custom_id.into(),
        display_name: "Test Custom".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
        created_at_ms: 1,
        transcript: None,
    }]);

    // 1. Built-in voice on cold start is allowed with None prompt and may publish cold-start lock.
    let (builtin_key, builtin_snap) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .expect("built-in voice should resolve");
    assert_eq!(builtin_key, "voxcpm_default");
    assert!(builtin_snap.is_none());
    let candidate = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.25f32; 8]],
        cached_feat_embeds: None,
    };
    assert!(shared
        .publish_prompt("voxcpm_default", candidate.clone())
        .is_some());
    assert!(shared.get_prompt("voxcpm_default").is_some());

    // 2. Custom voice listed in metadata but missing its enrolled prompt MUST fail with UnknownVoice
    //    rather than synthesizing a random speaker!
    let missing_err = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        custom_id,
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .expect_err("custom voice without prompt must fail");
    assert!(matches!(missing_err, TtsError::UnknownVoice(ref id) if id == custom_id));

    // 3. Cold-start publish_prompt MUST refuse custom voice IDs (both direct and style-scoped)
    //    so concurrent deletion cannot resurrect an orphaned ghost prompt.
    assert!(shared.publish_prompt(custom_id, candidate.clone()).is_none());
    let forged_style_key = format!("{custom_id}{STYLE_PROMPT_KEY_SEP}fast");
    assert!(shared
        .publish_prompt(&forged_style_key, candidate.clone())
        .is_none());
    assert!(shared.get_prompt(custom_id).is_none());
    assert!(shared.get_prompt(&forged_style_key).is_none());

    // 4. Enrolled custom voice snapshots its prompt synchronously; deleting it afterwards
    //    keeps the in-flight snapshot intact and never leaks a ghost prompt back into cache.
    shared.set_prompt(custom_id, candidate.clone());
    let (custom_key, custom_opt) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        custom_id,
        VoiceAnchorMode::LockedVoice,
        Some("语速很快"),
    )
    .expect("enrolled custom voice should snapshot");
    assert_eq!(custom_key, custom_id);
    let (custom_ver, custom_snap) = custom_opt.expect("custom voice prompt must be Some");
    assert_eq!(custom_snap.prompt_patches, candidate.prompt_patches);

    // Simulate concurrent delete_custom_voice:
    custom_voices.write().unwrap().clear();
    shared.remove_prompt(custom_id);
    // Any subsequent request fails with UnknownVoice, and update/publish cannot resurrect it.
    assert!(matches!(
        snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            custom_id,
            VoiceAnchorMode::LockedVoice,
            None,
        ),
        Err(TtsError::UnknownVoice(_))
    ));
    assert!(!shared.set_prompt_embeds_if_present(custom_id, custom_ver, vec![1.0; 4]));
    assert!(shared.publish_prompt(custom_id, candidate).is_none());
    assert!(shared.get_prompt(custom_id).is_none());
}

#[test]
fn replacing_same_id_custom_voice_rejects_stale_prompt_embeds() {
    let shared = tiny_shared_cache();
    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
    }];
    let custom_id = "custom_abcdef0123456789";
    let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
        schema_version: ANCHOR_SCHEMA_VERSION,
        origin: Default::default(),
        voice_id: custom_id.into(),
        display_name: "Voice A".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
        created_at_ms: 1,
        transcript: None,
    }]);

    let prompt_v1 = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.1f32; 8]],
        cached_feat_embeds: None,
    };
    shared.set_prompt(custom_id, prompt_v1.clone());
    let (_, snap_opt1) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        custom_id,
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .expect("v1 should snapshot");
    let (ver1, snap1) = snap_opt1.expect("v1 prompt present");
    assert_eq!(snap1.prompt_patches, prompt_v1.prompt_patches);

    // Simulate reloading another voice directory containing a different voice under the same ID.
    let prompt_v2 = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.9f32; 8]],
        cached_feat_embeds: None,
    };
    shared.set_prompt(custom_id, prompt_v2.clone());

    // Stale in-flight embeddings from v1 MUST be rejected and MUST NOT poison v2!
    assert!(!shared.set_prompt_embeds_if_present(custom_id, ver1, vec![1.0f32; 4]));
    let after_stale = shared
        .get_prompt(custom_id)
        .expect("v2 prompt must still be present");
    assert_eq!(after_stale.prompt_patches, prompt_v2.prompt_patches);
    assert!(after_stale.cached_feat_embeds.is_none());

    // Fresh embeddings matching v2's version MUST be accepted.
    let (_, snap_opt2) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        custom_id,
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .expect("v2 should snapshot");
    let (ver2, snap2) = snap_opt2.expect("v2 prompt present");
    assert!(ver2 > ver1);
    shared.store_health(custom_id, ver1, (-90., 128, false));
    assert_eq!(shared.health(custom_id, ver2), None);
    shared.store_health(custom_id, ver2, (-19., 0, true));
    assert_eq!(shared.health(custom_id, ver2), Some((-19., 0, true)));
    assert_eq!(snap2.prompt_patches, prompt_v2.prompt_patches);
    assert!(shared.set_prompt_embeds_if_present(custom_id, ver2, vec![2.0f32; 4]));
    let after_fresh = shared
        .get_prompt(custom_id)
        .expect("v2 prompt must still be present");
    assert_eq!(after_fresh.cached_feat_embeds, Some(vec![2.0f32; 4]));
}

#[test]
fn cold_start_voice_design_encodes_control_without_inflating_target_text_len() {
    let json = r#"{
        "added_tokens": [{"id": 0, "content": "<unk>", "special": true}],
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "vocab": {
                "<unk>": 0,
                "▁": 2,
                "(": 3,
                ")": 4,
                "甜": 5,
                "美": 6,
                "你": 7,
                "好": 8,
                "▁(": 9,
                "▁你": 10
            },
            "merges": ["▁ (", "▁ 你"]
        }
    }"#;
    let tok = VoxCpmTokenizer::from_json_bytes(json.as_bytes()).expect("parse tokenizer");

    let control_tokens = tok.encode_control_tag("甜美");
    assert!(!control_tokens.is_empty());
    let (after_tokens, after_text_len) = tok.encode_tts_prompt_after_control("你好");
    assert_eq!(after_text_len, 2);
    assert_eq!(
        after_tokens.last().copied(),
        Some(super::super::VOXCPM15_AUDIO_START_TOKEN)
    );

    // VoxCPM2 cold start injects `[control_tokens..., target_tokens...]` while keeping
    // `target_text_len` equal to the spoken text length only.
    let (v2_tokens, v2_text_len) =
        super::super::encode_cold_start_prompt_tokens(&tok, "你好", Some("甜美"));
    assert_eq!(v2_text_len, after_text_len);
    assert_eq!(v2_tokens.len(), control_tokens.len() + after_tokens.len());
    assert_eq!(&v2_tokens[..control_tokens.len()], &control_tokens[..]);
    assert_eq!(&v2_tokens[control_tokens.len()..], &after_tokens[..]);

    let plain = tok.encode_tts_prompt("你好");

    // Empty sentence with non-empty style_control still yields `target_text_len == 0`
    // so `is_empty_prompt_tokens` rejects it cleanly.
    let (empty_tokens, empty_len) =
        super::super::encode_cold_start_prompt_tokens(&tok, "", Some("甜美"));
    assert_eq!(empty_len, 0);
    assert!(super::super::is_empty_prompt_tokens(&empty_tokens, empty_len));

    // Punctuation-only control sanitizes to empty and falls back to plain prompt.
    let blank_ctrl =
        super::super::encode_cold_start_prompt_tokens(&tok, "你好", Some(" () "));
    assert_eq!(blank_ctrl, plain);
}

#[test]
fn preview_audio_and_prompt_evict_atomically_and_remove_by_version() {
    let shared = tiny_shared_cache();
    let keys: Vec<String> = ["温柔", "低沉", "清脆", "温暖", "明亮"]
        .iter()
        .map(|s| prompt_cache_key("voxcpm_default", false, Some(s)))
        .collect();
    let prompt = VoxCpmVoicePrompt {
        origin: AnchorOrigin::Designed,
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.5]],
        cached_feat_embeds: Some(vec![0.25]),
    };
    shared
        .publish_anchor(&keys[0], prompt.clone(), Some((vec![7], true)))
        .unwrap();
    shared
        .publish_anchor(&keys[0], prompt.clone(), Some((vec![9], false)))
        .unwrap();
    let (ver0, saved, pcm, stopped) = shared.cached_design(&keys[0]).unwrap();
    assert_eq!(saved.prompt_patches, prompt.prompt_patches);
    assert_eq!(pcm, [7]);
    assert!(stopped);
    assert!(shared.cached_design("voxcpm_default").is_none());

    // Publishing more than MAX_DESIGN_AUDIO_CACHE_ENTRIES (4) evicts the oldest entry
    // atomically (both latent prompt and PCM) so replay never observes a latent-only orphan.
    for (idx, k) in keys.iter().enumerate().skip(1) {
        shared
            .publish_anchor(k, prompt.clone(), Some((vec![idx as i16], true)))
            .unwrap();
    }
    assert!(shared.cached_design(&keys[0]).is_none());
    assert!(shared.get_prompt(&keys[0]).is_none());
    for k in &keys[1..] {
        assert!(shared.cached_design(k).is_some());
    }

    // Version-checked removal ignores stale versions and removes matching entries cleanly.
    let (ver1, _, _, _) = shared.cached_design(&keys[1]).unwrap();
    assert!(!shared.remove_design_if_version(&keys[1], ver0));
    assert!(shared.cached_design(&keys[1]).is_some());
    assert!(shared.remove_design_if_version(&keys[1], ver1));
    assert!(shared.cached_design(&keys[1]).is_none());
    assert!(shared.get_prompt(&keys[1]).is_none());

    shared.set_prompt(&keys[2], prompt);
    assert!(shared.cached_design(&keys[2]).is_none());
}

#[test]
fn cold_anchor_policy_retries_decode_and_encoder_rejection_and_rejects_unhealthy_design() {
    let cancel = CancelToken::new();
    let pd = 8usize;
    let valid_patches = || vec![vec![0.25f32; pd]; MIN_BUILTIN_ANCHOR_PATCHES];
    let reencoded_patches = || vec![vec![0.5f32; pd]; MIN_BUILTIN_ANCHOR_PATCHES];
    let sr = 48_000.0f32;
    let healthy_wave: Vec<f32> = (0..4800)
        .map(|i| {
            (0.12 * std::f32::consts::SQRT_2)
                * (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / sr).sin()
        })
        .collect();
    let whisper_wave: Vec<f32> = (0..4800)
        .map(|i| 0.008 * (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / sr).sin())
        .collect();

    // 1. RequireHealthy retries after decode failure instead of faking is_healthy=true.
    let mut gen_calls = 0usize;
    let mut decode_calls = 0usize;
    let req_spec = ColdAnchorSelection {
        pd,
        base_seed: 42,
        policy: ColdAnchorPolicy::RequireHealthy,
        use_encoder: true,
    };
    let chosen = select_cold_anchor_candidate_with(
        &req_spec,
        &cancel,
        |_| {
            gen_calls += 1;
            Ok((valid_patches(), MIN_BUILTIN_ANCHOR_PATCHES, true))
        },
        |_| {
            decode_calls += 1;
            if decode_calls == 1 {
                Err(TtsError::Internal("synthetic decode error".into()))
            } else {
                Ok(healthy_wave.clone())
            }
        },
        |_| Ok(Some(reencoded_patches())),
    )
    .expect("second seed should recover after decode failure");
    assert_eq!(gen_calls, 2);
    assert_eq!(decode_calls, 2);
    assert!(chosen.health.is_healthy);
    assert!(chosen.encoder_normalized);
    assert!(chosen.pcm.is_some());

    // 2. RequireHealthy retries when waveform passes health but encoder verification rejects
    //    (e.g. insufficient voiced duration after VAD trimming).
    let mut enc_attempts = 0usize;
    let recovered = select_cold_anchor_candidate_with(
        &req_spec,
        &cancel,
        |_| Ok((valid_patches(), MIN_BUILTIN_ANCHOR_PATCHES, true)),
        |_| Ok(healthy_wave.clone()),
        |_| {
            enc_attempts += 1;
            if enc_attempts == 1 {
                Ok(None)
            } else {
                Ok(Some(reencoded_patches()))
            }
        },
    )
    .expect("second seed should recover after encoder rejection");
    assert_eq!(enc_attempts, 2);
    assert!(recovered.encoder_normalized);

    // 3. RequireHealthy rejects when all seeds decode to unhealthy audio.
    let mut unhealthy_attempts = 0usize;
    let err = select_cold_anchor_candidate_with(
        &req_spec,
        &cancel,
        |_| {
            unhealthy_attempts += 1;
            Ok((valid_patches(), MIN_BUILTIN_ANCHOR_PATCHES, true))
        },
        |_| Ok(whisper_wave.clone()),
        |_| Ok(Some(reencoded_patches())),
    )
    .err()
    .expect("unhealthy voice design must be rejected");
    assert_eq!(unhealthy_attempts, COLD_ANCHOR_SEED_OFFSETS.len());
    assert!(matches!(err, TtsError::Internal(_)));

    // 4. RequireHealthy rejects when all seeds fail decode (never leaks unverified anchor).
    let decode_err = select_cold_anchor_candidate_with(
        &ColdAnchorSelection {
            use_encoder: false,
            pd: req_spec.pd,
            base_seed: req_spec.base_seed,
            policy: req_spec.policy,
        },
        &cancel,
        |_| Ok((valid_patches(), MIN_BUILTIN_ANCHOR_PATCHES, true)),
        |_| Err(TtsError::Internal("decode failed".into())),
        |_| Ok(None),
    )
    .err()
    .expect("decode failure across all seeds must fail under RequireHealthy");
    assert!(matches!(decode_err, TtsError::Internal(_)));

    // 5. FailOpen preserves built-in fallback when decode fails on first attempt.
    let fail_open = select_cold_anchor_candidate_with(
        &ColdAnchorSelection {
            pd,
            base_seed: 42,
            policy: ColdAnchorPolicy::FailOpen,
            use_encoder: true,
        },
        &cancel,
        |_| Ok((valid_patches(), MIN_BUILTIN_ANCHOR_PATCHES, true)),
        |_| Err(TtsError::Internal("decode failed".into())),
        |_| Ok(None),
    )
    .expect("FailOpen keeps fallback patches on decode error");
    assert!(fail_open.pcm.is_none());
    assert!(!fail_open.encoder_normalized);

    // 6. Fault attribution: decoder errors or silent/unhealthy PCM under valid non-zero NPU
    //    latents MUST NOT be attributed to NPU; only AR/latent failures blame NPU.
    let req_no_enc = ColdAnchorSelection {
        pd,
        base_seed: 42,
        policy: ColdAnchorPolicy::RequireHealthy,
        use_encoder: false,
    };
    let ok_p = || Ok((valid_patches(), MIN_BUILTIN_ANCHOR_PATCHES, true));
    let zero_p = || Ok((vec![vec![0.0; pd]; MIN_BUILTIN_ANCHOR_PATCHES], MIN_BUILTIN_ANCHOR_PATCHES, true));
    let nan_p = || Ok((vec![vec![f32::NAN; pd]; MIN_BUILTIN_ANCHOR_PATCHES], MIN_BUILTIN_ANCHOR_PATCHES, true));
    type GenRes = Result<(Vec<Vec<f32>>, usize, bool), TtsError>;
    let attr = |g: &dyn Fn() -> GenRes, d: &dyn Fn() -> Result<Vec<f32>, TtsError>| {
        select_cold_anchor_candidate_attributed(&req_no_enc, &cancel, |_| g(), |_| d(), |_| Ok(None))
            .err().expect("expected cold anchor error").is_npu_fault
    };
    assert!(!attr(&ok_p, &|| Err(TtsError::Internal("AudioVAE decode failed".into()))));
    assert!(!attr(&ok_p, &|| Ok(vec![0.0; 24_000])));
    assert!(attr(&zero_p, &|| Ok(vec![0.0; 24_000])));
    assert!(attr(&|| Err(TtsError::Internal("HTP AR fault".into())), &|| Ok(healthy_wave.clone())));
    assert!(attr(&nan_p, &|| Ok(healthy_wave.clone())));
}

#[test]
fn style_prompt_cache_keys_isolate_text_only_roles_and_evict_bounded() {
    let shared = tiny_shared_cache();
    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
    }];
    let custom_id = "custom_0011223344556677";
    let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
        schema_version: ANCHOR_SCHEMA_VERSION,
        origin: Default::default(),
        voice_id: custom_id.into(),
        display_name: "Cloned".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
        created_at_ms: 1,
        transcript: None,
    }]);

    let make_prompt = |val: f32| VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![val; 8]],
        cached_feat_embeds: None,
    };

    // Enroll custom voice and publish base neutral voice anchor.
    shared.set_prompt(custom_id, make_prompt(9.0));
    shared
        .publish_prompt("voxcpm_default", make_prompt(0.5))
        .expect("base voice publish");

    // Under normal LockedVoice mode, built-in presets with non-empty control prompts MUST
    // keep `"voxcpm_default"` and reuse the locked base anchor (never drawing a random speaker).
    for preset in [
        "语速偏快，自然流畅",
        "语速很快，紧凑利落",
        "沉稳克制，语调低沉舒缓",
        "温柔舒缓，娓娓道来",
    ] {
        let (locked_key, locked_snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            VoiceAnchorMode::LockedVoice,
            Some(preset),
        )
        .unwrap();
        assert_eq!(locked_key, "voxcpm_default");
        assert_eq!(
            locked_snap.expect("must hit locked base anchor").1.prompt_patches[0][0],
            0.5
        );
    }

    // Under explicit VoiceDesignPreview mode, two distinct text-only Voice Design styles get
    // distinct keys and never collide with each other or pollute `"voxcpm_default"`.
    let (girl_key, girl_snap) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::VoiceDesignPreview,
        Some("年轻甜美少女，嗓音清脆软萌"),
    )
    .unwrap();
    let (uncle_key, uncle_snap) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::VoiceDesignPreview,
        Some("沉稳中年男声，低沉磁性"),
    )
    .unwrap();
    assert_ne!(girl_key, "voxcpm_default");
    assert_ne!(uncle_key, "voxcpm_default");
    assert_ne!(girl_key, uncle_key);
    assert!(girl_snap.is_none());
    assert!(uncle_snap.is_none());

    shared
        .publish_prompt(&girl_key, make_prompt(1.0))
        .expect("publish girl");
    shared
        .publish_prompt(&uncle_key, make_prompt(2.0))
        .expect("publish uncle");

    assert_eq!(
        shared.get_prompt("voxcpm_default").unwrap().prompt_patches[0][0],
        0.5
    );
    assert_eq!(
        shared.get_prompt(&girl_key).unwrap().prompt_patches[0][0],
        1.0
    );
    assert_eq!(
        shared.get_prompt(&uncle_key).unwrap().prompt_patches[0][0],
        2.0
    );

    // Custom voice ignores explicit style_control for cache key derivation.
    assert_eq!(
        prompt_cache_key(custom_id, true, Some("年轻甜美少女")),
        custom_id
    );

    // Publish more than MAX_STYLE_PROMPT_CACHE_ENTRIES dynamic style keys; oldest style keys
    // are evicted, while newest stay and base + custom prompts are NEVER evicted.
    let mut keys = vec![girl_key.clone(), uncle_key.clone()];
    let extra = MAX_STYLE_PROMPT_CACHE_ENTRIES + 3;
    for i in 0..extra {
        let k = prompt_cache_key("voxcpm_default", false, Some(&format!("风格样本{i}")));
        shared
            .publish_prompt(&k, make_prompt(100.0 + i as f32))
            .expect("publish dynamic style");
        keys.push(k);
    }

    // Total inserted = 2 + (16 + 3) = 21 -> oldest 5 style keys must be evicted.
    let evicted = keys.len() - MAX_STYLE_PROMPT_CACHE_ENTRIES;
    for k in &keys[..evicted] {
        assert!(
            shared.get_prompt(k).is_none(),
            "expected oldest style key {k} to be evicted"
        );
    }
    for k in &keys[evicted..] {
        assert!(
            shared.get_prompt(k).is_some(),
            "expected recent style key {k} to remain cached"
        );
    }
    // Base built-in voice and custom voice MUST still be intact!
    assert_eq!(
        shared.get_prompt("voxcpm_default").unwrap().prompt_patches[0][0],
        0.5
    );
    assert_eq!(
        shared.get_prompt(custom_id).unwrap().prompt_patches[0][0],
        9.0
    );
}

#[test]
fn prefill_bounds_guard_htp_and_cpu_max_seq_without_control_cap_inflation() {
    let cfg = VoxCpmGenerateConfig {
        min_len: 2,
        max_len: 2000,
        retry_badcase_ratio_threshold: 8.5,
        ..Default::default()
    };

    // Short spoken sentence (target_text_len=4) with 24 control tokens (prefill_len=29):
    // cap is computed strictly from target_text_len=4 => (4 * 8.5 + 10) = 44, NOT 29 * 8.5 + 10.
    let max_len_no_ctrl =
        super::super::compute_prefill_effective_max_len(5, 4, &cfg, 2048, Some(256)).unwrap();
    let max_len_with_ctrl =
        super::super::compute_prefill_effective_max_len(29, 4, &cfg, 2048, Some(256)).unwrap();
    assert_eq!(max_len_no_ctrl, 44);
    assert_eq!(max_len_with_ctrl, 44);

    // HTP static KV boundary: `prefill_len + 1 < max_seq` (254 + 1 < 256 OK; 255 + 1 >= 256 Err).
    let edge_ok =
        super::super::compute_prefill_effective_max_len(254, 4, &cfg, 2048, Some(256)).unwrap();
    assert_eq!(edge_ok, 2);
    let edge_err =
        super::super::compute_prefill_effective_max_len(255, 4, &cfg, 2048, Some(256))
            .expect_err("prefill_len=255 must fail when HTP max_seq=256");
    assert!(matches!(edge_err, TtsError::InvalidArgument(_)));

    // CPU RoPE boundary: `prefill_len + 1 < rope_max_seq`.
    let cpu_ok =
        super::super::compute_prefill_effective_max_len(126, 4, &cfg, 128, None).unwrap();
    assert_eq!(cpu_ok, 2);
    let cpu_err = super::super::compute_prefill_effective_max_len(127, 4, &cfg, 128, None)
        .expect_err("prefill_len=127 must fail when rope_max_seq=128");
    assert!(matches!(cpu_err, TtsError::InvalidArgument(_)));
}

#[test]
fn effective_pause_scale_rate_detects_fast_and_brisk_controls_and_honors_speech_rate() {
    // Explicit speech_rate away from 1.0 (both slow 0.8x and fast 1.5x/2.0x) is NEVER overridden.
    assert!((effective_pause_scale_rate(0.8, Some("语速很快，紧凑利落")) - 0.8).abs() < 1e-6);
    assert!((effective_pause_scale_rate(0.8, Some("fast")) - 0.8).abs() < 1e-6);
    assert!((effective_pause_scale_rate(2.0, None) - 2.0).abs() < 1e-6);
    assert!((effective_pause_scale_rate(1.5, Some("温柔舒缓")) - 1.5).abs() < 1e-6);

    // VoxCPM2 native 1.0x fast-pace control cues tighten inter-sentence pauses.
    assert!(
        (effective_pause_scale_rate(1.0, Some("语速很快，紧凑利落")) - 1.30).abs() < 1e-6
    );
    assert!((effective_pause_scale_rate(1.0, Some("fast_crisp")) - 1.30).abs() < 1e-6);
    assert!((effective_pause_scale_rate(1.0, Some("fast pace")) - 1.30).abs() < 1e-6);

    // Mild/brisk cues take precedence over substring matches (e.g. `"slightly faster"` -> 1.15).
    assert!((effective_pause_scale_rate(1.0, Some("slightly faster")) - 1.15).abs() < 1e-6);
    assert!(
        (effective_pause_scale_rate(1.0, Some("语速偏快，自然流畅")) - 1.15).abs() < 1e-6
    );
    assert!((effective_pause_scale_rate(1.0, Some("brisk pace")) - 1.15).abs() < 1e-6);

    // Negation, slow cues, and non-word substrings (`breakfast`/`steadfast`) keep 1.0x pauses.
    for no_boost in [
        "语速不快，自然清晰",
        "不要快，慢慢讲",
        "不要加快",
        "别加快语速",
        "别太快",
        "不太快，平稳读",
        "不急不躁",
        "语速慢一些",
        "温柔舒缓，娓娓道来",
        "not fast, steady",
        "not too fast",
        "don't speak fast",
        "never rush",
        "no fast pace",
        "without fast reading",
        "slow and warm",
        "breakfast narration",
        "steadfast voice",
    ] {
        assert!(
            (effective_pause_scale_rate(1.0, Some(no_boost)) - 1.0).abs() < 1e-6,
            "prompt `{no_boost}` should NOT boost pause rate"
        );
    }

    // Neutral prompts keep 1.0x unscaled pauses.
    assert!((effective_pause_scale_rate(1.0, None) - 1.0).abs() < 1e-6);

    // End-to-end pause scaling with fast-pace control tightens 180 ms below 140 ms.
    let fast_rate = effective_pause_scale_rate(1.0, Some("语速很快，紧凑利落"));
    let fast_pause = voice_dsp::scale_pause_ms(180, fast_rate);
    assert!((100..140).contains(&fast_pause), "fast_pause={fast_pause}");
}

#[test]
fn batch4_voice_snapshot_supports_custom_voices_concurrent_delete_and_same_id_reload() {
    let shared = tiny_shared_cache();
    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
    }];
    let custom_id = "custom_fedcba9876543210";
    let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
        schema_version: ANCHOR_SCHEMA_VERSION,
        origin: Default::default(),
        voice_id: custom_id.into(),
        display_name: "Batch Custom".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
        created_at_ms: 1,
        transcript: None,
    }]);

    // 1. Registered custom voice with enrolled prompt succeeds under B=4 snapshot helper
    //    and ignores control prompt for its cache key (never uses style-scoped key).
    let prompt_v1 = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.42f32; 8]],
        cached_feat_embeds: None,
    };
    shared.set_prompt(custom_id, prompt_v1.clone());
    let (key_b4, snap_b4) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        custom_id,
        VoiceAnchorMode::LockedVoice,
        Some("语速很快，紧凑利落"),
    )
    .expect("enrolled custom voice must resolve for batch4");
    assert_eq!(key_b4, custom_id);
    let (ver1, pr1) = snap_b4.expect("enrolled custom voice must have Some prompt");
    assert_eq!(pr1.prompt_patches, prompt_v1.prompt_patches);

    // 2. Same-ID reload bumps version so stale lazy LocEnc writeback from B=4 worker is rejected.
    let prompt_v2 = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.84f32; 8]],
        cached_feat_embeds: None,
    };
    shared.set_prompt(custom_id, prompt_v2.clone());
    assert!(!shared.set_prompt_embeds_if_present(&key_b4, ver1, vec![1.0f32; 4]));
    assert!(shared.get_prompt(custom_id).unwrap().cached_feat_embeds.is_none());

    // 3. Concurrent delete removes custom voice -> subsequent B=4 snapshot returns UnknownVoice
    //    and cold-start publish_prompt refuses resurrection.
    custom_voices.write().unwrap().clear();
    shared.remove_prompt(custom_id);
    assert!(matches!(
        snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            custom_id,
            VoiceAnchorMode::LockedVoice,
            Some("语速很快"),
        ),
        Err(TtsError::UnknownVoice(ref id)) if id == custom_id
    ));
    assert!(shared.publish_prompt(custom_id, prompt_v2).is_none());

    // 4. Built-in voice under normal B=4 LockedVoice ALWAYS keys by `"voxcpm_default"` even
    //    when modulated by a delivery style control prompt.
    let (b4_builtin_key, b4_builtin_snap) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::LockedVoice,
        Some("沉稳中年男声"),
    )
    .expect("styled built-in voice resolves");
    assert_eq!(b4_builtin_key, "voxcpm_default");
    assert!(b4_builtin_snap.is_none());
    shared
        .publish_prompt(&b4_builtin_key, prompt_v1)
        .expect("base key publish");
    assert!(shared.get_prompt("voxcpm_default").is_some());
}

#[test]
fn load_builtin_anchors_populates_shared_cache_without_polluting_custom_voices() {
    let dir = std::env::temp_dir().join(format!(
        "bellbird_pipeline_anchor_test_{}_{}",
        std::process::id(),
        now_epoch_ms()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let cache_dir = dir.join("cache");
    let model_fp = [0x42u8; 16];

    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "VoxCPM2 默认音色 (48kHz)".into(),
        language_tag: "zh-CN".into(),
        preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
    }];
    let mut patches: Vec<Vec<f32>> = (0..10)
        .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.005).sin()).collect())
        .collect();
    canonicalize_patches_f16(&mut patches);
    let pcm_48k: Vec<i16> = (0..48_000)
        .map(|i| ((i as f32 * 0.03).sin() * 10000.0) as i16)
        .collect();

    let builtin_anchor = VoiceAnchor {
        meta: StoredVoiceMeta {
            schema_version: ANCHOR_SCHEMA_VERSION,
            origin: AnchorOrigin::Bundled,
            voice_id: "voxcpm_default".into(),
            display_name: "VoxCPM2 默认音色 (48kHz)".into(),
            language_tag: "zh-CN".into(),
            preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
            created_at_ms: 1_700_000_000_123,
            transcript: None,
        },
        sample_rate: 48_000,
        pcm_i16: pcm_48k.clone(),
    };
    save_builtin_anchor_wav_atomic(&dir, &builtin_anchor).expect("persist built-in WAV");
    save_vcache(
        &cache_dir,
        &model_fp,
        &builtin_anchor.content_digest(),
        4,
        64,
        super::custom_voices::should_denoise_anchor_origin(builtin_anchor.meta.origin),
        &patches,
    );

    let custom_id = "custom_test_voice_01";
    let custom_anchor = VoiceAnchor {
        meta: StoredVoiceMeta {
            schema_version: ANCHOR_SCHEMA_VERSION,
            origin: AnchorOrigin::Cloned,
            voice_id: custom_id.into(),
            display_name: "测试克隆".into(),
            language_tag: "zh-CN".into(),
            preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
            created_at_ms: 1_700_000_000_456,
            transcript: None,
        },
        sample_rate: 48_000,
        pcm_i16: pcm_48k,
    };
    save_anchor_wav_atomic(&dir, &custom_anchor).expect("persist custom WAV");

    let shared = tiny_shared_cache();
    let cache_env = AnchorCacheEnv {
        cache_dir: &cache_dir,
        model_fp: &model_fp,
        builtin_voices: &builtin,
        shared: &shared,
        patch_size: 4,
        feat_dim: 64,
    };
    let loaded = load_builtin_anchors_into_cache(&dir, &cache_env);
    assert_eq!(loaded, 1);

    let custom_voices = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
    let (key1, snap_opt1) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .expect("built-in snapshot must succeed");
    assert_eq!(key1, "voxcpm_default");
    let (ver1, snap1) = snap_opt1.expect("warm L2 built-in anchor loaded");
    assert!(snap1.prompt_text.is_empty());
    assert_eq!(snap1.prompt_patches, patches);

    // Idempotent reload preserves pre-encoded embeds without bumping version.
    assert!(shared.set_prompt_embeds_if_present("voxcpm_default", ver1, vec![3.5f32; 8]));
    assert_eq!(load_builtin_anchors_into_cache(&dir, &cache_env), 1);
    let (ver2, snap2) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .unwrap()
    .1
    .unwrap();
    assert_eq!(ver1, ver2);
    assert_eq!(snap2.cached_feat_embeds, Some(vec![3.5f32; 8]));

    // Custom voice enumeration remains strictly isolated from anchors/.
    let customs_disk = load_all_custom_anchor_metas(&dir);
    assert_eq!(customs_disk.len(), 1);
    assert_eq!(customs_disk[0].0.voice_id, custom_id);

    // Wiping L2 cache evicts stale L1 on reload (ready for lazy rebuild) while keeping WAV on disk.
    let _ = std::fs::remove_dir_all(&cache_dir);
    assert_eq!(load_builtin_anchors_into_cache(&dir, &cache_env), 0);
    assert!(shared.get_prompt("voxcpm_default").is_none());
    assert!(load_builtin_anchor_wav(&dir, "voxcpm_default").unwrap().is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn canonical_anchor_text_prefers_valid_preview_and_falls_back_cleanly() {
    let rich = VoiceInfo {
        voice_id: "en_default".into(),
        display_name: "English".into(),
        language_tag: "en-US".into(),
        preview_text: "The evening breeze drifted gently across the street.".into(),
    };
    assert_eq!(canonical_anchor_text(&rich), rich.preview_text);

    let short = VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: "你好".into(),
    };
    assert_eq!(canonical_anchor_text(&short), CANONICAL_BUILTIN_ANCHOR_TEXT);
}

#[test]
fn publish_prompt_inserted_first_writer_wins_and_preserves_version() {
    let shared = tiny_shared_cache();
    let first = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![1.0f32; 4]],
        cached_feat_embeds: Some(vec![10.0f32; 4]),
    };
    let second = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![2.0f32; 4]],
        cached_feat_embeds: Some(vec![20.0f32; 4]),
    };

    let (v1, p1, inserted1) = shared
        .publish_prompt_inserted("voxcpm_default", first.clone())
        .expect("first publish must succeed");
    assert!(inserted1);
    assert_eq!(p1.prompt_patches, first.prompt_patches);

    let (v2, p2, inserted2) = shared
        .publish_prompt_inserted("voxcpm_default", second)
        .expect("second publish must return winning prompt");
    assert!(!inserted2);
    assert_eq!(v2, v1);
    assert_eq!(p2.prompt_patches, first.prompt_patches);
    assert_eq!(p2.cached_feat_embeds, first.cached_feat_embeds);
}

#[test]
fn builtin_anchor_gate_cancels_waiting_caller_promptly() {
    let gate = Arc::new(BuiltinAnchorGate::new());
    let _held = gate.lock_blocking();

    let cancel = CancelToken::new();
    let cancel_trigger = cancel.clone();
    let gate_waiter = Arc::clone(&gate);
    let waiter = std::thread::spawn(move || gate_waiter.lock_cancellable(&cancel).err());

    std::thread::sleep(std::time::Duration::from_millis(15));
    let t0 = Instant::now();
    cancel_trigger.cancel();
    let err = waiter.join().expect("waiter thread must not panic");
    assert!(matches!(err, Some(TtsError::Cancelled)));
    assert!(
        t0.elapsed() < std::time::Duration::from_millis(200),
        "cancellable gate took too long to unblock: {:?}",
        t0.elapsed()
    );
}

#[test]
fn builtin_anchor_gate_does_not_lose_wakeup_when_cancelled_waiter_races_blocking_waiter() {
    for _ in 0..16 {
        let gate = Arc::new(BuiltinAnchorGate::new());
        let held = gate.lock_blocking();

        let cancel = CancelToken::new();
        let cancel_for_waiter = cancel.clone();
        let gate_cancellable = Arc::clone(&gate);
        let cancellable_waiter = std::thread::spawn(move || {
            gate_cancellable.lock_cancellable(&cancel_for_waiter).err()
        });

        let gate_blocking = Arc::clone(&gate);
        let (done_tx, done_rx) = mpsc::channel();
        let blocking_waiter = std::thread::spawn(move || {
            let _guard = gate_blocking.lock_blocking();
            let _ = done_tx.send(());
        });

        std::thread::sleep(std::time::Duration::from_millis(5));
        // Cancel the cancellable waiter right as the holder releases the gate.
        cancel.cancel();
        drop(held);

        assert!(matches!(
            cancellable_waiter.join().expect("cancellable waiter must not panic"),
            Some(TtsError::Cancelled)
        ));
        assert!(
            done_rx
                .recv_timeout(std::time::Duration::from_millis(500))
                .is_ok(),
            "lock_blocking waiter deadlocked due to lost condvar wakeup"
        );
        blocking_waiter
            .join()
            .expect("blocking waiter must not panic");
    }
}

#[test]
fn voice_design_anchor_persists_wav_and_vcache_and_fails_fast_on_errors() {
    let dir = std::env::temp_dir().join(format!(
        "bellbird_voice_design_wav_{}_{}",
        std::process::id(),
        now_epoch_ms()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp voices dir");
    let cache_dir = dir.join("cache");
    let model_fp = [0x5Au8; 16];

    let shared = tiny_shared_cache();
    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
    }];
    let voices_dir = std::sync::RwLock::new(Some(dir.clone()));
    let custom_voices = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
    let custom_digests = std::sync::RwLock::new(HashMap::<String, [u8; 16]>::new());
    let custom_voice_lock = std::sync::Mutex::new(());
    let cancel = CancelToken::new();

    let mut expected_patches: Vec<Vec<f32>> = (0..10)
        .map(|p| (0..256).map(|j| ((p * 17 + j) as f32 * 0.01).cos()).collect())
        .collect();
    canonicalize_patches_f16(&mut expected_patches);
    let pcm_48k: Vec<i16> = (0..48_000)
        .map(|i| ((i as f32 * 0.04).sin() * 12000.0) as i16)
        .collect();

    // 1. Fail fast when encoder is absent.
    let make_store = |has_audio_encoder| VoiceStoreEnv {
        has_audio_encoder,
        sample_rate: 48_000,
        patch_size: 4,
        feat_dim: 64,
        cache_dir: &cache_dir,
        model_fp: &model_fp,
        builtin_voices: &builtin,
        shared: &shared,
        voices_dir: &voices_dir,
        custom_voices: &custom_voices,
        custom_digests: &custom_digests,
        custom_voice_lock: &custom_voice_lock,
    };
    let req_role = DesignedVoiceReq {
        display_name: "角色",
        control_prompt: "沉稳男声",
        language_tag: None,
    };
    assert!(matches!(
        create_voice_from_style_impl(
            &make_store(false),
            &req_role,
            &cancel,
            |_, _, _| unreachable!("must fail before synthesis"),
        ),
        Err(TtsError::InvalidModel(_))
    ));

    // 2. Missing dir / empty prompt / cancel / bad patches all fail fast with zero disk files.
    let missing_dir = std::sync::RwLock::new(None);
    assert!(matches!(
        create_voice_from_style_impl(
            &VoiceStoreEnv {
                voices_dir: &missing_dir,
                ..make_store(true)
            },
            &req_role,
            &cancel,
            |_, _, _| unreachable!(),
        ),
        Err(TtsError::InvalidArgument(_))
    ));
    let pre_cancel = CancelToken::new();
    pre_cancel.cancel();
    assert_eq!(
        create_voice_from_style_impl(
            &make_store(true),
            &req_role,
            &pre_cancel,
            |_, _, _| unreachable!(),
        )
        .unwrap_err(),
        TtsError::Cancelled
    );
    assert!(load_all_custom_anchor_metas(&dir).is_empty());

    // 3. Valid creation writes canonical 48 kHz WAV + L2 .vcache + L1 prompt.
    let meta = create_voice_from_style_impl(
        &make_store(true),
        &DesignedVoiceReq {
            display_name: "冷启动角色",
            control_prompt: "沉稳磁性中年男声",
            language_tag: Some("zh-CN"),
        },
        &cancel,
        |_, _, _| Ok((expected_patches.clone(), pcm_48k.clone(), Some(vec![0.5; 8]), true)),
    )
    .expect("voice design anchor save ok");

    assert!(is_valid_custom_voice_id(&meta.voice_id));
    assert!(dir.join(format!("{}.wav", meta.voice_id)).is_file());
    assert!(meta.transcript.as_ref().is_some_and(|t| t.confirmed));

    // 4. Fresh process reload hits L2 .vcache into L1 directly.
    let fresh_shared = tiny_shared_cache();
    let fresh_customs = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
    let fresh_digests = std::sync::RwLock::new(HashMap::<String, [u8; 16]>::new());
    let fresh_env = AnchorCacheEnv {
        cache_dir: &cache_dir,
        model_fp: &model_fp,
        builtin_voices: &builtin,
        shared: &fresh_shared,
        patch_size: 4,
        feat_dim: 64,
    };
    assert_eq!(
        load_custom_voices_into_cache(&dir, &fresh_env, &fresh_customs, &fresh_digests),
        1
    );
    assert_eq!(
        fresh_shared.get_prompt(&meta.voice_id).unwrap().prompt_patches,
        expected_patches
    );

    // 5. After wiping L2 cache, WAV anchor remains intact & indexed for lazy rebuild.
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cold_shared = tiny_shared_cache();
    let cold_customs = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
    let cold_digests = std::sync::RwLock::new(HashMap::<String, [u8; 16]>::new());
    let cold_env = AnchorCacheEnv {
        shared: &cold_shared,
        ..AnchorCacheEnv {
            cache_dir: fresh_env.cache_dir,
            model_fp: fresh_env.model_fp,
            builtin_voices: fresh_env.builtin_voices,
            shared: fresh_env.shared,
            patch_size: fresh_env.patch_size,
            feat_dim: fresh_env.feat_dim,
        }
    };
    assert_eq!(
        load_custom_voices_into_cache(&dir, &cold_env, &cold_customs, &cold_digests),
        1
    );
    assert!(cold_shared.get_prompt(&meta.voice_id).is_none());
    assert!(cold_digests.read().unwrap().contains_key(&meta.voice_id));
    assert_eq!(load_custom_anchor_wav(&dir, &meta.voice_id).unwrap().pcm_i16, pcm_48k);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn voxcpm_model_factory_arch_matching_and_parked_recovery_fail_fast() {
    use super::VoxCpmModelFactory;
    use voice_runtime::ModelFactory;

    let factory = VoxCpmModelFactory::contract();
    assert!(factory.supports_arch("voxcpm2"));
    assert!(!factory.supports_arch("voxcpm15"));
    assert!(!factory.supports_arch("voxcpm1.5"));
    assert!(!factory.supports_arch("voxcpm-1.5"));
    assert!(!factory.supports_arch("unknown_arch"));
    assert!(!factory.supports_arch("mock"));

    let parked_slot = std::sync::RwLock::new(None);
    let residency_lock = std::sync::Mutex::new(());
    let shared = Arc::new(tiny_shared_cache());
    let profile = DeviceProfile::probe();
    let npu_reinit_attempts = std::sync::atomic::AtomicUsize::new(0);
    let err = recover_prepared_resident(&ResidentRecoveryCtx {
        prepared: &parked_slot,
        residency_lock: &residency_lock,
        npu_only: false,
        cache_dir: Path::new("."),
        accel_cfg: &AccelOffloadConfig::default(),
        staged_backends: None,
        npu_reinit_attempts: &npu_reinit_attempts,
        profile: &profile,
        shared: &shared,
        vocoder_precision: VocoderPrecision::Fp16,
    });
    assert!(matches!(err, Err(TtsError::Internal(_))));
}

#[test]
fn park_guard_fails_fast_when_extra_worker_arc_clone_is_live() {
    use super::take_resident_if_idle;
    use std::sync::atomic::{AtomicU8, Ordering};
    use voice_runtime::ResidencyState;

    let slot = std::sync::RwLock::new(Some(Arc::new(42u32)));
    let residency = AtomicU8::new(ResidencyState::Active as u8);
    let worker_clone = Arc::clone(slot.read().unwrap().as_ref().unwrap());

    // Extra worker clone is alive -> park must fail fast without touching slot or residency.
    let err = take_resident_if_idle(&slot, &residency).unwrap_err();
    assert!(matches!(err, TtsError::Internal(_)));
    assert!(slot.read().unwrap().is_some());
    assert_eq!(residency.load(Ordering::Acquire), ResidencyState::Active as u8);

    // Once the unwinding worker drops its Arc clone, park succeeds cleanly.
    drop(worker_clone);
    let taken = take_resident_if_idle(&slot, &residency).unwrap();
    assert_eq!(taken.as_deref(), Some(&42u32));
    assert!(slot.read().unwrap().is_none());
    assert_eq!(residency.load(Ordering::Acquire), ResidencyState::Parked as u8);
}

#[test]
fn select_htp_vocoder_cores_adapts_across_soc_topologies_and_thermal() {
    use super::stream_driver::select_htp_vocoder_cores;
    use voice_contract::ThermalLevel;

    // Xiaomi 18 (SM8950): 6 Perf cores [0..6], Full-NPU AR uses [0] -> 2 idle Perf cores.
    assert_eq!(
        select_htp_vocoder_cores(&[0, 1, 2, 3, 4, 5], &[0], ThermalLevel::None, None),
        vec![1, 2]
    );
    // Thermal Severe/Critical caps HTP AudioVAE to 1 Perf core.
    assert_eq!(
        select_htp_vocoder_cores(&[0, 1, 2, 3, 4, 5], &[0], ThermalLevel::Severe, None),
        vec![1]
    );
    // Explicit override caps to 1 core even while cool.
    assert_eq!(
        select_htp_vocoder_cores(&[0, 1, 2, 3, 4, 5], &[0], ThermalLevel::None, Some(1)),
        vec![1]
    );
    // SM8650 Hybrid: 5 Perf cores [0..5], AR uses [0..4] -> 1 idle Perf core [4].
    assert_eq!(
        select_htp_vocoder_cores(&[0, 1, 2, 3, 4], &[0, 1, 2, 3], ThermalLevel::None, None),
        vec![4]
    );
    // Mid-range / MediaTek / Kirin small cluster: 2 Perf cores, AR uses [2] -> [3].
    assert_eq!(
        select_htp_vocoder_cores(&[2, 3], &[2], ThermalLevel::None, None),
        vec![3]
    );
    // All Perf cores occupied -> falls back cleanly to 1 Perf core (never steals Prime).
    assert_eq!(
        select_htp_vocoder_cores(&[2, 3], &[2, 3], ThermalLevel::None, None),
        vec![2]
    );
    // Empty mask stays empty cleanly.
    assert!(select_htp_vocoder_cores(&[], &[], ThermalLevel::None, None).is_empty());
}

#[test]
fn select_stream_and_prefill_perf_hints_honor_rate_thermal_and_toggles() {
    use super::stream_driver::{select_prefill_perf_hint, select_stream_perf_hint};
    use voice_contract::ThermalLevel;
    use voice_runtime::accel::PerfHint;

    // 1.0x / 1.15x stay Balanced when cool; 1.5x elevates to Sustained when cool & enabled.
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Balanced, 1.0, ThermalLevel::None, false, true),
        PerfHint::Balanced
    );
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Balanced, 1.15, ThermalLevel::None, false, true),
        PerfHint::Balanced
    );
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Balanced, 1.5, ThermalLevel::Light, false, true),
        PerfHint::Sustained
    );
    // Kill-switch disables rate adaptation.
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Balanced, 1.5, ThermalLevel::None, false, false),
        PerfHint::Balanced
    );
    // Warm thermal or hot ADPF headroom always steps down to Eco (never upgrades Balanced/Eco).
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Balanced, 1.5, ThermalLevel::Moderate, false, true),
        PerfHint::Eco
    );
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Balanced, 1.0, ThermalLevel::None, true, true),
        PerfHint::Eco
    );
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Eco, 1.0, ThermalLevel::None, true, true),
        PerfHint::Eco
    );
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Sustained, 1.5, ThermalLevel::Light, true, true),
        PerfHint::Eco
    );
    assert_eq!(
        select_stream_perf_hint(false, PerfHint::Sustained, 1.5, ThermalLevel::None, false, true),
        PerfHint::from_thermal(ThermalLevel::None)
    );

    // Prefill pulse activates strictly for cool, HTP-offloaded, Balanced decode when enabled.
    assert_eq!(
        select_prefill_perf_hint(true, PerfHint::Balanced, ThermalLevel::None, false, true),
        Some(PerfHint::Sustained)
    );
    assert_eq!(
        select_prefill_perf_hint(true, PerfHint::Balanced, ThermalLevel::Light, false, true),
        None
    );
    assert_eq!(
        select_prefill_perf_hint(true, PerfHint::Balanced, ThermalLevel::None, true, true),
        None
    );
    assert_eq!(
        select_prefill_perf_hint(true, PerfHint::Sustained, ThermalLevel::None, false, true),
        None
    );
    assert_eq!(
        select_prefill_perf_hint(true, PerfHint::Eco, ThermalLevel::None, false, true),
        None
    );
    assert_eq!(
        select_prefill_perf_hint(true, PerfHint::Balanced, ThermalLevel::None, false, false),
        None
    );
    assert_eq!(
        select_prefill_perf_hint(false, PerfHint::Balanced, ThermalLevel::None, false, true),
        None
    );
}

#[test]
fn thermal_governor_hysteresis_gates_vox_rate_adapt_and_native_rtf() {
    use std::time::{Duration, Instant};
    use super::stream_driver::{select_prefill_perf_hint, select_stream_perf_hint};
    use voice_contract::ThermalLevel;
    use voice_runtime::accel::PerfHint;
    use voice_runtime::thermal::{compute_rtf, native_audio_ms, ThermalGovernor};

    let t0 = Instant::now();
    let mut gov = ThermalGovernor::new();
    let cold = gov.update(ThermalLevel::None, None, t0);
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Balanced, 1.5, cold.level, cold.hot_eco, true),
        PerfHint::Sustained
    );
    assert_eq!(
        select_prefill_perf_hint(true, PerfHint::Balanced, cold.level, cold.hot_eco, true),
        Some(PerfHint::Sustained)
    );

    let hot = gov.update(ThermalLevel::Moderate, None, t0 + Duration::from_secs(1));
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Balanced, 1.5, hot.level, hot.hot_eco, true),
        PerfHint::Eco
    );
    // Still latched during 10s cooldown even when OS reports None.
    let cooling = gov.update(ThermalLevel::None, None, t0 + Duration::from_secs(6));
    assert!(cooling.hot_eco);
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Balanced, 1.5, cooling.level, cooling.hot_eco, true),
        PerfHint::Eco
    );
    assert_eq!(
        select_prefill_perf_hint(true, PerfHint::Balanced, cooling.level, cooling.hot_eco, true),
        None
    );

    let recovered = gov.update(ThermalLevel::None, None, t0 + Duration::from_secs(11));
    assert!(!recovered.hot_eco);
    assert_eq!(
        select_stream_perf_hint(true, PerfHint::Balanced, 1.5, recovered.level, recovered.hot_eco, true),
        PerfHint::Sustained
    );

    // Per-frame decode hysteresis holds Eco across 1s dip and restores Sustained after 10s.
    let mut frame_gov = ThermalGovernor::new();
    assert_eq!(frame_gov.resolve_perf_hint(PerfHint::Sustained, ThermalLevel::None, None, t0), PerfHint::Sustained);
    assert_eq!(frame_gov.resolve_perf_hint(PerfHint::Sustained, ThermalLevel::Moderate, None, t0 + Duration::from_secs(1)), PerfHint::Eco);
    assert_eq!(frame_gov.resolve_perf_hint(PerfHint::Sustained, ThermalLevel::Light, None, t0 + Duration::from_secs(2)), PerfHint::Eco);
    assert_eq!(frame_gov.resolve_perf_hint(PerfHint::Sustained, ThermalLevel::Light, None, t0 + Duration::from_secs(11)), PerfHint::Sustained);

    // Shared pipeline governor keeps Eco across consecutive requests within cooldown.
    let shared = std::sync::Arc::new(std::sync::Mutex::new(ThermalGovernor::new()));
    assert_eq!(
        shared.lock().unwrap().resolve_perf_hint(PerfHint::Sustained, ThermalLevel::Moderate, None, t0),
        PerfHint::Eco
    );
    assert_eq!(
        shared.lock().unwrap().resolve_perf_hint(PerfHint::Sustained, ThermalLevel::Light, None, t0 + Duration::from_secs(2)),
        PerfHint::Eco
    );
    assert_eq!(
        shared.lock().unwrap().resolve_perf_hint(PerfHint::Sustained, ThermalLevel::Light, None, t0 + Duration::from_secs(10)),
        PerfHint::Sustained
    );

    // Cold-anchor overheat gates immediate LocEnc preencode to Eco, carries into body (1s Eco),
    // and recovers to base hint after 10s; hot-start disk-anchor preencode is also throttled.
    use voice_runtime::thermal::{apply_perf_hint, sample_perf_hint_shared};
    let base_hint = select_stream_perf_hint(true, PerfHint::Balanced, 1.5, ThermalLevel::None, false, true);
    assert_eq!(base_hint, PerfHint::Sustained);
    let mut g = ThermalGovernor::new();
    let d_anchor = g.update(ThermalLevel::Moderate, None, t0);
    assert_eq!(apply_perf_hint(base_hint, d_anchor), PerfHint::Eco);
    let d_locenc = g.update(ThermalLevel::Light, None, t0 + Duration::from_millis(50));
    assert_eq!(apply_perf_hint(base_hint, d_locenc), PerfHint::Eco);
    let d_body_1s = g.update(ThermalLevel::Light, None, t0 + Duration::from_secs(1));
    assert_eq!(apply_perf_hint(base_hint, d_body_1s), PerfHint::Eco);
    let d_body_10s = g.update(ThermalLevel::Light, None, t0 + Duration::from_secs(10));
    assert_eq!(apply_perf_hint(base_hint, d_body_10s), PerfHint::Sustained);
    let hot_disk_status = std::sync::atomic::AtomicU8::new(ThermalLevel::Moderate as u8);
    assert_eq!(sample_perf_hint_shared(Some(&shared), Some(&hot_disk_status), base_hint), PerfHint::Eco);

    // B4 cross-wave: wave-0 last-frame overheat (Moderate or headroom>=0.95) gates wave-1 prefill to Eco,
    // and starting hot during cooldown recovers both decode and later wave prefill after 10s.
    for (hot_lvl, hot_hr) in [
        (ThermalLevel::Moderate, None),
        (ThermalLevel::Light, Some(voice_hal::adpf::ThermalHeadroom { value: 0.95 })),
    ] {
        let mut wg = ThermalGovernor::new();
        let d_w0_end = wg.update(hot_lvl, hot_hr, t0);
        assert_eq!(apply_perf_hint(base_hint, d_w0_end), PerfHint::Eco);
        let d_w1_pre = wg.update(ThermalLevel::Light, None, t0 + Duration::from_secs(2));
        assert_eq!(apply_perf_hint(base_hint, d_w1_pre), PerfHint::Eco);
        let d_w1_rec = wg.update(ThermalLevel::Light, None, t0 + Duration::from_secs(10));
        assert_eq!(apply_perf_hint(base_hint, d_w1_rec), PerfHint::Sustained);
    }

    // Native-rate duration matches Ming's convention independent of playback speed scaling.
    let native_ms = native_audio_ms(44_100, 44_100);
    assert_eq!(native_ms, 1000.0);
    assert_eq!(compute_rtf(400.0, native_ms), 0.4);
}

#[test]
fn pcm_health_and_silence_watchdog_catch_nan_and_dead_htp_silence() {
    use super::vocoder_worker::{check_pcm_chunk_health, SilenceWatchdog};

    assert!(check_pcm_chunk_health(&[0.0, 0.25, -0.5]).is_ok());
    assert_eq!(check_pcm_chunk_health(&[0.0, f32::NAN]).unwrap_err(), "AudioVAE produced non-finite PCM");
    assert_eq!(check_pcm_chunk_health(&[f32::INFINITY]).unwrap_err(), "AudioVAE produced non-finite PCM");

    // 12 consecutive digital-zero patches from start triggers silent-audio fallback.
    let mut wd = SilenceWatchdog::default();
    assert!(wd.observe(4, 0.0).is_ok());
    assert!(wd.observe(4, 0.0).is_ok());
    assert_eq!(wd.observe(4, 0.0).unwrap_err(), "HTP produced sustained silent audio");

    // Short EOF all-zero (>= 4 patches) also triggers fallback.
    let mut short_wd = SilenceWatchdog::default();
    assert!(short_wd.observe(4, 0.0).is_ok());
    assert_eq!(short_wd.finish().unwrap_err(), "HTP produced sustained silent audio");

    // Very short (< 4 patches) or normal quiet speech followed by long pause passes cleanly.
    let mut tiny_wd = SilenceWatchdog::default();
    assert!(tiny_wd.observe(2, 0.0).is_ok());
    assert!(tiny_wd.finish().is_ok());

    let mut voiced_wd = SilenceWatchdog::default();
    assert!(voiced_wd.observe(1, 1e-5).is_ok());
    assert!(voiced_wd.observe(16, 0.0).is_ok());
    assert!(voiced_wd.finish().is_ok());
}

#[test]
fn retired_voxcpm15_qtts_is_rejected_and_voxcpm2_dims_parse() {
    use std::io::Write;
    use voice_contract::ModelSource;
    use voice_runtime::package::{crc32_ieee, QttsContainer};

    fn write_dims_test_qtts(meta_json: &str) -> std::path::PathBuf {
        let meta = meta_json.as_bytes();
        let name = "base_lm.embed_tokens.weight";
        let shape = [32u64, 16, 0, 0];
        let vals = vec![0.0f32; 32 * 16];
        let align64 = |n: usize| (n + 63) & !63;
        let meta_off = 128usize;
        let index_off = align64(meta_off + meta.len());
        let mut index = Vec::new();
        index.extend_from_slice(&(name.len() as u32).to_le_bytes());
        index.extend_from_slice(name.as_bytes());
        let data_base = align64(index_off + index.len() + 56);
        index.extend_from_slice(&0u16.to_le_bytes()); // module
        index.extend_from_slice(&0u16.to_le_bytes()); // dtype F32
        index.extend_from_slice(&0u16.to_le_bytes()); // group_size
        index.extend_from_slice(&2u16.to_le_bytes()); // ndim
        for d in shape {
            index.extend_from_slice(&d.to_le_bytes());
        }
        index.extend_from_slice(&(data_base as u64).to_le_bytes());
        index.extend_from_slice(&((vals.len() * 4) as u64).to_le_bytes());
        let total_len = data_base + align64(vals.len() * 4);
        let mut buf = vec![0u8; total_len];
        buf[0..8].copy_from_slice(b"QTTS0001");
        buf[8..12].copy_from_slice(&1u32.to_le_bytes());
        buf[32..40].copy_from_slice(&(meta_off as u64).to_le_bytes());
        buf[40..48].copy_from_slice(&(meta.len() as u64).to_le_bytes());
        buf[80..88].copy_from_slice(&(index_off as u64).to_le_bytes());
        buf[88..96].copy_from_slice(&(index.len() as u64).to_le_bytes());
        buf[96..100].copy_from_slice(&1u32.to_le_bytes());
        let header_crc = crc32_ieee(&buf[0..100]);
        buf[100..104].copy_from_slice(&header_crc.to_le_bytes());
        buf[meta_off..meta_off + meta.len()].copy_from_slice(meta);
        buf[index_off..index_off + index.len()].copy_from_slice(&index);
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "bellbird_dims_retire_test_{}_{}.qtts",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&buf).unwrap();
        path
    }

    let make_meta = |model_arch: &str, cfg_arch: &str| {
        format!(
            r#"{{
                "model_arch": "{model_arch}",
                "model_id": "test",
                "preset": "test",
                "sample_rate": 48000,
                "frame_rate_hz": 6.25,
                "num_codebooks": 0,
                "model_config": {{
                    "architecture": "{cfg_arch}",
                    "residual_lm_num_layers": 1,
                    "lm_config": {{
                        "hidden_size": 16,
                        "intermediate_size": 32,
                        "num_attention_heads": 2,
                        "num_key_value_heads": 2,
                        "kv_channels": 8,
                        "num_hidden_layers": 1,
                        "vocab_size": 32
                    }},
                    "encoder_config": {{"hidden_dim": 16, "ffn_dim": 32, "num_heads": 2, "kv_channels": 8, "num_layers": 1}},
                    "dit_config": {{"hidden_dim": 16, "ffn_dim": 32, "num_heads": 2, "kv_channels": 8, "num_layers": 1}},
                    "audio_vae_config": {{"sample_rate": 16000, "out_sample_rate": 48000, "encoder_rates": [2,5,8,8], "decoder_rates": [8,6,5,2,2,2]}}
                }}
            }}"#
        )
    };

    for (model_arch, cfg_arch) in [
        ("voxcpm15", "voxcpm"),
        ("voxcpm1.5", "voxcpm"),
        ("voxcpm-1.5", "voxcpm"),
        ("voxcpm2", "voxcpm15"),
        ("voxcpm", "voxcpm"),
    ] {
        let path = write_dims_test_qtts(&make_meta(model_arch, cfg_arch));
        let container =
            QttsContainer::open(&ModelSource::FilePath(path.to_string_lossy().into())).unwrap();
        let err = VoxCpm15Dims::from_qtts(&container).unwrap_err();
        let _ = std::fs::remove_file(&path);
        match err {
            TtsError::InvalidModel(msg) => assert!(
                msg.contains("VoxCPM 1.5 is retired"),
                "unexpected message for ({model_arch}, {cfg_arch}): {msg}"
            ),
            other => panic!("expected InvalidModel for ({model_arch}, {cfg_arch}), got {other:?}"),
        }
    }

    let ok_path = write_dims_test_qtts(&make_meta("voxcpm2", "voxcpm2"));
    let ok_container =
        QttsContainer::open(&ModelSource::FilePath(ok_path.to_string_lossy().into())).unwrap();
    let dims = VoxCpm15Dims::from_qtts(&ok_container).expect("valid VoxCPM2 dims must parse");
    let _ = std::fs::remove_file(&ok_path);
    assert_eq!(dims.sample_rate, 48_000);
    assert_eq!(dims.hidden_size, 16);
}

#[test]
fn send_batch_cancellable_wakes_on_signal_and_cancel() {
    use super::batch::send_batch_cancellable;
    use voice_runtime::stream::SignalEpoch;

    let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(1);
    let signal = Arc::new(SignalEpoch::new());
    let cancel = CancelToken::new();
    assert!(send_batch_cancellable(&tx, BatchStreamItem::Done, &cancel, &signal));

    // 1. Backpressure on full queue wakes immediately once receiver drains and notifies.
    let tx_w = tx.clone();
    let sig_w = Arc::clone(&signal);
    let c_w = cancel.clone();
    let (done_tx, done_rx) = mpsc::channel();
    let producer = std::thread::spawn(move || {
        let ok = send_batch_cancellable(&tx_w, BatchStreamItem::Done, &c_w, &sig_w);
        done_tx.send(ok).unwrap();
    });
    assert_eq!(
        done_rx.recv_timeout(std::time::Duration::from_millis(25)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
    assert!(matches!(rx.recv(), Ok(BatchStreamItem::Done)));
    signal.notify();
    assert!(done_rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap());
    producer.join().unwrap();

    // 2. External cancel unblocks a blocked full-queue sender cleanly.
    let c2 = CancelToken::new();
    let c2_w = c2.clone();
    let sig_w2 = Arc::clone(&signal);
    let (done_tx2, done_rx2) = mpsc::channel();
    let producer2 = std::thread::spawn(move || {
        let ok = send_batch_cancellable(&tx, BatchStreamItem::Done, &c2_w, &sig_w2);
        done_tx2.send(ok).unwrap();
    });
    assert_eq!(
        done_rx2.recv_timeout(std::time::Duration::from_millis(25)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
    c2.cancel();
    assert!(!done_rx2.recv_timeout(std::time::Duration::from_secs(1)).unwrap());
    producer2.join().unwrap();
}

#[test]
fn acquire_style_anchor_permit_wakes_on_signal_and_cancel() {
    use super::resident::acquire_style_anchor_permit;
    use std::sync::atomic::AtomicBool;
    use voice_runtime::stream::SignalEpoch;

    // 1. Wakes promptly on signal.notify() instead of sleeping the full step interval.
    let signal = Arc::new(SignalEpoch::new());
    let ready = Arc::new(AtomicBool::new(false));
    let cancel = CancelToken::new();
    let sig_w = Arc::clone(&signal);
    let ready_w = Arc::clone(&ready);
    let c_w = cancel.clone();
    let (done_tx, done_rx) = mpsc::channel();
    let waiter = std::thread::spawn(move || {
        let res = acquire_style_anchor_permit(
            &c_w,
            std::time::Instant::now() + std::time::Duration::from_secs(5),
            std::time::Duration::from_secs(2),
            &sig_w,
            || {
                if ready_w.load(Ordering::Acquire) {
                    Ok(7usize)
                } else {
                    Err(TtsError::Internal("busy".into()))
                }
            },
        );
        done_tx.send(res).unwrap();
    });
    assert_eq!(
        done_rx.recv_timeout(std::time::Duration::from_millis(25)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
    let t0 = std::time::Instant::now();
    ready.store(true, Ordering::Release);
    signal.notify();
    assert_eq!(done_rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap(), Ok(7));
    assert!(t0.elapsed() < std::time::Duration::from_millis(500));
    waiter.join().unwrap();

    // 2. External cancel returns TtsError::Cancelled promptly.
    let c2 = CancelToken::new();
    let c2_w = c2.clone();
    let sig_w2 = Arc::clone(&signal);
    let (done_tx2, done_rx2) = mpsc::channel();
    let waiter2 = std::thread::spawn(move || {
        let res: Result<(), TtsError> = acquire_style_anchor_permit(
            &c2_w,
            std::time::Instant::now() + std::time::Duration::from_secs(5),
            std::time::Duration::from_millis(15),
            &sig_w2,
            || Err(TtsError::Internal("busy".into())),
        );
        done_tx2.send(res).unwrap();
    });
    assert_eq!(
        done_rx2.recv_timeout(std::time::Duration::from_millis(25)),
        Err(mpsc::RecvTimeoutError::Timeout)
    );
    c2.cancel();
    assert_eq!(
        done_rx2.recv_timeout(std::time::Duration::from_secs(1)).unwrap(),
        Err(TtsError::Cancelled)
    );
    waiter2.join().unwrap();
}
