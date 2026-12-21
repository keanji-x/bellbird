#![cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]

use std::ffi::CString;
use std::ptr::{null, null_mut};
use voice_contract::{CancelToken, ModelSource, SynthesisRequest};
use voice_engine::ffi::*;
use voice_engine::*;

fn init() {
    init_engine(ModelSource::FilePath("mock.qtts".into()), ".".into()).unwrap();
}

fn single(text: &str, cancel: CancelToken) -> StreamHandle {
    init();
    synthesize_stream(
        SynthesisRequest {
            text: text.into(),
            voice_id: "zh_story_warm".into(),
            speech_rate: 1.25,
        },
        cancel,
    )
    .unwrap()
}

fn batch() -> BatchStreamHandle {
    init();
    synthesize_batch_stream(
        ["甲😀乙", "！！", "38.5℃", "丙"].map(String::from).into(),
        "zh_story_warm".into(),
        1.,
        None,
        CancelToken::new(),
    )
    .unwrap()
}

#[test]
fn single_pcm_and_metadata_are_identical_and_only_final_take_succeeds() {
    let mut off = single("甲😀乙", CancelToken::new());
    let mut on = single("甲😀乙", CancelToken::new());
    let mut out = [0; 1152];
    unsafe {
        assert_eq!(
            bellbird_stream_enable_alignment(&mut on, c"😀 甲😀乙  ".as_ptr(), 3, 1),
            VoiceStatus::Ok
        );
        let mut buf = [0; 2];
        let mut reference = buf;
        let mut frames = 0;
        while let Some(meta) = read_pcm_into(&mut off, &mut reference).unwrap() {
            assert_eq!(read_pcm_into(&mut on, &mut buf).unwrap(), Some(meta));
            assert_eq!(buf, reference);
            frames += meta.bytes_written as i32 / 2;
            if meta.is_final {
                break;
            }
            assert_eq!(
                bellbird_stream_take_alignment_tokens(&mut on, out.as_mut_ptr(), 1152),
                0
            );
        }
        // A zero-byte terminal read must not invalidate previous samples.
        assert_eq!(read_pcm_into(&mut on, &mut buf).unwrap(), None);
        assert_eq!(
            bellbird_stream_take_alignment_tokens(&mut off, out.as_mut_ptr(), 1152),
            0
        );
        assert_eq!(
            bellbird_stream_take_alignment_tokens(&mut on, null_mut(), 1152),
            0
        );
        for cap in [0, 2, 1153, usize::MAX] {
            assert_eq!(
                bellbird_stream_take_alignment_tokens(&mut on, out.as_mut_ptr(), cap),
                0
            );
        }
        assert_eq!(
            bellbird_stream_take_alignment_tokens(&mut on, out.as_mut_ptr(), 1152),
            6
        );
        assert_eq!((out[0], out[3], out[5]), (0x30004, 0x60007, frames));
        assert!(out[1] < out[2] && out[2] <= out[4] && out[4] < out[5]);
        assert_eq!(
            bellbird_stream_take_alignment_tokens(&mut on, out.as_mut_ptr(), 1152),
            0
        );
    }
}

#[test]
fn batch_pcm_and_per_owner_end_markers_are_identical() {
    let mut off = batch();
    let mut on = batch();
    let mut out = [0; 1152];
    let ptr = out.as_mut_ptr();
    let raw = [
        c"甲😀乙".as_ptr(),
        c"！！".as_ptr(),
        c" 38.5℃".as_ptr(),
        c"丙".as_ptr(),
    ];
    let mut frames = [0; 4];
    let mut done = Vec::new();
    unsafe {
        assert_eq!(
            bellbird_batch_stream_enable_alignment(
                &mut on,
                raw.as_ptr(),
                [0, 0, 1, 0].as_ptr(),
                4,
                1
            ),
            VoiceStatus::Ok
        );
        let mut buf = [0; 2];
        let mut reference = buf;
        while let Some(meta) = batch_read_pcm_into(&mut off, &mut reference).unwrap() {
            assert_eq!(batch_read_pcm_into(&mut on, &mut buf).unwrap(), Some(meta));
            assert_eq!(buf, reference);
            let index = meta.sentence_index;
            let i = index as usize;
            frames[i] += meta.bytes_written as i32 / 2;
            if meta.sentence_done {
                done.push(index);
                assert_eq!(
                    bellbird_batch_stream_take_alignment_tokens(&mut on, u32::MAX, ptr, 1152),
                    0
                );
                let n = bellbird_batch_stream_take_alignment_tokens(&mut on, index, ptr, 1152);
                assert_eq!(n, [6, 0, 3, 3][i]);
                if n != 0 {
                    assert_eq!(out[n as usize - 1], frames[i]);
                    assert_eq!(out[0], [1, 0, 0x10006, 1][i]);
                }
            }
            assert_eq!(
                bellbird_batch_stream_take_alignment_tokens(&mut on, index, ptr, 1152),
                0
            );
        }
    }
    assert_eq!(done, [0, 1, 2, 3]);
    assert_eq!(frames[1], 0);
}

#[test]
fn invalid_counts_null_pointers_and_partial_output_are_safe() {
    let mut out = [-1; 1152];
    let ptr = out.as_mut_ptr();
    unsafe {
        assert_eq!(
            bellbird_stream_enable_alignment(null_mut(), null(), 0, 1),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_batch_stream_enable_alignment(null_mut(), null(), null(), 0, 1),
            VoiceStatus::ErrInvalidArg
        );
        assert_eq!(
            bellbird_stream_take_alignment_tokens(null_mut(), ptr, 1152),
            0
        );
        assert_eq!(
            bellbird_batch_stream_take_alignment_tokens(null_mut(), 0, ptr, 1152),
            0
        );
        let raw = [c"甲😀乙".as_ptr(); 4];
        for count in [0, 1, 3, 4, 5, usize::MAX] {
            let mut h = batch();
            let texts = if count == 4 { null() } else { raw.as_ptr() };
            assert_eq!(
                bellbird_batch_stream_enable_alignment(&mut h, texts, [0; 4].as_ptr(), count, 1),
                VoiceStatus::Ok
            );
            let mut buf = [0; 16384];
            while batch_read_pcm_into(&mut h, &mut buf).unwrap().is_some() {}
            assert_eq!(
                bellbird_batch_stream_take_alignment_tokens(&mut h, 0, ptr, 1152),
                0
            );
        }
        let mut h = single("甲乙", CancelToken::new());
        bellbird_stream_enable_alignment(&mut h, c"甲乙".as_ptr(), 0, 1);
        while read_pcm_into(&mut h, &mut [0; 8192]).unwrap().is_some() {}
        assert_eq!(bellbird_stream_take_alignment_tokens(&mut h, ptr, 3), 0);
    }
    assert_eq!(out, [-1; 1152]);
}

#[test]
fn cancellation_and_invalid_input_disable_only_metadata() {
    let invalid = CString::new([0xff]).unwrap();
    for (text, leading, mode, cancel) in [
        (null(), 0, 1, false),
        (invalid.as_ptr(), 0, 1, false),
        (c"乙".as_ptr(), 0, 1, false),
        (c"甲\u{301}".as_ptr(), 0, 1, false),
        (c"甲乙".as_ptr(), 0, 1, false),
        (c"😀甲".as_ptr(), 1, 1, false),
        (c"甲".as_ptr(), 0, 0, false),
        (c"甲".as_ptr(), 0, 2, false),
        (c"甲".as_ptr(), 0, 1, true),
    ] {
        let token = CancelToken::new();
        let mut h = single("甲", token.clone());
        unsafe {
            bellbird_stream_enable_alignment(&mut h, text, leading, mode);
        }
        let mut total = 0;
        while let Some(m) = read_pcm_into(&mut h, &mut [0; 8192]).unwrap() {
            total += m.bytes_written;
        }
        assert!(total > 0);
        if cancel {
            token.cancel();
        }
        let mut out = [0; 1152];
        unsafe {
            assert_eq!(
                bellbird_stream_take_alignment_tokens(&mut h, out.as_mut_ptr(), 1152),
                0
            );
        }
    }
}
