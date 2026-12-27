use super::*;

fn make_line(idx: usize, text: &str, s: usize, e: usize, words: &[(&str, usize, usize)]) -> LyricLineSpec {
    LyricLineSpec {
        line_index: idx,
        text: text.to_string(),
        token_start: s,
        token_end: e,
        words: words.iter().map(|(w, ws, we)| LyricWordSpec { text: (*w).to_string(), token_start: *ws, token_end: *we }).collect(),
    }
}

fn paint(probs: &mut [f32], tokens: usize, f_lo: usize, f_hi: usize, tok: usize, val: f32) {
    for f in f_lo..f_hi {
        probs[f * tokens + tok] = val;
    }
}

#[test]
fn synthetic_four_line_song_with_intro_interlude_outro() {
    let (frames, tokens) = (100usize, 8usize);
    let mut probs = vec![0.01f32; frames * tokens];
    // Intro 0..10, back-to-back L0/L1 (blank skip), interlude 30..45, L2, gap, L3, outro 70..100.
    for (f_lo, f_hi, tok, val) in [
        (10, 15, 0, 0.90), (15, 20, 1, 0.85), (20, 25, 2, 0.88), (25, 30, 3, 0.92),
        (45, 50, 4, 0.80), (50, 55, 5, 0.86), (60, 65, 6, 0.91), (65, 70, 7, 0.89),
    ] {
        paint(&mut probs, tokens, f_lo, f_hi, tok, val);
    }
    let lines = vec![
        make_line(0, "Hello world", 0, 2, &[("Hello", 0, 1), ("world", 1, 2)]),
        make_line(1, "Keep going", 2, 4, &[("Keep", 2, 3), ("going", 3, 4)]),
        make_line(2, "Night sky", 4, 6, &[("Night", 4, 5), ("sky", 5, 6)]),
        make_line(3, "Fade out", 6, 8, &[("Fade", 6, 7), ("out", 7, 8)]),
    ];
    let tl = decode_lyric_alignment(&LyricAttentionInput {
        probs: &probs, frames, tokens, frame_ms: 40.0, lookahead_ms: 200, blank_prob: DEFAULT_LYRIC_BLANK_PROB, lines: &lines,
    }).unwrap();
    assert_eq!(tl.duration_ms, 4000);
    assert!(tl.confidence > 0.85);
    let mut prev_end = 0;
    for (line, &(es, ee)) in tl.lines.iter().zip(&[(600, 1000), (1000, 1400), (2000, 2400), (2600, 3000)]) {
        assert!(line.sung && (line.start_ms, line.end_ms) == (es, ee) && line.start_ms >= prev_end);
        assert!(line.words.iter().all(|w| w.start_ms < w.end_ms));
        assert_eq!((line.words[0].start_ms, line.words[0].end_ms), (es, es + 200));
        assert_eq!((line.words[1].start_ms, line.words[1].end_ms), (es + 200, ee));
        prev_end = line.end_ms;
    }
}

#[test]
fn partial_song_leaves_trailing_lines_unsung() {
    let (frames, tokens) = (60usize, 6usize);
    let mut probs = vec![0.02f32; frames * tokens];
    paint(&mut probs, tokens, 5, 15, 0, 0.9);
    paint(&mut probs, tokens, 15, 25, 1, 0.85);
    let lines = vec![
        make_line(0, "Sung line", 0, 2, &[("Sung", 0, 1), ("line", 1, 2)]),
        make_line(1, "Unsung one", 2, 4, &[("Unsung", 2, 3), ("one", 3, 4)]),
        make_line(2, "Unsung two", 4, 6, &[("Unsung", 4, 5), ("two", 5, 6)]),
    ];
    let tl = decode_lyric_alignment(&LyricAttentionInput {
        probs: &probs, frames, tokens, frame_ms: 40.0, lookahead_ms: 0, blank_prob: DEFAULT_LYRIC_BLANK_PROB, lines: &lines,
    }).unwrap();
    assert!(tl.lines[0].sung && (tl.lines[0].start_ms, tl.lines[0].end_ms) == (200, 1000));
    assert!(tl.lines[1..].iter().all(|l| !l.sung && l.start_ms == 0 && l.end_ms == 0 && l.words.is_empty()));
}

#[test]
fn pure_instrumental_and_short_blip_are_rejected() {
    let (frames, tokens) = (50usize, 4usize);
    let mut probs = vec![0.03f32; frames * tokens];
    probs[10 * tokens] = 0.95;
    probs[11 * tokens + 1] = 0.95; // 2 frames < MIN_SUNG_LINE_FRAMES
    let lines = vec![make_line(0, "A", 0, 2, &[]), make_line(1, "B", 2, 4, &[])];
    let tl = decode_lyric_alignment(&LyricAttentionInput {
        probs: &probs, frames, tokens, frame_ms: 40.0, lookahead_ms: DEFAULT_LYRIC_LOOKAHEAD_MS, blank_prob: DEFAULT_LYRIC_BLANK_PROB, lines: &lines,
    }).unwrap();
    assert_eq!(tl.confidence, 0.0);
    assert!(tl.lines.iter().all(|l| !l.sung && l.start_ms == 0 && l.end_ms == 0));
}

#[test]
fn single_line_single_token_and_lookahead_clamping() {
    let mut probs = vec![0.01f32; 10];
    probs[2..8].fill(1.0005); // slight FP16 overshoot clamps cleanly to 1.0
    let lines = vec![make_line(0, "Go", 0, 1, &[("Go", 0, 1)])];
    let tl = decode_lyric_alignment(&LyricAttentionInput {
        probs: &probs, frames: 10, tokens: 1, frame_ms: 40.0, lookahead_ms: 200, blank_prob: DEFAULT_LYRIC_BLANK_PROB, lines: &lines,
    }).unwrap();
    assert_eq!((tl.confidence, tl.lines[0].sung, tl.lines[0].start_ms, tl.lines[0].end_ms), (1.0, true, 280, 400));

    let clamped = decode_lyric_alignment(&LyricAttentionInput {
        probs: &probs, frames: 10, tokens: 1, frame_ms: 40.0, lookahead_ms: DEFAULT_LYRIC_LOOKAHEAD_MS, blank_prob: DEFAULT_LYRIC_BLANK_PROB, lines: &lines,
    }).unwrap();
    assert!(!clamped.lines[0].sung && clamped.confidence == 0.0);
}

#[test]
fn empty_lines_and_strict_observed_words_without_zero_width() {
    let empty = decode_lyric_alignment(&LyricAttentionInput {
        probs: &[], frames: 10, tokens: 0, frame_ms: 40.0, lookahead_ms: 700, blank_prob: 0.20, lines: &[],
    }).unwrap();
    assert_eq!((empty.duration_ms, empty.confidence, empty.lines.len()), (400, 0.0, 0));

    // (a) Partial mid-line cutoff: 3 frames assigned to word 0 only -> omit unobserved trailing words.
    let mut cutoff_probs = vec![0.01f32; 3 * 3];
    cutoff_probs[0] = 0.90;
    cutoff_probs[3] = 0.25;
    cutoff_probs[6] = 0.25;
    let cutoff_lines = vec![make_line(0, "w0 w1 w2", 0, 3, &[("w0", 0, 1), ("w1", 1, 2), ("w2", 2, 3)])];
    let cutoff_tl = decode_lyric_alignment(&LyricAttentionInput {
        probs: &cutoff_probs, frames: 3, tokens: 3, frame_ms: 40.0, lookahead_ms: 0, blank_prob: 0.20, lines: &cutoff_lines,
    }).unwrap();
    let cl = &cutoff_tl.lines[0];
    assert!(cl.sung && (cl.start_ms, cl.end_ms) == (0, 120));
    assert_eq!(cl.words, vec![AlignedLyricWord { text: "w0".into(), start_ms: 0, end_ms: 120 }]);

    // (b) Lookahead clipping at duration_ms: trailing word clipped to [240, 240) is omitted.
    let mut clip_probs = vec![0.01f32; 6 * 3];
    for (f_lo, f_hi, tok) in [(0, 2, 0), (2, 4, 1), (4, 6, 2)] {
        paint(&mut clip_probs, 3, f_lo, f_hi, tok, 0.9);
    }
    let clip_tl = decode_lyric_alignment(&LyricAttentionInput {
        probs: &clip_probs, frames: 6, tokens: 3, frame_ms: 40.0, lookahead_ms: 120, blank_prob: 0.20, lines: &cutoff_lines,
    }).unwrap();
    let xl = &clip_tl.lines[0];
    assert!(xl.sung && (xl.start_ms, xl.end_ms) == (120, 240));
    assert_eq!(
        xl.words,
        vec![
            AlignedLyricWord { text: "w0".into(), start_ms: 120, end_ms: 200 },
            AlignedLyricWord { text: "w1".into(), start_ms: 200, end_ms: 240 },
        ]
    );
    let mut prev = xl.start_ms;
    for w in &xl.words {
        assert!(w.start_ms >= prev && w.start_ms < w.end_ms && w.end_ms <= xl.end_ms);
        prev = w.end_ms;
    }
}

#[test]
fn validation_rejects_invalid_inputs_fail_fast() {
    let lines = vec![make_line(0, "a", 0, 1, &[("a", 0, 1)])];
    let ok = LyricAttentionInput {
        probs: &[0.5; 4], frames: 4, tokens: 1, frame_ms: 40.0, lookahead_ms: 700, blank_prob: 0.20, lines: &lines,
    };
    assert!(decode_lyric_alignment(&ok).is_ok());
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { probs: &[0.1, f32::NAN, 0.1, 0.1], ..ok }), Err(LyricAlignError::NonFiniteProb(_))));
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { probs: &[0.1, f32::INFINITY, 0.1, 0.1], ..ok }), Err(LyricAlignError::NonFiniteProb(_))));
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { probs: &[-0.01, 0.5, 0.5, 0.5], ..ok }), Err(LyricAlignError::InvalidParam(_))));
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { probs: &[1.01, 0.5, 0.5, 0.5], ..ok }), Err(LyricAlignError::InvalidParam(_))));
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { frame_ms: 0.0, ..ok }), Err(LyricAlignError::InvalidParam(_))));
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { blank_prob: 1.0, ..ok }), Err(LyricAlignError::InvalidParam(_))));
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { lookahead_ms: 5_001, ..ok }), Err(LyricAlignError::InvalidParam(_))));
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { probs: &[0.5; 3], ..ok }), Err(LyricAlignError::InvalidDims(_))));
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { frames: 0, probs: &[], ..ok }), Err(LyricAlignError::InvalidDims(_))));
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { frames: MAX_LYRIC_ALIGN_FRAMES + 1, probs: &[], ..ok }), Err(LyricAlignError::LimitExceeded(_))));
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { tokens: MAX_LYRIC_ALIGN_TOKENS + 1, probs: &[], ..ok }), Err(LyricAlignError::LimitExceeded(_))));

    let bad_lines = vec![make_line(0, "a", 0, 2, &[]), make_line(1, "b", 1, 2, &[])];
    let ok2 = LyricAttentionInput { probs: &[0.5; 8], frames: 4, tokens: 2, frame_ms: 40.0, lookahead_ms: 0, blank_prob: 0.20, lines: &bad_lines };
    assert!(matches!(decode_lyric_alignment(&ok2), Err(LyricAlignError::InvalidLineSpec(_))));
    let bad_words = vec![make_line(0, "ab", 0, 2, &[("a", 0, 2), ("b", 1, 2)])];
    assert!(matches!(decode_lyric_alignment(&LyricAttentionInput { lines: &bad_words, ..ok2 }), Err(LyricAlignError::InvalidLineSpec(_))));
}
