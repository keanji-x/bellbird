use super::*;

fn plan(n: u16) -> AlignmentPlan {
    let mut p = AlignmentPlan::new();
    for i in 0..n {
        p.push(Atom {
            start: i,
            end: i + 1,
            syllables: 1,
            clause_start: i == 2,
        });
    }
    p
}

#[test]
fn four_bands_and_irregular_syllables_are_chunk_invariant() {
    let mut bytes = Vec::new();
    for (freq, len) in [(160., 14), (650., 25), (2100., 17), (5300., 20)] {
        for i in 0..len * HOP {
            let x = if i < (len - 4) * HOP {
                (i as f32 * std::f32::consts::TAU * freq / 24000.).sin()
            } else {
                0.
            };
            bytes.extend_from_slice(&((x * 20000.) as i16).to_le_bytes());
        }
    }
    for size in [2, 126, 9600, bytes.len()] {
        let mut c = ItemAlignmentCollector::new(plan(4)).unwrap();
        for chunk in bytes.chunks(size) {
            c.feed_pcm16_le(chunk);
        }
        c.feed_pcm16_le(&[]);
        for i in [0, 14, 39, 56] {
            assert!(c.odf[i] > 0.3);
        }
        let t = c.finish(|| false);
        assert_eq!(t.len(), 4);
        for (i, hop) in [0, 14, 39, 56].into_iter().enumerate() {
            assert_eq!(t[i].start_frame, hop * HOP as i32);
            assert!(t[i].end_frame > t[i].start_frame);
            if i > 0 {
                assert!(t[i - 1].end_frame <= t[i].start_frame);
                assert!(t[i - 1].span16_end <= t[i].span16_start);
            }
        }
        assert_eq!(t[3].end_frame as usize, bytes.len() / 2);
    }
}

fn voiced_pcm(samples: usize) -> Vec<u8> {
    (0..samples)
        .flat_map(|i| {
            let x = (i as f32 * std::f32::consts::TAU * 440. / 24000.).sin();
            ((x * 16000.) as i16).to_le_bytes()
        })
        .collect()
}

#[test]
fn silence_and_low_level_noise_fall_back_to_pauses() {
    for amplitude in [0i16, 32] {
        let mut c = ItemAlignmentCollector::new(plan(3)).unwrap();
        let pcm = (0..HOP * 80 + 17)
            .flat_map(|i| if i % 2 == 0 { amplitude } else { -amplitude }.to_le_bytes())
            .collect::<Vec<_>>();
        for chunk in pcm.chunks(126) {
            c.feed_pcm16_le(chunk);
        }
        assert!(c.finish(|| false).is_empty());
    }
}

#[test]
fn invalid_or_cancelled_never_returns_a_partial_list() {
    assert!(ItemAlignmentCollector::new(plan(385)).is_none());
    assert!(ItemAlignmentCollector::new(plan(0)).is_none());
    let mut p = plan(3);
    p.push(p.atoms()[0]);
    assert!(ItemAlignmentCollector::new(p).is_none());
    for len in [0, 1, 2, MAX_HOPS * HOP * 2 + 2] {
        let mut c = ItemAlignmentCollector::new(plan(3)).unwrap();
        c.feed_pcm16_le(&vec![0; len]);
        assert!(c.finish(|| false).is_empty());
    }
    let mut c = ItemAlignmentCollector::new(plan(12)).unwrap();
    c.feed_pcm16_le(&voiced_pcm(HOP * 120));
    let mut calls = 0;
    assert!(c
        .finish(|| {
            calls += 1;
            calls >= 5
        })
        .is_empty());
    assert_eq!(calls, 5);
}

#[test]
fn exact_cap_and_signed_span_bits() {
    assert!(plan(384).reliable);
    let mut p = AlignmentPlan::new();
    p.push(Atom {
        start: 0x8000,
        end: 0xffff,
        syllables: 1,
        clause_start: false,
    });
    let mut c = ItemAlignmentCollector::new(p).unwrap();
    c.feed_pcm16_le(&voiced_pcm(MAX_HOPS * HOP));
    assert_eq!(c.odf.len(), MAX_HOPS);
    assert_eq!(
        c.finish(|| false)[0].packed(),
        [0x8000ffffu32 as i32, 0, (MAX_HOPS * HOP) as i32]
    );
}

#[test]
fn final_partial_hop_keeps_exact_sample_count() {
    let mut c = ItemAlignmentCollector::new(plan(1)).unwrap();
    c.feed_pcm16_le(&voiced_pcm(11));
    c.feed_pcm16_le(&[]);
    assert_eq!(c.finish(|| false)[0].end_frame, 11);
}
