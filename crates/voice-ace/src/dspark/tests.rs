use super::*;
use voice_hal::quant::{f16_from_f32_finite, f16_to_f32};

fn mk_markov(w1: &[f32], w2: &[f32], vocab: usize, dim: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + 4 * vocab * dim);
    out.extend_from_slice(MARKOV_MAGIC);
    out.extend_from_slice(&(vocab as u32).to_le_bytes());
    out.extend_from_slice(&(dim as u32).to_le_bytes());
    for &x in w1.iter().chain(w2.iter()) { out.extend_from_slice(&f16_from_f32_finite(x).to_le_bytes()); }
    out
}

#[test]
fn markov_rope_and_ctrl_validation() {
    let bytes = mk_markov(&[1.0, 2.0, -1.0, 0.5, 0.0, 1.0, 2.0, -2.0], &[1.0, 0.0, 0.0, 1.0, 2.0, -1.0, -0.5, 1.5], 4, 2);
    let mh = MarkovHead::from_bytes(&bytes).unwrap();
    let mut out = vec![10.0f32; 4];
    mh.add_bias(0, &mut out).unwrap();
    assert_eq!(out, vec![11.0, 12.0, 10.0, 12.5]);
    assert!(mh.add_bias(4, &mut out).is_err() && MarkovHead::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    let (mut bm, mut bn) = (bytes.clone(), bytes);
    bm[0] = b'X'; (bn[16], bn[17]) = (0x00, 0x7C);
    assert!(MarkovHead::from_bytes(&bm).is_err() && MarkovHead::from_bytes(&bn).is_err());

    let (cap, ctx, n, cw) = (1104, 317, 8, 1408);
    let ctrl = dspark_draft_ctrl(ctx, cap, n).unwrap();
    assert_eq!(ctrl.len(), n * cw);
    for r in 0..n {
        let row = &ctrl[r * cw..(r + 1) * cw];
        for j in 0..DSPARK_ROPE_HALF { assert!((row[j] * row[j] + row[128 + j] * row[128 + j] - 1.0).abs() < 1e-5); }
        assert!(row[256..256 + ctx].iter().all(|&v| v == 0.0) && row[256 + ctx..256 + cap].iter().all(|&v| v == -10000.0) && row[256 + cap..256 + cap + n].iter().all(|&v| v == 0.0));
    }
    assert!(dspark_draft_ctrl(cap + 1, cap, n).is_err() && dspark_append_rope(10, 4).unwrap().len() == 4 * DSPARK_HEAD_DIM);
}

#[test]
fn rollback_gdn_state_reference_nonfinite_and_consecutive_fp16_sync() {
    const H: usize = DSPARK_GDN_HEADS;
    const D: usize = DSPARK_GDN_HEAD_DIM;
    const B: usize = DSPARK_BLOCK_SIZE;
    const C: usize = DSPARK_CONV_WIDTH;
    let (mut seed, mut prev_gdn) = (0x1234_5678u64, vec![0.0f32; GDN_LAYER_ELEMS]);
    let mut rnd = |s: f32| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (((seed >> 40) as f32 / 16_777_216.0) - 0.5) * s };
    for v in &mut prev_gdn { *v = rnd(0.2); }
    let p8: Vec<f32> = (0..P8_ELEMS).map(|_| rnd(0.5)).collect();
    let k: Vec<f32> = (0..KU_ELEMS).map(|_| rnd(0.2)).collect();
    let mut u = vec![0.0f32; KU_ELEMS];
    let (mut d, mut w, mut rates) = (vec![0.0f32; D_ELEMS], vec![0.0f32; H * B * B], vec![0.0f32; D_ELEMS]);
    for h in 0..H {
        for t in 0..B {
            rates[h * B + t] = -0.05 - 0.02 * t as f32;
            d[h * B + t] = rates[h * B..=h * B + t].iter().sum::<f32>().exp();
            for s in 0..=t { w[h * B * B + t * B + s] = rates[h * B + s + 1..=h * B + t].iter().sum::<f32>().exp(); }
        }
    }
    let (mut seq, mut cur_s) = (Vec::with_capacity(B), prev_gdn[CONV_ELEMS..].to_vec());
    for t in 0..B {
        for h in 0..H {
            let (dec, bt, so) = (rates[h * B + t].exp(), 0.3 + 0.05 * (t % 3) as f32, h * D * D);
            let kt = &k[(h * B + t) * D..(h * B + t + 1) * D];
            for j in 0..D {
                let mut proj = 0.0f32;
                for i in 0..D { cur_s[so + i * D + j] *= dec; proj += kt[i] * cur_s[so + i * D + j]; }
                let diff = bt * (rnd(0.2) - proj);
                u[(h * B + t) * D + j] = diff;
                for i in 0..D { cur_s[so + i * D + j] += kt[i] * diff; }
            }
        }
        seq.push(cur_s.clone());
    }
    let trace: Vec<f32> = p8.iter().chain(&k).chain(&u).chain(&d).chain(&w).copied().collect();
    let mut out = vec![0.0f32; GDN_LAYER_ELEMS];
    for m in 1..=B {
        rollback_gdn_state(&prev_gdn, &trace, m, 1, &mut out).unwrap();
        for r in 0..DSPARK_CONV_KERN_TAPS {
            let si = m + r;
            let exp = if si < 3 { &prev_gdn[si * C..(si + 1) * C] } else { &p8[(si - 3) * C..(si - 2) * C] };
            assert_eq!(&out[r * C..(r + 1) * C], exp);
        }
        assert!(out[CONV_ELEMS..].iter().zip(&seq[m - 1]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) < 1e-5);
    }
    let mut bad_gdn = prev_gdn.clone(); bad_gdn[0] = f32::NAN;
    let mut bad_tr = trace.clone(); bad_tr[0] = f32::INFINITY;
    assert!(rollback_gdn_state(&bad_gdn, &trace, 1, 1, &mut out).is_err());
    assert!(rollback_gdn_state(&prev_gdn, &bad_tr, 1, 1, &mut out).is_err());
    assert!(rollback_gdn_state(&prev_gdn, &trace, 0, 1, &mut out).is_err() && rollback_gdn_state(&prev_gdn, &trace, 9, 1, &mut out).is_err());
    assert!(roundtrip_f16_vec(&mut [65_520.0]).is_err() && roundtrip_f16_vec(&mut [f32::NAN]).is_err());
    // Consecutive m=1 FP16 round-trip sync (1.0 + 2^-12 then + 2^-11): no hidden FP32 drift.
    let (mut st, mut tr1) = (vec![0.0f32; GDN_LAYER_ELEMS], vec![0.0f32; TRACE_LAYER_ELEMS]);
    st[CONV_ELEMS] = 1.0;
    let (ko, uo, doff, wo) = (P8_ELEMS, P8_ELEMS + KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS + D_ELEMS);
    tr1[ko] = 1.0; tr1[doff] = 1.0; tr1[wo] = 1.0;
    tr1[uo] = 2.0f32.powi(-12);
    rollback_gdn_state(&st, &tr1, 1, 1, &mut out).unwrap();
    roundtrip_f16_vec(&mut out).unwrap();
    assert_eq!(out[CONV_ELEMS], 1.0); // 1.0 + 2^-12 rounds back to exact FP16 1.0
    st.copy_from_slice(&out);
    tr1[uo] = 2.0f32.powi(-11);
    rollback_gdn_state(&st, &tr1, 1, 1, &mut out).unwrap();
    roundtrip_f16_vec(&mut out).unwrap();
    assert_eq!(out[CONV_ELEMS], 1.0); // exact tie-to-even in FP16
}

struct FakeDspark {
    b: usize, v: usize, cap: usize, visits: usize, prefix_len: usize, kv_valid: usize,
    target_seq: Vec<usize>, draft_seq: Vec<usize>, eos_at: Option<usize>,
    draft_ov: Option<Vec<Vec<f32>>>, target_ov: Option<Vec<Vec<f32>>>, eos_ov: Option<Vec<(f32, f32)>>,
    cancel_after: Option<usize>, cancel: CancelToken, rounds: usize, single_calls: usize,
    appended: Vec<(usize, usize)>, saw_override: Vec<bool>, seen_ov_val: Vec<f32>,
    trace_val: f32, init_val: f32, nan_mode: u8,
}
impl FakeDspark {
    fn new(b: usize, v: usize, cap: usize, visits: usize, prefix_len: usize, target: Vec<usize>, draft: Vec<usize>) -> Self {
        Self { b, v, cap, visits, prefix_len, kv_valid: prefix_len, target_seq: target, draft_seq: draft, eos_at: None, draft_ov: None, target_ov: None, eos_ov: None, cancel_after: None, cancel: CancelToken::new(), rounds: 0, single_calls: 0, appended: Vec::new(), saw_override: Vec::new(), seen_ov_val: Vec::new(), trace_val: 0.0, init_val: 0.0, nan_mode: 0 }
    }
}
impl DsparkBackend for FakeDspark {
    fn block_size(&self) -> usize { self.b }
    fn vocab_size(&self) -> usize { self.v }
    fn capacity(&self) -> usize { self.cap }
    fn gdn_layers_per_shard(&self) -> usize { 1 }
    fn num_visits(&self) -> usize { self.visits }
    fn draft_logits(&mut self, pos: usize, _a: usize, _c: &CancelToken) -> Result<Vec<f32>, TtsError> {
        let mut logits = vec![-10.0f32; self.b * self.v];
        let base = pos - self.prefix_len;
        for j in 0..(self.b - 1) {
            if let Some(ref ov) = self.draft_ov {
                logits[j * self.v..(j + 1) * self.v].copy_from_slice(&ov[j]);
            } else {
                logits[j * self.v + self.draft_seq.get(base + j + 1).copied().unwrap_or(0) % self.v] = 10.0;
            }
        }
        // Row b - 1 is unused in causal next-token prediction; poison it to catch off-by-one regressions.
        let poison_tok = (self.draft_seq.get(base + self.b).copied().unwrap_or(0) + 3) % self.v;
        logits[(self.b - 1) * self.v + poison_tok] = 10.0;
        Ok(logits)
    }
    fn verify_block(&mut self, pos: usize, _toks: &[usize], ov: &[Option<&[f32]>], _c: &CancelToken) -> Result<VerifyOutput, TtsError> {
        self.rounds += 1;
        self.saw_override.push(ov.iter().any(Option::is_some));
        if let Some(Some(s)) = ov.first() { self.seen_ov_val.push(s[CONV_ELEMS]); }
        if self.cancel_after == Some(self.rounds) { self.cancel.cancel(); }
        let (base, mut logits, mut eos) = (pos - self.prefix_len, vec![-10.0f32; self.b * self.v], vec![(-10.0f32, -10.0f32); self.b]);
        for j in 0..self.b {
            if let Some(ref to) = self.target_ov { logits[j * self.v..(j + 1) * self.v].copy_from_slice(&to[j]); }
            else if self.eos_at == Some(base + j + 1) { eos[j] = (20.0, -10.0); }
            else { logits[j * self.v + self.target_seq.get(base + j + 1).copied().unwrap_or(0) % self.v] = 10.0; }
            if let Some(ref eo) = self.eos_ov { eos[j] = eo[j]; }
        }
        let mut tr = vec![0.0f32; TRACE_LAYER_ELEMS];
        if self.trace_val != 0.0 {
            let (ko, uo, doff, wo) = (P8_ELEMS, P8_ELEMS + KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS + D_ELEMS);
            tr[ko] = 1.0; tr[uo] = self.trace_val;
            for p in 0..DSPARK_BLOCK_SIZE { tr[doff + p] = 1.0; tr[wo + p * DSPARK_BLOCK_SIZE] = 1.0; }
        }
        let mut go = vec![0.0f32; GDN_LAYER_ELEMS]; go[CONV_ELEMS] = self.init_val;
        match self.nan_mode {
            1 => tr[0] = f32::NAN,
            2 => go[0] = f32::NAN,
            3 => logits[(self.b - 1) * self.v] = f32::NAN,
            4 => eos[self.b - 1].0 = f32::NAN,
            _ => {}
        }
        Ok(VerifyOutput { logits, eos_logits: eos, taps: vec![1.0; self.b * 4], gdn_outs: vec![go; self.visits], gdn_traces: vec![tr; self.visits], align_attn: None })
    }
    fn verify_single(&mut self, pos: usize, _t: usize, ov: &[Option<&[f32]>], _c: &CancelToken) -> Result<VerifySingleOutput, TtsError> {
        self.single_calls += 1;
        self.saw_override.push(ov.iter().any(Option::is_some));
        let mut logits = vec![-10.0f32; self.v];
        let step = pos - self.prefix_len + 1;
        logits[self.target_seq.get(step).copied().unwrap_or(0) % self.v] = 10.0;
        Ok(VerifySingleOutput { logits, eos_logit: (-10.0, -10.0), gdn_outs: vec![vec![0.0; GDN_LAYER_ELEMS]; self.visits], align_attn: None })
    }
    fn append_kv(&mut self, pos: usize, taps: &[f32], m: usize, _c: &CancelToken) -> Result<(), TtsError> {
        assert_eq!(taps.len(), m * 4);
        for i in 0..m { assert_eq!(pos + i, self.kv_valid, "non-contiguous single-row append"); self.kv_valid += 1; self.appended.push((pos + i, 1)); }
        Ok(())
    }
}

#[test]
fn dspark_partial_commits_tail_fp16_sync_and_stochastic_rejection() {
    let mh = MarkovHead::from_bytes(&mk_markov(&[0.0; 16], &[0.0; 16], 8, 2)).unwrap();
    let target: Vec<usize> = (0..18).map(|i| (i * 3 + 1) % 8).collect();
    let mut draft = target.clone();
    draft[4] = (draft[4] + 1) % 8; draft[11] = (draft[11] + 2) % 8;
    let greedy = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };

    // depth=1 (6 visits) & depth=2 (8 visits) + EOS + Cancel + max_tokens overflow guard.
    for visits in [6, 8] {
        let mut f = FakeDspark::new(8, 8, 64, visits, 4, target.clone(), draft.clone());
        let c = f.cancel.clone();
        let mut prog = Vec::new();
        let res = generate_dspark_in_memory(&mut f, &mh, 4, target[0], vec![vec![0.0; GDN_LAYER_ELEMS]; visits], target.len(), 7, greedy, Some(&mut |a, b| prog.push((a, b))), &c).unwrap();
        assert_eq!(res.tokens, target);
        assert!(res.stats.rollbacks >= 1 && f.saw_override.iter().any(|&x| x));
        assert_eq!(f.appended.len() + 1, target.len());
        assert_eq!(prog.last().copied(), Some((target.len(), target.len())));
    }
    // Exact partial m=1..=8 commit coverage against strict append_seq=1 tracker.
    for m in 1..=8 {
        let t8: Vec<usize> = (0..10).collect();
        let mut d8 = t8.clone();
        if m < 8 { d8[m] = (d8[m] + 1) % 8; }
        let mut f = FakeDspark::new(8, 8, 32, 6, 4, t8.clone(), d8);
        let c = f.cancel.clone();
        let mut p = vec![0.0f32; GDN_LAYER_ELEMS]; p[CONV_ELEMS] = 1.0;
        f.trace_val = 2.0f32.powi(-12);
        let _ = generate_dspark_in_memory(&mut f, &mh, 4, t8[0], vec![p; 6], 10, 1, greedy, None, &c).unwrap();
        assert_eq!(f.kv_valid, 4 + 9);
        if m < 8 { assert!(f.seen_ov_val.iter().all(|&v| v == 1.0)); }
    }
    // Capacity tail fallback: prefix=8, cap=16, b=8, max_tokens=8 with m=1 never truncates and skips append_kv during tail.
    let t_tail = vec![0, 1, 2, 3, 4, 5, 6, 7];
    let mut d_tail = t_tail.clone(); d_tail[1] = 7; // force m=1 at pos=8
    let mut ft = FakeDspark::new(8, 8, 16, 6, 8, t_tail.clone(), d_tail);
    let ct = ft.cancel.clone();
    let rt = generate_dspark_in_memory(&mut ft, &mh, 8, 0, vec![vec![0.0; GDN_LAYER_ELEMS]; 6], 8, 5, greedy, None, &ct).unwrap();
    assert_eq!((rt.tokens, rt.stats.tail_steps, ft.appended.as_slice(), ft.saw_override.as_slice()), (t_tail, 6, [(8, 1)].as_slice(), [false, true, false, false, false, false, false].as_slice()));
    // Branch-independent finiteness: NaN in unchosen trace/out/later-slot fails before progress/append.
    for (nm, dr) in [(1, target.clone()), (2, draft.clone()), (3, draft.clone()), (4, draft.clone())] {
        let mut fnan = FakeDspark::new(8, 8, 64, 6, 4, target.clone(), dr);
        fnan.nan_mode = nm;
        let (cn, mut pc) = (fnan.cancel.clone(), 0usize);
        assert!(generate_dspark_in_memory(&mut fnan, &mh, 4, target[0], vec![vec![0.0; GDN_LAYER_ELEMS]; 6], 10, 1, greedy, Some(&mut |_, _| pc += 1), &cn).is_err());
        assert_eq!((pc, fnan.appended.len()), (1, 0), "nan_mode={nm} leaked progress/append");
    }
    // max_tokens = usize::MAX fails fast before allocation.
    let mut fo = FakeDspark::new(8, 8, 16, 6, 8, vec![0], vec![0]);
    let co = fo.cancel.clone();
    assert!(generate_dspark_in_memory(&mut fo, &mh, 8, 0, vec![vec![0.0; GDN_LAYER_ELEMS]; 6], usize::MAX, 1, greedy, None, &co).is_err());

    // EOS at step 5 & cancel after round 1.
    let mut fe = FakeDspark::new(8, 8, 64, 6, 4, target.clone(), target.clone());
    fe.eos_at = Some(5);
    let ce = fe.cancel.clone();
    let mut prog = Vec::new();
    let mut on_prog = |cur: usize, tot: usize| prog.push((cur, tot));
    assert_eq!(generate_dspark_in_memory(&mut fe, &mh, 4, target[0], vec![vec![0.0; GDN_LAYER_ELEMS]; 6], target.len(), 7, greedy, Some(&mut on_prog), &ce).unwrap().tokens, target[..5]);
    assert_eq!(prog.last().copied(), Some((5, 5)));

    // Single-step tail early EOS emits final reconciled (len, len) progress.
    struct SingleEosBackend(FakeDspark);
    impl DsparkBackend for SingleEosBackend {
        fn block_size(&self) -> usize { self.0.block_size() }
        fn vocab_size(&self) -> usize { self.0.vocab_size() }
        fn capacity(&self) -> usize { self.0.capacity() }
        fn gdn_layers_per_shard(&self) -> usize { self.0.gdn_layers_per_shard() }
        fn num_visits(&self) -> usize { self.0.num_visits() }
        fn draft_logits(&mut self, pos: usize, a: usize, c: &CancelToken) -> Result<Vec<f32>, TtsError> { self.0.draft_logits(pos, a, c) }
        fn verify_block(&mut self, pos: usize, toks: &[usize], ov: &[Option<&[f32]>], c: &CancelToken) -> Result<VerifyOutput, TtsError> { self.0.verify_block(pos, toks, ov, c) }
        fn verify_single(&mut self, pos: usize, t: usize, ov: &[Option<&[f32]>], c: &CancelToken) -> Result<VerifySingleOutput, TtsError> {
            let mut out = self.0.verify_single(pos, t, ov, c)?;
            out.eos_logit = (20.0, -10.0);
            Ok(out)
        }
        fn append_kv(&mut self, pos: usize, taps: &[f32], m: usize, c: &CancelToken) -> Result<(), TtsError> { self.0.append_kv(pos, taps, m, c) }
    }
    let mut fse = SingleEosBackend(FakeDspark::new(8, 8, 12, 6, 4, target.clone(), target.clone()));
    let cse = fse.0.cancel.clone();
    let mut s_prog = Vec::new();
    let mut on_s_prog = |cur: usize, tot: usize| s_prog.push((cur, tot));
    // prefix=4, cap=12, block_size=8: pos=4, 4+8=12 <= 12 -> runs verify_block; use prefix=5 so pos+8=13 > 12 -> verify_single!
    fse.0.prefix_len = 5;
    let res_se = generate_dspark_in_memory(&mut fse, &mh, 5, target[0], vec![vec![0.0; GDN_LAYER_ELEMS]; 6], 6, 7, greedy, Some(&mut on_s_prog), &cse).unwrap();
    assert_eq!(fse.0.single_calls, 2);
    assert_eq!(res_se.tokens.len(), 2); // first token + 1 accepted before step=2 unmasks EOS
    assert_eq!(s_prog.last().copied(), Some((2, 2)));
    let mut fc = FakeDspark::new(8, 8, 64, 6, 4, target.clone(), draft);
    fc.cancel_after = Some(1);
    let cc = fc.cancel.clone();
    assert_eq!(generate_dspark_in_memory(&mut fc, &mh, 4, target[0], vec![vec![0.0; GDN_LAYER_ELEMS]; 6], target.len(), 7, greedy, None, &cc).unwrap_err(), TtsError::Cancelled);

    // Genuine 2-support stochastic rejection: overlapping logits, rep_penalty sensitivity, and residual != direct p.
    let mh2 = MarkovHead::from_bytes(&mk_markov(&[0.0; 4], &[0.0; 4], 2, 2)).unwrap();
    let stoch = SampleParams { temperature: 1.0, top_k: 2, top_p: 1.0, rep_penalty: 1.5, rep_window: 4 };
    assert!(sampling_probs(vec![f32::NAN, 0.0], &[], &stoch).is_err());
    assert!(sampling_probs(vec![f32::NEG_INFINITY, f32::NEG_INFINITY], &[], &stoch).is_err());
    assert_eq!(sampling_probs(vec![0.0, f32::NEG_INFINITY], &[], &stoch).unwrap(), vec![1.0, 0.0]);
    let p_nopen = sampling_probs(vec![1.2, 0.4], &[0], &SampleParams { rep_penalty: 1.0, ..stoch }).unwrap();
    let q_ov = sampling_probs(vec![1.2, 0.4], &[0], &stoch).unwrap();
    let p_ov = sampling_probs(vec![0.1, 1.4, -20.0, -20.0], &[0], &stoch).unwrap();
    assert!(q_ov.iter().filter(|&&x| x > 0.05).count() >= 2 && p_ov.iter().filter(|&&x| x > 0.05).count() >= 2);
    assert!((q_ov[0] - p_nopen[0]).abs() > 0.05); // rep_penalty=1.5 measurably shifts distribution
    let dis_seed = (0u64..1024).find(|&s| {
        let (mut s1, mut s2) = (s, s);
        sample_weights(&p_ov, 1.0, &mut s1) != sample_residual(&p_ov, &q_ov, &mut s2)
    }).expect("expected seed where direct p and residual(p-q) disagree");
    let (mut s1, mut s2) = (dis_seed, dis_seed);
    assert_ne!(sample_weights(&p_ov, 1.0, &mut s1), sample_residual(&p_ov, &q_ov, &mut s2));
    // EOS-only residual mass: target adds EOS mass where draft has 0; stop cleanly and verify exact (pos, m) appends.
    let mut fs = FakeDspark::new(8, 2, 32, 6, 4, vec![0; 10], vec![0; 10]);
    fs.draft_ov = Some(vec![vec![1.2, 0.4]; 7]);
    fs.target_ov = Some(vec![vec![1.2, 0.4]; 8]);
    fs.eos_ov = Some(vec![(-20.0, -20.0), (20.0, -20.0), (20.0, -20.0), (20.0, -20.0), (20.0, -20.0), (20.0, -20.0), (20.0, -20.0), (20.0, -20.0)]);
    fs.target_ov.as_mut().unwrap()[1] = vec![-20.0, -20.0];
    let cs = fs.cancel.clone();
    let rs = generate_dspark_in_memory(&mut fs, &mh2, 4, 0, vec![vec![0.0; GDN_LAYER_ELEMS]; 6], 6, 3, stoch, None, &cs).unwrap();
    assert!(rs.tokens.len() == 2 && rs.tokens[0] == 0);
    assert_eq!(fs.appended, vec![(4, 1), (5, 1)]);
}

// Independent scalar IEEE-754 oracle for rollback_gdn_state (never calls optimized kernel).
fn rollback_gdn_scalar_oracle(
    prev_gdn: &[f32],
    gdn_trace: &[f32],
    accepted_m: usize,
    gdn_layers: usize,
    roundtrip_f16: bool,
) -> Vec<f32> {
    const H: usize = DSPARK_GDN_HEADS;
    const D: usize = DSPARK_GDN_HEAD_DIM;
    const B: usize = DSPARK_BLOCK_SIZE;
    const C: usize = DSPARK_CONV_WIDTH;
    let p_idx = accepted_m - 1;
    let mut out = vec![0.0f32; prev_gdn.len()];
    for layer in 0..gdn_layers {
        let (gb, tb) = (layer * GDN_LAYER_ELEMS, layer * TRACE_LAYER_ELEMS);
        let (prev_conv, prev_state) = prev_gdn[gb..gb + GDN_LAYER_ELEMS].split_at(CONV_ELEMS);
        let (out_conv, out_state) = out[gb..gb + GDN_LAYER_ELEMS].split_at_mut(CONV_ELEMS);
        let p8 = &gdn_trace[tb..tb + P8_ELEMS];
        let k_t = &gdn_trace[tb + P8_ELEMS..tb + P8_ELEMS + KU_ELEMS];
        let u_t = &gdn_trace[tb + P8_ELEMS + KU_ELEMS..tb + P8_ELEMS + 2 * KU_ELEMS];
        let d_t = &gdn_trace[tb + P8_ELEMS + 2 * KU_ELEMS..tb + P8_ELEMS + 2 * KU_ELEMS + D_ELEMS];
        let w_t = &gdn_trace[tb + P8_ELEMS + 2 * KU_ELEMS + D_ELEMS..tb + TRACE_LAYER_ELEMS];
        for r in 0..DSPARK_CONV_KERN_TAPS {
            let si = accepted_m + r;
            let src = if si < DSPARK_CONV_KERN_TAPS {
                &prev_conv[si * C..(si + 1) * C]
            } else {
                &p8[(si - DSPARK_CONV_KERN_TAPS) * C..(si - DSPARK_CONV_KERN_TAPS + 1) * C]
            };
            out_conv[r * C..(r + 1) * C].copy_from_slice(src);
        }
        for h in 0..H {
            let (damp, kh, s_off) = (d_t[h * B + p_idx], h * B * D, h * D * D);
            let w_row = &w_t[h * B * B + p_idx * B..h * B * B + p_idx * B + accepted_m];
            for i in 0..D {
                for j in 0..D {
                    let mut acc = prev_state[s_off + i * D + j] * damp;
                    for (t, &wt) in w_row.iter().enumerate() {
                        let kw_ti = k_t[kh + t * D + i] * wt;
                        acc += kw_ti * u_t[kh + t * D + j];
                    }
                    out_state[s_off + i * D + j] = acc;
                }
            }
        }
    }
    if roundtrip_f16 {
        for v in &mut out {
            *v = f16_to_f32(f16_from_f32_finite(*v));
        }
    }
    out
}

#[test]
fn neon_and_parallel_helpers_edge_cases_and_exactness() {
    // 1. roundtrip_f16_vec edge cases + tail lengths (0..19)
    let edge_ok: Vec<f32> = vec![
        0.0, -0.0, 65_504.0, -65_504.0, 65_519.996, -65_519.996,
        1.0 + 2.0f32.powi(-12), 1.0 + 3.0 * 2.0f32.powi(-12),
        0.5 * 2.0f32.powi(-24), -0.5 * 2.0f32.powi(-24),
        2.0f32.powi(-24), 1.5 * 2.0f32.powi(-24),
        2.5 * 2.0f32.powi(-24), 3.5 * 2.0f32.powi(-24),
        1023.5 * 2.0f32.powi(-24), f32::MIN_POSITIVE, -f32::MIN_POSITIVE,
        -1.5e-5, std::f32::consts::PI,
    ];
    for len in 0..=edge_ok.len() {
        let mut got = edge_ok[..len].to_vec();
        roundtrip_f16_vec(&mut got).unwrap();
        let mut copied = vec![0.0f32; len];
        copy_roundtrip_f16_slice(&edge_ok[..len], &mut copied).unwrap();
        for (i, &src) in edge_ok[..len].iter().enumerate() {
            let exp = f16_to_f32(f16_from_f32_finite(src));
            assert_eq!(got[i].to_bits(), exp.to_bits(), "len={len} i={i} src={src}");
            assert_eq!(copied[i].to_bits(), exp.to_bits(), "copy len={len} i={i} src={src}");
        }
    }
    for bad in [65_520.0f32, -65_520.0, 70_000.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for idx in [0usize, 3, 4, 7, 8, 9] {
            let mut v = vec![1.0f32; 11];
            v[idx] = bad;
            assert!(roundtrip_f16_vec(&mut v).is_err(), "bad={bad} idx={idx}");
        }
    }
    // 2. Large multi-threaded MarkovHead::add_bias (vocab=2048 triggers run_scoped_chunks)
    //    vs independent scalar reference oracle (draft bias only; SIMD reduction allows tiny ULP drift).
    let (vocab, dim) = (2048usize, 256usize);
    let mut seed = 0xCAFE_BABEu64;
    let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (((seed >> 40) as f32 / 16_777_216.0) - 0.5) * 0.5 };
    let w1: Vec<f32> = (0..vocab * dim).map(|_| rnd()).collect();
    let w2: Vec<f32> = (0..vocab * dim).map(|_| rnd()).collect();
    let mh = MarkovHead::from_bytes(&mk_markov(&w1, &w2, vocab, dim)).unwrap();
    let mut out = vec![0.25f32; vocab];
    let pool = OverlappedWorkerPool::new("dspark-cpu", 3);
    mh.add_bias_with_pool(17, &mut out, Some(&pool)).unwrap();
    let w1_ref: Vec<f32> = mh.w1_f16[17 * dim..18 * dim].iter().map(|&h| f16_to_f32(h)).collect();
    for (v, (&got, w2r)) in out.iter().zip(mh.w2_f16.chunks_exact(dim)).enumerate() {
        let mut acc = 0.0f32;
        for j in 0..dim { acc += w1_ref[j] * f16_to_f32(w2r[j]); }
        let exp = 0.25f32 + acc;
        let tol = if voice_hal::has_arm_fp16() {
            2e-2 + 2e-2 * exp.abs()
        } else {
            1e-5 + 1e-5 * exp.abs()
        };
        assert!((got - exp).abs() <= tol, "markov v={v} got={got} exp={exp} tol={tol}");
    }
    // Verify inline pool=None matches pool=Some bit-for-bit.
    let mut out_inline = vec![0.25f32; vocab];
    mh.add_bias(17, &mut out_inline).unwrap();
    assert_eq!(out, out_inline);

    // 3. Bit-exact GDN rollback vs independent scalar oracle on randomized inputs (m=1..=8)
    //    and multi-visit parallel fused FP16 rollback.
    let mut prev_a = vec![vec![0.0f32; GDN_LAYER_ELEMS]; 4];
    let mut traces = vec![vec![0.0f32; TRACE_LAYER_ELEMS]; 4];
    for vi in 0..4 {
        for x in &mut prev_a[vi] { *x = f16_to_f32(f16_from_f32_finite(rnd())); }
        for x in &mut traces[vi] { *x = rnd() * 0.25; }
    }
    let mut scratch = vec![vec![0.0f32; GDN_LAYER_ELEMS]; 4];
    let mut single_out = vec![0.0f32; GDN_LAYER_ELEMS];
    for m in [1usize, 3, 8] {
        rollback_gdn_state(&prev_a[0], &traces[0], m, 1, &mut single_out).unwrap();
        let oracle = rollback_gdn_scalar_oracle(&prev_a[0], &traces[0], m, 1, false);
        for (idx, (&g, &e)) in single_out.iter().zip(&oracle).enumerate() {
            assert_eq!(g.to_bits(), e.to_bits(), "raw rollback bit mismatch m={m} idx={idx} g={g} e={e}");
        }
    }
    let oracle_fused: Vec<Vec<f32>> = (0..4)
        .map(|vi| rollback_gdn_scalar_oracle(&prev_a[vi], &traces[vi], 3, 1, true))
        .collect();
    rollback_gdn_states_parallel(&mut prev_a, &traces, 3, 1, &mut scratch, true, Some(&pool)).unwrap();
    for vi in 0..4 {
        for (idx, (&g, &e)) in prev_a[vi].iter().zip(&oracle_fused[vi]).enumerate() {
            assert_eq!(g.to_bits(), e.to_bits(), "fused rollback bit mismatch vi={vi} idx={idx} g={g} e={e}");
        }
    }

    // 4. Astra's FMA-vs-separate-mul-add counterexample:
    //    m=1, prev=-0.5, damp=1.0, k=800/1024, w=819/1024, u=821/1024.
    let mut ce_prev = vec![0.0f32; GDN_LAYER_ELEMS];
    let mut ce_tr = vec![0.0f32; TRACE_LAYER_ELEMS];
    ce_prev[CONV_ELEMS] = -0.5;
    let (ko, uo, doff, wo) = (P8_ELEMS, P8_ELEMS + KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS + D_ELEMS);
    ce_tr[ko] = 800.0 / 1024.0;
    ce_tr[wo] = 819.0 / 1024.0;
    ce_tr[uo] = 821.0 / 1024.0;
    ce_tr[doff] = 1.0;
    let ce_oracle_raw = rollback_gdn_scalar_oracle(&ce_prev, &ce_tr, 1, 1, false);
    let ce_oracle_f16 = rollback_gdn_scalar_oracle(&ce_prev, &ce_tr, 1, 1, true);
    rollback_gdn_state(&ce_prev, &ce_tr, 1, 1, &mut single_out).unwrap();
    assert_eq!(single_out[CONV_ELEMS].to_bits(), ce_oracle_raw[CONV_ELEMS].to_bits());
    let mut ce_prev_v = vec![ce_prev];
    let mut ce_scratch_v = vec![vec![0.0f32; GDN_LAYER_ELEMS]];
    rollback_gdn_states_parallel(&mut ce_prev_v, &[ce_tr], 1, 1, &mut ce_scratch_v, true, None).unwrap();
    assert_eq!(ce_prev_v[0][CONV_ELEMS].to_bits(), ce_oracle_f16[CONV_ELEMS].to_bits());
}

#[test]
fn causal_row0_alignment_uses_row0_and_ignores_last_row() {
    struct RecordingDraftBackend {
        seen_verify_tokens: Vec<Vec<usize>>,
    }
    impl DsparkBackend for RecordingDraftBackend {
        fn block_size(&self) -> usize { 8 }
        fn vocab_size(&self) -> usize { 8 }
        fn capacity(&self) -> usize { 32 }
        fn gdn_layers_per_shard(&self) -> usize { 1 }
        fn num_visits(&self) -> usize { 1 }
        fn draft_logits(&mut self, _pos: usize, _anchor: usize, _c: &CancelToken) -> Result<Vec<f32>, TtsError> {
            let mut logits = vec![-10.0f32; 8 * 8];
            // Row 0 predicts block_toks[1] = 5; rows 1..6 predict 2; row 7 is poisoned to 7 and MUST be ignored.
            logits[5] = 10.0;
            for r in 1..7 {
                logits[r * 8 + 2] = 10.0;
            }
            logits[7 * 8 + 7] = 10.0;
            Ok(logits)
        }
        fn verify_block(&mut self, _pos: usize, toks: &[usize], _ov: &[Option<&[f32]>], _c: &CancelToken) -> Result<VerifyOutput, TtsError> {
            self.seen_verify_tokens.push(toks.to_vec());
            let mut logits = vec![-10.0f32; 8 * 8];
            let expected = [5usize, 2, 2, 2, 2, 2, 2, 3];
            for (slot, &tok) in expected.iter().enumerate() {
                logits[slot * 8 + tok] = 10.0;
            }
            Ok(VerifyOutput {
                logits,
                eos_logits: vec![(-10.0, -10.0); 8],
                taps: vec![1.0; 8 * 4],
                gdn_outs: vec![vec![0.0; GDN_LAYER_ELEMS]],
                gdn_traces: vec![vec![0.0; TRACE_LAYER_ELEMS]],
                align_attn: None,
            })
        }
        fn verify_single(&mut self, _pos: usize, _tok: usize, _ov: &[Option<&[f32]>], _c: &CancelToken) -> Result<VerifySingleOutput, TtsError> {
            unreachable!("unexpected tail step")
        }
        fn append_kv(&mut self, _pos: usize, _taps: &[f32], m: usize, _c: &CancelToken) -> Result<(), TtsError> {
            assert_eq!(m, 8);
            Ok(())
        }
    }
    let mh = MarkovHead::from_bytes(&mk_markov(&[0.0; 16], &[0.0; 16], 8, 2)).unwrap();
    let mut be = RecordingDraftBackend { seen_verify_tokens: Vec::new() };
    let greedy = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };
    let res = generate_dspark_in_memory(
        &mut be, &mh, 4, 1, vec![vec![0.0; GDN_LAYER_ELEMS]], 9, 42, greedy, None, &CancelToken::new(),
    ).unwrap();
    assert_eq!(be.seen_verify_tokens, vec![vec![1, 5, 2, 2, 2, 2, 2, 2]]);
    assert_eq!(res.tokens, vec![1, 5, 2, 2, 2, 2, 2, 2, 3]);
    assert_eq!((res.stats.rounds, res.stats.accepted, res.stats.rollbacks), (1, 7, 0));
}

#[test]
fn worker_pool_repeated_dispatch_and_zero_worker_fallback() {
    for extra in [0usize, 3usize] {
        let pool = OverlappedWorkerPool::new("dspark-cpu", extra);
        for iter in 0..200usize {
            let n = (iter % 17) + 1;
            let sums: Vec<std::sync::atomic::AtomicUsize> =
                (0..n).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
            pool.dispatch(n, &|idx| {
                sums[idx].fetch_add(idx + iter + 1, std::sync::atomic::Ordering::Relaxed);
            });
            for (i, s) in sums.iter().enumerate() {
                assert_eq!(s.load(std::sync::atomic::Ordering::Relaxed), i + iter + 1);
            }
        }
        pool.dispatch(0, &|_| panic!("must not run on empty dispatch"));
    }
}

#[test]
fn dspark_session_incremental_stepping_is_bit_identical_to_monolithic() {
    let mh = MarkovHead::from_bytes(&mk_markov(&[0.0; 16], &[0.0; 16], 8, 2)).unwrap();
    let target: Vec<usize> = (0..64).map(|i| (i * 5 + 1) % 8).collect();
    let mut draft = target.clone();
    for i in [5usize, 13, 21, 30, 44, 57] {
        draft[i] = (draft[i] + 2) % 8;
    }
    let stoch = SampleParams { temperature: 0.9, top_k: 4, top_p: 0.95, rep_penalty: 1.15, rep_window: 8 };
    let greedy = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };

    for params in [greedy, stoch] {
        let mut be_mono = FakeDspark::new(8, 8, 128, 6, 8, target.clone(), draft.clone());
        let c_mono = be_mono.cancel.clone();
        let mut mono_prog = Vec::new();
        let mono = generate_dspark_in_memory_with_override(
            &mut be_mono, &mh, 8, target[0], vec![vec![0.0; GDN_LAYER_ELEMS]; 6], false, 64, 99, params,
            Some(&mut |a, b| mono_prog.push((a, b))), &c_mono,
        ).unwrap();

        let mut be_inc = FakeDspark::new(8, 8, 128, 6, 8, target.clone(), draft.clone());
        let c_inc = be_inc.cancel.clone();
        let mut inc_prog = Vec::new();
        let mut sess = DsparkSession::new(
            &be_inc, &mh, 8, target[0], vec![vec![0.0; GDN_LAYER_ELEMS]; 6], false, 64, 99,
        ).unwrap();
        assert!(!sess.is_finished());
        let d1 = sess.step_until(&mut be_inc, &mh, 20, params, Some(&mut |a, b| inc_prog.push((a, b))), None, &c_inc).unwrap();
        assert!(!d1 && !sess.is_finished() && sess.tokens().len() >= 20);
        let d2 = sess.step_until(&mut be_inc, &mh, 40, params, Some(&mut |a, b| inc_prog.push((a, b))), None, &c_inc).unwrap();
        assert!(!d2 && !sess.is_finished() && sess.tokens().len() >= 40);
        let d3 = sess.step_until(&mut be_inc, &mh, 64, params, Some(&mut |a, b| inc_prog.push((a, b))), None, &c_inc).unwrap();
        assert!(d3 && sess.is_finished());
        let inc = sess.into_result();

        assert_eq!(inc.tokens, mono.tokens);
        assert_eq!(inc.stats, mono.stats);
        assert_eq!(inc_prog, mono_prog);
        assert_eq!(be_inc.appended, be_mono.appended);
    }
}

fn sampling_probs_reference_full_sort(
    mut scores: Vec<f32>,
    history: &[usize],
    params: &SampleParams,
) -> Result<Vec<f32>, TtsError> {
    params.validate()?;
    let mut probs = vec![0.0f32; scores.len()];
    if scores.is_empty() {
        return Ok(probs);
    }
    if scores.iter().any(|v| v.is_nan() || *v == f32::INFINITY) {
        return Err(invalid("non-finite logit in sampling_probs"));
    }
    let pen = params.rep_penalty.max(1e-6);
    for &i in history.iter().rev().take(params.rep_window) {
        if let Some(v) = scores.get_mut(i) {
            if v.is_finite() {
                *v = if *v < 0.0 { *v * pen } else { *v / pen };
            }
        }
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
    let max = scores[order[0]];
    if !max.is_finite() {
        return Err(invalid("no finite logits to sample"));
    }
    if params.temperature <= 0.0 {
        probs[order[0]] = 1.0;
        return Ok(probs);
    }
    let k = params.top_k.clamp(1, scores.len());
    order.truncate(k);
    let (mut total, mut sum, mut cutoff) = (0.0f32, 0.0f32, 0usize);
    for &i in &order {
        scores[i] = ((scores[i] - max) / params.temperature).exp();
        total += scores[i];
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(invalid("invalid softmax normalizer"));
    }
    for (idx, &i) in order.iter().enumerate() {
        sum += scores[i];
        cutoff = idx + 1;
        if sum >= total * params.top_p {
            break;
        }
    }
    let inv = 1.0 / sum;
    for &i in &order[..cutoff] {
        probs[i] = scores[i] * inv;
    }
    Ok(probs)
}

#[test]
fn sampling_probs_threshold_prefilter_is_bit_exact_vs_full_sort() {
    let assert_bit_eq = |scores: Vec<f32>, history: &[usize], params: SampleParams, label: &str| {
        let got = sampling_probs(scores.clone(), history, &params);
        let exp = sampling_probs_reference_full_sort(scores, history, &params);
        match (got, exp) {
            (Ok(g), Ok(e)) => {
                assert_eq!(g.len(), e.len(), "{label}: len mismatch");
                for (i, (&gv, &ev)) in g.iter().zip(&e).enumerate() {
                    assert_eq!(gv.to_bits(), ev.to_bits(), "{label}: i={i} got={gv} exp={ev}");
                }
            }
            (Err(_), Err(_)) => {}
            (g, e) => panic!("{label}: result mismatch got={g:?} exp={e:?}"),
        }
    };

    // Edge cases: empty, single, signed zero tie, exact ties, -Inf masking, all -Inf, NaN, +Inf,
    // rep_penalty overflow, very negative finite values (thr underflows to -Inf).
    let base_p = SampleParams { temperature: 0.8, top_k: 4, top_p: 0.9, rep_penalty: 1.2, rep_window: 8 };
    let greedy_p = SampleParams { temperature: 0.0, top_k: 4, top_p: 0.9, rep_penalty: 1.0, rep_window: 8 };
    assert_bit_eq(vec![], &[], base_p, "empty");
    assert_bit_eq(vec![0.0], &[], base_p, "single");
    assert_bit_eq(vec![-0.0, 0.0], &[], greedy_p, "signed_zero_greedy");
    assert_bit_eq(vec![-0.0, 0.0, -10.0, -10.0], &[], SampleParams { top_k: 2, ..base_p }, "signed_zero_stoch");
    assert_bit_eq(vec![2.0; 16], &[0, 3, 7], SampleParams { top_k: 5, ..base_p }, "flat_ties");
    assert_bit_eq(vec![5.0, f32::NEG_INFINITY, 4.9, f32::NEG_INFINITY, 4.8], &[], SampleParams { top_k: 4, ..base_p }, "neg_inf_mask");
    assert_bit_eq(vec![f32::NEG_INFINITY; 8], &[], base_p, "all_neg_inf");
    assert_bit_eq(vec![f32::NEG_INFINITY; 8], &[], greedy_p, "all_neg_inf_greedy");
    assert_bit_eq(vec![1.0, f32::NAN, 0.0], &[], base_p, "nan_err");
    assert_bit_eq(vec![1.0, f32::INFINITY, 0.0], &[], base_p, "pos_inf_err");
    assert_bit_eq(vec![1e35, 1.0, 2.0], &[0], SampleParams { rep_penalty: 1e-6, ..base_p }, "rep_pen_overflow");
    assert_bit_eq(
        vec![-3.4e38, -3.4e38 + 1e31, -3.4e38, f32::NEG_INFINITY],
        &[],
        SampleParams { temperature: 1e37, top_k: 2, ..base_p },
        "thr_underflow",
    );
    assert_bit_eq(vec![1e20, 1e20, 1e20 - 1e12, 0.0], &[], SampleParams { top_k: 2, ..base_p }, "thr_equals_max");
    assert_bit_eq(vec![10.0, 0.0, 0.0, 0.0, 0.0], &[], SampleParams { temperature: 0.5, top_k: 3, ..base_p }, "fallback_lt_k");

    // Randomized fuzz across sharp, flat, tied, and -Inf-masked distributions.
    let mut seed = 0xDEAD_BEEF_9999u64;
    let mut next_u = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };
    for case in 0..48usize {
        let len = match case % 4 {
            0 => 19,
            1 => 128,
            2 => 513,
            _ => 2048,
        };
        let mut scores = vec![0.0f32; len];
        let mode = case % 5;
        for (i, v) in scores.iter_mut().enumerate() {
            let u = ((next_u() >> 40) as f32) / 16_777_216.0;
            *v = match mode {
                0 => (u - 0.5) * 40.0,                          // sharp
                1 => (u - 0.5) * 0.2,                           // flat
                2 => ((next_u() % 5) as f32) * 0.5 - 1.0,       // heavy ties
                3 => if i % 3 == 0 { f32::NEG_INFINITY } else { (u - 0.5) * 20.0 }, // masked
                _ => if i == len / 2 { 15.0 } else { -20.0 + u * 2.0 }, // single spike
            };
        }
        let hist_len = (next_u() % 12) as usize;
        let history: Vec<usize> = (0..hist_len).map(|_| (next_u() as usize) % len).collect();
        let temp = match case % 4 {
            0 => 0.0,
            1 => 0.35,
            2 => 0.9,
            _ => 1.5,
        };
        let top_k = match case % 5 {
            0 => 1,
            1 => 5,
            2 => 20,
            3 => 50,
            _ => len + 4,
        };
        let top_p = if case % 3 == 0 { 0.8 } else { 0.95 };
        let rep_penalty = if case % 2 == 0 { 1.0 } else { 1.35 };
        let params = SampleParams { temperature: temp, top_k, top_p, rep_penalty, rep_window: 10 };
        assert_bit_eq(scores, &history, params, &format!("fuzz_{case}"));
    }
}

#[test]
fn plan_dspark_worker_masks_respects_cluster_safety() {
    use voice_hal::plan_big_core_worker_masks;
    // SM8750: 2 Prime [6,7] + 6 Perf [0..=5] -> workers 0,1 steer to Prime, worker 2 to Perf.
    let sm8750_masks = plan_big_core_worker_masks(&[0, 1, 2, 3, 4, 5, 6, 7], &[6, 7], &[0, 1, 2, 3, 4, 5], 3);
    assert_eq!(sm8750_masks, vec![vec![6, 7], vec![6, 7], vec![0, 1, 2, 3, 4, 5]]);
    assert!(sm8750_masks.iter().all(|m| m.len() >= 2));

    // Tri-cluster with single Prime [7]: never pins multiple threads onto one core.
    let sm8650_masks = plan_big_core_worker_masks(&[2, 3, 4, 5, 6, 7], &[7], &[2, 3, 4, 5, 6], 3);
    assert_eq!(sm8650_masks, vec![vec![2, 3, 4, 5, 6]; 3]);

    // Single-core or empty non_little or 0 workers -> empty masks (no-op).
    assert!(plan_big_core_worker_masks(&[0], &[0], &[], 3).is_empty());
    assert!(plan_big_core_worker_masks(&[], &[], &[], 3).is_empty());
    assert!(plan_big_core_worker_masks(&[0, 1, 2, 3], &[2, 3], &[0, 1], 0).is_empty());
}

#[test]
fn dispatch_overlapped_runs_concurrently_and_preserves_error_and_panic_safety() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    // 1. True overlap when workers are active.
    let pool = OverlappedWorkerPool::new("dspark-cpu", 3);
    if pool.num_extra_workers() > 0 {
        let worker_started = AtomicBool::new(false);
        let caller_entered = AtomicBool::new(false);
        let overlapped = AtomicBool::new(false);
        let done_count = AtomicUsize::new(0);
        let false_err = AtomicBool::new(false);

        let res: Option<Result<usize, TtsError>> = pool.dispatch_overlapped(
            6,
            &|_| {
                worker_started.store(true, Ordering::Release);
                let deadline = Instant::now() + Duration::from_millis(500);
                while !caller_entered.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                if caller_entered.load(Ordering::Acquire) {
                    overlapped.store(true, Ordering::Release);
                }
                done_count.fetch_add(1, Ordering::Relaxed);
            },
            &|| false_err.load(Ordering::Acquire),
            || {
                caller_entered.store(true, Ordering::Release);
                let deadline = Instant::now() + Duration::from_millis(500);
                while !worker_started.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                Ok(42usize)
            },
        );
        assert_eq!(res, Some(Ok(42)));
        assert_eq!(done_count.load(Ordering::Relaxed), 6);
        assert!(overlapped.load(Ordering::Acquire), "expected worker and caller to overlap");

        // 2. Caller Err aborts early and still returns Err after joining workers.
        let aborted_res: Option<Result<(), TtsError>> = pool.dispatch_overlapped(
            4,
            &|_| { done_count.fetch_add(1, Ordering::Relaxed); },
            &|| false,
            || Err(TtsError::Cancelled),
        );
        assert_eq!(aborted_res, Some(Err(TtsError::Cancelled)));

        // 3. Caller panic joins all active workers before unwinding (synchronized deterministically).
        let worker_entered = std::sync::Arc::new(AtomicBool::new(false));
        let worker_finished = std::sync::Arc::new(AtomicBool::new(false));
        let we = std::sync::Arc::clone(&worker_entered);
        let wf = std::sync::Arc::clone(&worker_finished);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _: Option<Result<(), TtsError>> = pool.dispatch_overlapped(
                2,
                &|_| {
                    we.store(true, Ordering::Release);
                    std::thread::sleep(Duration::from_millis(15));
                    wf.store(true, Ordering::Release);
                },
                &|| false,
                || -> Result<(), TtsError> {
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while !worker_entered.load(Ordering::Acquire) && Instant::now() < deadline {
                        std::thread::yield_now();
                    }
                    assert!(
                        worker_entered.load(Ordering::Acquire),
                        "expected at least one worker to enter before caller panics"
                    );
                    panic!("caller boom")
                },
            );
        }));
        assert!(caught.is_err());
        assert!(worker_finished.load(Ordering::Acquire), "JoinGuard must wait for workers before unwinding");
    }

    // 4. Zero-worker fallback enforces strict serial order (skips caller on worker error).
    let serial_pool = OverlappedWorkerPool::new("dspark-cpu", 0);
    let err_flag = AtomicBool::new(false);
    let caller_ran = AtomicBool::new(false);
    let skipped: Option<Result<(), TtsError>> = serial_pool.dispatch_overlapped(
        3,
        &|idx| { if idx == 1 { err_flag.store(true, Ordering::Release); } },
        &|| err_flag.load(Ordering::Acquire),
        || { caller_ran.store(true, Ordering::Release); Ok(()) },
    );
    assert!(skipped.is_none());
    assert!(!caller_ran.load(Ordering::Acquire));
}

#[test]
fn dspark_overlapped_matches_serial_oracle_bit_identically_for_all_m() {
    let mh = MarkovHead::from_bytes(&mk_markov(&[0.0; 16], &[0.0; 16], 8, 2)).unwrap();
    let mut seed = 0x55AA_1234_9999u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((seed >> 40) as f32 / 16_777_216.0) - 0.5) * 0.25
    };
    let n_visits = 6usize;
    let init_gdn: Vec<Vec<f32>> = (0..n_visits)
        .map(|_| (0..GDN_LAYER_ELEMS).map(|_| f16_to_f32(f16_from_f32_finite(rnd()))).collect())
        .collect();
    let trace_template: Vec<Vec<f32>> = (0..n_visits)
        .map(|_| (0..TRACE_LAYER_ELEMS).map(|_| rnd() * 0.1).collect())
        .collect();
    let gdn_out_template: Vec<Vec<f32>> = (0..n_visits)
        .map(|_| (0..GDN_LAYER_ELEMS).map(|_| rnd()).collect())
        .collect();
    let pool = OverlappedWorkerPool::new("dspark-cpu", 3);

    for m in 1..=DSPARK_BLOCK_SIZE {
        let mut prev_over = init_gdn.clone();
        let mut scratch_over = vec![vec![0.0f32; GDN_LAYER_ELEMS]; n_visits];
        let mut appended = Vec::new();
        let (cpu_res, app_res) = if m == DSPARK_BLOCK_SIZE {
            copy_roundtrip_f16_overlapped(&gdn_out_template, &mut prev_over, &pool, || -> Result<(), TtsError> {
                appended.push(m);
                Ok(())
            })
        } else {
            rollback_gdn_states_overlapped(
                &mut prev_over, &trace_template, m, 1, &mut scratch_over, false, &pool,
                || -> Result<(), TtsError> {
                    appended.push(m);
                    Ok(())
                },
            )
        };
        assert!(cpu_res.is_ok() && matches!(app_res, Some(Ok(()))));
        assert_eq!(appended, vec![m]);

        let mut prev_ser = init_gdn.clone();
        let mut scratch_ser = vec![vec![0.0f32; GDN_LAYER_ELEMS]; n_visits];
        if m == DSPARK_BLOCK_SIZE {
            copy_roundtrip_f16_parallel(&gdn_out_template, &mut prev_ser, None).unwrap();
        } else {
            rollback_gdn_states_parallel(&mut prev_ser, &trace_template, m, 1, &mut scratch_ser, false, None).unwrap();
        }
        for vi in 0..n_visits {
            for (idx, (&g, &e)) in prev_over[vi].iter().zip(&prev_ser[vi]).enumerate() {
                assert_eq!(g.to_bits(), e.to_bits(), "m={m} vi={vi} idx={idx}");
            }
        }
    }

    // Verify FakeDspark defaults to non-prevalidated so branch-independent NaN checks remain active.
    let f = FakeDspark::new(8, 8, 32, 6, 4, vec![0; 8], vec![0; 8]);
    assert!(!f.outputs_prevalidated_finite());

    // Verify append_kv cancellation propagates cleanly through overlapped DsparkSession.
    struct CancelAppendBackend(FakeDspark);
    impl DsparkBackend for CancelAppendBackend {
        fn block_size(&self) -> usize { self.0.block_size() }
        fn vocab_size(&self) -> usize { self.0.vocab_size() }
        fn capacity(&self) -> usize { self.0.capacity() }
        fn gdn_layers_per_shard(&self) -> usize { self.0.gdn_layers_per_shard() }
        fn num_visits(&self) -> usize { self.0.num_visits() }
        fn draft_logits(&mut self, pos: usize, a: usize, c: &CancelToken) -> Result<Vec<f32>, TtsError> {
            self.0.draft_logits(pos, a, c)
        }
        fn verify_block(&mut self, pos: usize, toks: &[usize], ov: &[Option<&[f32]>], c: &CancelToken) -> Result<VerifyOutput, TtsError> {
            self.0.verify_block(pos, toks, ov, c)
        }
        fn verify_single(&mut self, pos: usize, t: usize, ov: &[Option<&[f32]>], c: &CancelToken) -> Result<VerifySingleOutput, TtsError> {
            self.0.verify_single(pos, t, ov, c)
        }
        fn append_kv(&mut self, _pos: usize, _taps: &[f32], _m: usize, _c: &CancelToken) -> Result<(), TtsError> {
            Err(TtsError::Cancelled)
        }
    }
    let target = vec![0, 1, 2, 3, 4, 5, 6, 7, 0, 1];
    let mut draft = target.clone();
    draft[2] = 7; // force rollback m < 8
    let mut cbe = CancelAppendBackend(FakeDspark::new(8, 8, 32, 6, 4, target.clone(), draft));
    let c = CancelToken::new();
    let err = generate_dspark_in_memory(
        &mut cbe, &mh, 4, 0, vec![vec![0.0; GDN_LAYER_ELEMS]; 6], 10, 1,
        SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() }, None, &c,
    ).unwrap_err();
    assert_eq!(err, TtsError::Cancelled);
}

#[test]
fn dspark_session_poisons_on_append_failure_cancellation_and_rejects_retry() {
    struct FlakyAppendBackend {
        inner: FakeDspark,
        fail_with: Option<TtsError>,
        draft_calls: usize,
        verify_calls: usize,
        append_calls: usize,
    }
    impl DsparkBackend for FlakyAppendBackend {
        fn block_size(&self) -> usize { self.inner.block_size() }
        fn vocab_size(&self) -> usize { self.inner.vocab_size() }
        fn capacity(&self) -> usize { self.inner.capacity() }
        fn gdn_layers_per_shard(&self) -> usize { self.inner.gdn_layers_per_shard() }
        fn num_visits(&self) -> usize { self.inner.num_visits() }
        fn draft_logits(&mut self, pos: usize, a: usize, c: &CancelToken) -> Result<Vec<f32>, TtsError> {
            self.draft_calls += 1;
            self.inner.draft_logits(pos, a, c)
        }
        fn verify_block(&mut self, pos: usize, toks: &[usize], ov: &[Option<&[f32]>], c: &CancelToken) -> Result<VerifyOutput, TtsError> {
            self.verify_calls += 1;
            self.inner.verify_block(pos, toks, ov, c)
        }
        fn verify_single(&mut self, pos: usize, t: usize, ov: &[Option<&[f32]>], c: &CancelToken) -> Result<VerifySingleOutput, TtsError> {
            self.inner.verify_single(pos, t, ov, c)
        }
        fn append_kv(&mut self, pos: usize, taps: &[f32], m: usize, c: &CancelToken) -> Result<(), TtsError> {
            self.append_calls += 1;
            if let Some(err) = self.fail_with.take() {
                return Err(err);
            }
            self.inner.append_kv(pos, taps, m, c)
        }
    }

    let mh = MarkovHead::from_bytes(&mk_markov(&[0.0; 16], &[0.0; 16], 8, 2)).unwrap();
    let greedy = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };
    let target = vec![0, 1, 2, 3, 4, 5, 6, 7, 0, 1];
    let mut rollback_draft = target.clone();
    rollback_draft[2] = 7; // force rollback (m < 8)

    // Case 1: append_kv cancellation during overlapped rollback poisons session.
    // Case 2: append_kv error during overlapped full-block copy poisons session.
    for (draft, fail_err) in [
        (rollback_draft, TtsError::Cancelled),
        (target.clone(), invalid("append failed")),
    ] {
        let mut be = FlakyAppendBackend {
            inner: FakeDspark::new(8, 8, 32, 6, 4, target.clone(), draft),
            fail_with: Some(fail_err.clone()),
            draft_calls: 0,
            verify_calls: 0,
            append_calls: 0,
        };
        let mut sess = DsparkSession::new(
            &be, &mh, 4, 0, vec![vec![0.0; GDN_LAYER_ELEMS]; 6], false, 10, 1,
        ).unwrap();
        let cancel = CancelToken::new();
        let first_err = sess.step_until(&mut be, &mh, 10, greedy, None, None, &cancel).unwrap_err();
        assert_eq!(first_err, fail_err);
        let counts_after_fail = (be.draft_calls, be.verify_calls, be.append_calls);
        assert_eq!(counts_after_fail, (1, 1, 1));

        // Retry with healthy backend and fresh cancel token must fail fast without touching backend.
        let retry_err = sess.step_until(&mut be, &mh, 10, greedy, None, None, &CancelToken::new()).unwrap_err();
        assert!(matches!(retry_err, TtsError::InvalidModel(ref msg) if msg.contains("poisoned")), "unexpected error: {retry_err:?}");
        assert_eq!((be.draft_calls, be.verify_calls, be.append_calls), counts_after_fail);
    }

    // Case 3: pre-cancelled token poisons session even if retried with a fresh token.
    let mut be = FlakyAppendBackend {
        inner: FakeDspark::new(8, 8, 32, 6, 4, target.clone(), target),
        fail_with: None,
        draft_calls: 0,
        verify_calls: 0,
        append_calls: 0,
    };
    let mut sess = DsparkSession::new(
        &be, &mh, 4, 0, vec![vec![0.0; GDN_LAYER_ELEMS]; 6], false, 10, 1,
    ).unwrap();
    let cancelled = CancelToken::new();
    cancelled.cancel();
    assert_eq!(
        sess.step_until(&mut be, &mh, 10, greedy, None, None, &cancelled).unwrap_err(),
        TtsError::Cancelled,
    );
    let retry_err = sess.step_until(&mut be, &mh, 10, greedy, None, None, &CancelToken::new()).unwrap_err();
    assert!(matches!(retry_err, TtsError::InvalidModel(ref msg) if msg.contains("poisoned")), "unexpected error: {retry_err:?}");
    assert_eq!((be.draft_calls, be.verify_calls, be.append_calls), (0, 0, 0));
}
