use super::*;
use crate::config::{DsparkMeta, DIT_HIDDEN_DIM};
use crate::ExpectedRecurrent;
use std::sync::{Arc, Mutex};
use voice_hal::plugin_abi::{AccelInfo, AccelRunParams, TensorIn, TensorOut};
use voice_runtime::{AccelBackend, AccelBackendHealth, AccelTarget, CompiledSubgraph, LoadedModel, PerfHint};

const ZERO_SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Default)]
struct TraceState {
    calls: Vec<(String, u32, usize, bool, bool)>, // (id, seq_pos, h_len, has_gdn_in, has_tap_out)
    appended: Vec<(usize, Vec<f32>)>,
    draft_first_vals: Vec<Vec<f32>>,
    write_lens: Vec<usize>,
    head_lens: Vec<usize>,
    head_first_vals: Vec<(usize, f32)>,
    first_gdn_override: Option<(usize, [f32; 4])>, // (pos, [conv0, conv1, conv2, state0])
}

struct MockSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, state: Arc<Mutex<TraceState>> }
impl CompiledSubgraph for MockSg {
    fn subgraph_id(&self) -> &str { &self.id }
    fn backend_name(&self) -> &str { "mock" }
    fn info(&self) -> &AccelInfo { &self.info }
    fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
    fn run_raw(&self, ins: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
        use crate::dspark::{DSPARK_BLOCK_SIZE as B, DSPARK_CONV_KERN_TAPS as CT, DSPARK_CONV_WIDTH as CW, DSPARK_GDN_HEADS as GH};
        const CE: usize = CT * CW;
        const PE: usize = B * CW;
        const KU: usize = GH * B * DSPARK_GDN_HEAD_DIM;
        const DE: usize = GH * B;
        let mut st = self.state.lock().unwrap();
        let gdn_in = ins.iter().find(|i| i.name.to_str() == Ok("gdn_in"));
        let has_tap = outs.iter().any(|o| o.name.to_str() == Ok("tap_out"));
        let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
        st.calls.push((self.id.clone(), params.seq_pos, ins[0].data.len(), gdn_in.is_some(), has_tap));
        if self.id == "music0" && st.first_gdn_override.is_none() {
            if let Some(g) = gdn_in {
                st.first_gdn_override = Some((pos, [g.data[0], g.data[CW], g.data[2 * CW], g.data[CE]]));
            }
        }
        if self.id == "write" {
            st.write_lens.push(ins[0].data.len() / LM_WIDTH);
        } else if self.id == "head_raw" {
            let rows = ins[0].data.len() / LM_WIDTH;
            st.head_lens.push(rows);
            st.head_first_vals.push((rows, ins[0].data[0]));
        } else if self.id == "dspark_draft" && outs.is_empty() {
            st.appended.push((pos, ins[0].data.to_vec()));
            return Ok(());
        } else if self.id == "dspark_draft" {
            st.draft_first_vals.push(ins[0].data.as_chunks::<LM_WIDTH>().0.iter().map(|r| r[0]).collect());
        }
        for o in outs {
            o.data.fill(0.0);
            match o.name.to_str().unwrap_or("") {
                "tap_out" => {
                    let tag = match self.id.as_str() { "music0" => 10.0, "music1" => 20.0, "music4" => 40.0, "music5" => 50.0, _ => 99.0 };
                    o.data.fill(tag);
                }
                "hidden_out" if self.id == "music3" => {
                    o.data.fill(30.0 + (params.seq_pos >> 24) as f32);
                }
                "hidden_out" if self.id == "music5" => {
                    o.data.fill(4.0); // Target LM outputs 4.0 -> CPU rms_norm turns this into 1.0
                }
                "hidden_out" if self.id == "dspark_draft" => {
                    o.data.fill(7.0); // Drafter already normed -> head_raw must see raw 7.0
                }
                "gdn_out" if self.id == "music0" && pos == 0 => {
                    for r in 0..CT { o.data[r * CW] = 100.0 + r as f32; }
                    o.data[CE] = 2.0;
                }
                "gdn_trace" if self.id == "music0" => {
                    for t in 0..B { o.data[t * CW] = 1.0 + t as f32; }
                    let (ko, uo, doff, wo) = (PE, PE + KU, PE + 2 * KU, PE + 2 * KU + DE);
                    o.data[ko] = 1.0;
                    o.data[uo] = 0.25;
                    for p in 0..B { o.data[doff + p] = 0.5; o.data[wo + p * B] = 1.0; }
                }
                "y" if self.id == "head_raw" => {
                    let rows = o.data.len() / LM_VOCAB;
                    for r in 0..rows { o.data[r * LM_VOCAB + 2] = 10.0; }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

struct MockBe { health: Arc<AccelBackendHealth>, state: Arc<Mutex<TraceState>> }
impl AccelBackend for MockBe {
    fn backend_id(&self) -> &str { "qnn" }
    fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
    fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
    fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
        Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
    }
    fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
        let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
        Ok(Arc::new(MockSg { id: id.to_string(), health: self.health.clone(), info, state: self.state.clone() }))
    }
}

use std::path::Path;

fn write_dspark_audits(dir: &Path, cfg: &AceConfig, write_has_v8: bool) {
    let (cap, cw, dcw) = (cfg.capacity, cfg.ctrl_width().unwrap(), cfg.dspark_ctrl_width().unwrap());
    let (gr, tr) = (DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD);
    for (i, id) in LM_SHARDS.iter().enumerate() {
        let tap = if matches!(i, 0 | 1 | 4 | 5) { format!(r#","tap_out":[8,{LM_WIDTH}]"#) } else { String::new() };
        let audit = format!(
            r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256]}},"v8_inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256]{tap},"gdn_trace":[{tr},128]}}}}"#
        );
        std::fs::write(dir.join(format!("{id}.audit.json")), audit).unwrap();
        std::fs::write(dir.join(format!("{id}.v8.ctx.onnx")), b"stub").unwrap();
    }
    let w_v8 = if write_has_v8 { format!(r#","v8_inputs":{{"x":[8,{LM_WIDTH}]}},"v8_outputs":{{"y":[8,{LM_WIDTH}]}}"#) } else { String::new() };
    std::fs::write(dir.join("write.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_WIDTH}]}}{w_v8}}}"#)).unwrap();
    if write_has_v8 { std::fs::write(dir.join("write.v8.ctx.onnx"), b"stub").unwrap(); }
    std::fs::write(dir.join("head_raw.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}},"v8_inputs":{{"x":[8,{LM_WIDTH}]}},"v8_outputs":{{"y":[8,{LM_VOCAB}]}}}}"#)).unwrap();
    std::fs::write(dir.join("head_raw.v8.ctx.onnx"), b"stub").unwrap();
    std::fs::write(dir.join("dspark_draft.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{LM_WIDTH}]}},"append_inputs":{{"taps_in":[1,{DSPARK_TAP_TOTAL_DIM}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#)).unwrap();
    std::fs::write(dir.join("dspark_draft.append.ctx.onnx"), b"stub").unwrap();
}

#[test]
fn flash_dspark_backend_handles_depth1_depth2_taps_partial_prefix_and_head_raw() {
    for (depth, prefix_len, write_has_v8, expected_tap2, exp_override) in [
        (1usize, 11usize, false, 30.0f32, Some([1.0, 2.0, 3.0, 1.25])),   // depth=1, keep=3, prev_state=2.0 -> 2*0.5+0.25
        (2usize, 10usize, true, 31.0f32, Some([102.0, 1.0, 2.0, 1.25])),  // depth=2, keep=2 -> conv[0] pulls prev_conv[2]=102
        (1usize, 8usize, true, 30.0f32, None),                             // exact multiple of 8 -> no initial override
        (1usize, 3usize, true, 30.0f32, Some([1.0, 2.0, 3.0, 0.25])),     // prefix < 8 -> rollback from zero state
    ] {
        let tmp = crate::TempTestDir::new(&format!("dsf_d{depth}_p{prefix_len}"));
        let (cap, frames, pmax, lmax, budget, fp) = (64, 16, 16, 16, 24, [0x33; 16]);
        let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp);
        let cfg = AceConfig {
            backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, loop_depth: depth, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            flat_layout: true, model_fp: Some(fp),
            dspark: Some(DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
            short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles::default(),
        solver_override: None,
        };
        write_dspark_audits(&tmp.0, &cfg, write_has_v8);
        let state = Arc::new(Mutex::new(TraceState::default()));
        let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
        let flash = Flash::from_backend(Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), state: state.clone() }), &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp), Some((assets.model_fp(), assets.dims_tuple()))).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
        flash.activate_npu().unwrap();
        let mut mk_bytes = Vec::with_capacity(16 + 4 * LM_VOCAB);
        mk_bytes.extend_from_slice(crate::dspark::MARKOV_MAGIC);
        mk_bytes.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
        mk_bytes.extend_from_slice(&1u32.to_le_bytes());
        mk_bytes.resize(16 + 4 * LM_VOCAB, 0);
        let markov = MarkovHead::from_bytes(&mk_bytes).unwrap();
        let prefix_ids = vec![256u32; prefix_len];
        let res = generate_dspark_flash(
            &flash, &assets, &cfg, &markov, &prefix_ids, 9, 7,
            SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
            None, &CancelToken::new(),
        ).unwrap();
        assert_eq!(res.tokens, vec![2; 9]);
        let st = state.lock().unwrap();
        assert_eq!((st.appended[0].0, st.appended[prefix_len - 1].0), (0, prefix_len - 1));
        for (pos, row) in &st.appended[..prefix_len] {
            for (slot, exp_v) in [(0, 10.0), (1, 20.0), (2, expected_tap2), (3, 40.0), (4, 50.0)] {
                assert_eq!(row[slot * LM_WIDTH], exp_v, "d={depth} p={prefix_len} pos={pos} slot={slot}");
            }
        }
        let first_verify = st.calls.iter().find(|c| c.0 == "music0" && (c.1 & 0x00FF_FFFF) == prefix_len as u32).unwrap();
        assert_eq!(first_verify.3, exp_override.is_some(), "d={depth} p={prefix_len}");
        if let Some(exp_vals) = exp_override {
            assert_eq!(st.first_gdn_override, Some((prefix_len, exp_vals)), "d={depth} p={prefix_len}");
        } else {
            assert!(st.first_gdn_override.is_none());
        }
        assert_eq!(st.draft_first_vals[0], vec![4.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        if write_has_v8 { assert!(st.write_lens.iter().all(|&l| l == 8)); } else { assert!(st.write_lens.iter().all(|&l| l == 1)); }
        // head_raw sequence: [0] initial target n=1 (normed 4.0 -> 1.0), [1] draft n=8 (raw 7.0), [2] verify n=8 (normed 4.0 -> 1.0).
        assert_eq!(st.head_lens, vec![1, 8, 8]);
        assert!((st.head_first_vals[0].1 - 1.0).abs() < 1e-4);
        assert!((st.head_first_vals[1].1 - 7.0).abs() < 1e-5);
        assert!((st.head_first_vals[2].1 - 1.0).abs() < 1e-4);
    }
}

#[test]
fn verify_block_into_reuses_buffers_across_rounds() {
    let tmp = crate::TempTestDir::new("dsf_reuse");
    let (cap, frames, pmax, lmax, budget, fp) = (64, 16, 16, 16, 24, [0x44; 16]);
    let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp);
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles::default(),
        solver_override: None,
    };
    write_dspark_audits(&tmp.0, &cfg, true);
    let state = Arc::new(Mutex::new(TraceState::default()));
    let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
    let flash = Flash::from_backend(Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), state }), &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp), Some((assets.model_fp(), assets.dims_tuple()))).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    flash.activate_npu().unwrap();
    let mut backend = FlashDsparkBackend::new(&flash, &assets, &cfg).unwrap();
    let ov = vec![None; backend.num_visits()];
    let toks = [0usize; DSPARK_BLOCK_SIZE];
    let mut out = VerifyOutput { logits: Vec::new(), eos_logits: Vec::new(), taps: Vec::new(), gdn_outs: Vec::new(), gdn_traces: Vec::new(), align_attn: None };
    backend.verify_block_into(0, &toks, &ov, &mut out, &CancelToken::new()).unwrap();
    let taps_ptr = out.taps.as_ptr();
    let gdn_ptr = out.gdn_outs[0].as_ptr();
    let trace_ptr = out.gdn_traces[0].as_ptr();
    let eos_ptr = out.eos_logits.as_ptr();
    backend.verify_block_into(8, &toks, &ov, &mut out, &CancelToken::new()).unwrap();
    assert_eq!(out.taps.as_ptr(), taps_ptr);
    assert_eq!(out.gdn_outs[0].as_ptr(), gdn_ptr);
    assert_eq!(out.gdn_traces[0].as_ptr(), trace_ptr);
    assert_eq!(out.eos_logits.as_ptr(), eos_ptr);
    assert!(backend.outputs_prevalidated_finite());
}

#[test]
fn rms_norm_rows_matches_fp64_reference_across_widths() {
    let mut seed = 0x1357_2468u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((seed >> 40) as f32 / 16_777_216.0) - 0.5) * 6.0
    };
    for &w in &[1usize, 3, 4, 7, 15, LM_WIDTH] {
        let rows = 3usize;
        let src: Vec<f32> = (0..rows * w).map(|_| rnd()).collect();
        let weight: Vec<f32> = (0..w).map(|_| rnd() * 0.25).collect();
        let mut got = vec![0.0f32; rows * w];
        rms_norm_rows(&src, &weight, &mut got).unwrap();
        for (r, (x, y)) in src.chunks_exact(w).zip(got.chunks_exact(w)).enumerate() {
            let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (w as f64);
            let inv_rms = (mean_sq + 1e-6_f64).sqrt().recip();
            for i in 0..w {
                let exp = ((x[i] as f64) * inv_rms * ((weight[i] as f64) + 1.0)) as f32;
                assert!((y[i] - exp).abs() <= 1e-5 + 1e-6 * exp.abs(), "w={w} r={r} i={i} got={} exp={exp}", y[i]);
            }
        }
    }
    assert!(rms_norm_rows(&[1.0, 2.0], &[0.0, 0.0, 0.0], &mut [0.0, 0.0]).is_err());
}

#[test]
fn flash_dspark_prevalidated_flag_still_rejects_nan_in_run_guarded() {
    struct NanGdnSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo }
    impl CompiledSubgraph for NanGdnSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            for o in outs {
                o.data.fill(0.0);
                if self.id == "music0" && o.name.to_str() == Ok("gdn_trace") {
                    o.data[7] = f32::NAN;
                }
            }
            Ok(())
        }
    }
    struct NanGdnBe { health: Arc<AccelBackendHealth> }
    impl AccelBackend for NanGdnBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(NanGdnSg { id: id.to_string(), health: self.health.clone(), info }))
        }
    }
    let tmp = crate::TempTestDir::new("dsf_nan_guard");
    let (cap, frames, pmax, lmax, budget, fp) = (64, 16, 16, 16, 24, [0x55; 16]);
    let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp);
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles::default(),
        solver_override: None,
    };
    write_dspark_audits(&tmp.0, &cfg, true);
    let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
    let flash = Flash::from_backend(Arc::new(NanGdnBe { health: Arc::new(AccelBackendHealth::new()) }), &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp), Some((assets.model_fp(), assets.dims_tuple()))).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    flash.activate_npu().unwrap();
    let mut backend = FlashDsparkBackend::new(&flash, &assets, &cfg).unwrap();
    assert!(backend.outputs_prevalidated_finite());
    let ov = vec![None; backend.num_visits()];
    let mut out = VerifyOutput { logits: Vec::new(), eos_logits: Vec::new(), taps: Vec::new(), gdn_outs: Vec::new(), gdn_traces: Vec::new(), align_attn: None };
    assert!(backend.verify_block_into(0, &[0; DSPARK_BLOCK_SIZE], &ov, &mut out, &CancelToken::new()).is_err());
}

// Shared stateful recurrent + kv_pair simulator enforcing `exec_recurrent.cpp`
// rewind tail zeroing and full `[0..cap)` finite-mask (-10000) attention reads.
#[derive(Default)]
struct RecSlot {
    valid_len: usize,
    gdn: f32,
    kv: Vec<f32>,
}
#[derive(Default)]
struct StatefulSim {
    rec_slots: std::collections::BTreeMap<(String, u8), RecSlot>,
    draft_valid_len: usize,
    draft_kv: Vec<f32>,
    calls: Vec<(String, u8, usize, bool)>, // (id, slot, pos, has_gdn_in)
    gdn_inputs_at: Vec<(String, u8, usize, Vec<f32>)>,
    head_inputs: Vec<(usize, Vec<f32>)>,
    head_outputs: Vec<(usize, Vec<f32>)>,
    appended: Vec<(usize, Vec<f32>)>,
    rewinds_zeroed: usize,
}
struct SimSg {
    id: String,
    cap: usize,
    health: Arc<AccelBackendHealth>,
    info: AccelInfo,
    sim: Arc<Mutex<StatefulSim>>,
}
impl CompiledSubgraph for SimSg {
    fn subgraph_id(&self) -> &str { &self.id }
    fn backend_name(&self) -> &str { "mock" }
    fn info(&self) -> &AccelInfo { &self.info }
    fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
    fn run_raw(&self, ins: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
        use crate::dspark::{DSPARK_BLOCK_SIZE as B, DSPARK_CONV_KERN_TAPS as CT, DSPARK_CONV_WIDTH as CW, DSPARK_GDN_HEADS as GH};
        const CE: usize = CT * CW;
        const PE: usize = B * CW;
        const KU: usize = GH * B * DSPARK_GDN_HEAD_DIM;
        const DE: usize = GH * B;
        // Representable finite leakage weight modelling a finite -10000 attention mask so any
        // non-zero stale KV entry in `[pos..cap)` measurably contaminates outputs.
        const FINITE_MASK_LEAK: f32 = 1e-4;
        let slot_id = (params.seq_pos >> 24) as u8;
        let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
        let mut st = self.sim.lock().unwrap();
        let is_rec = self.id.starts_with("music");
        if is_rec {
            let h_in = ins.iter().find(|i| i.name.to_str() == Ok("hidden_in")).unwrap();
            let gdn_in = ins.iter().find(|i| i.name.to_str() == Ok("gdn_in"));
            let n = h_in.dims[0] as usize;
            st.calls.push((self.id.clone(), slot_id, pos, gdn_in.is_some()));
            if let Some(g) = gdn_in {
                st.gdn_inputs_at.push((self.id.clone(), slot_id, pos, g.data.to_vec()));
            }
            let slot = st.rec_slots.entry((self.id.clone(), slot_id)).or_insert_with(|| RecSlot {
                valid_len: 0,
                gdn: 0.0,
                kv: vec![0.0; self.cap],
            });
            // Enforce exact `plugins/voice-plugin-qnn/src/exec_recurrent.cpp` contract.
            let ok_pos = if gdn_in.is_some() {
                pos <= slot.valid_len
            } else {
                pos == 0 || pos == slot.valid_len
            };
            if !ok_pos {
                return Err(format!(
                    "non-contiguous recurrent {} slot={slot_id} pos={pos} valid_len={} override={}",
                    self.id, slot.valid_len, gdn_in.is_some()
                ));
            }
            let is_reset = pos == 0;
            if is_reset && gdn_in.is_none() {
                slot.kv.fill(0.0);
                slot.gdn = 0.0;
                slot.valid_len = 0;
            }
            let mut did_rewind = false;
            let zero_view: Vec<f32>;
            let kv_view: &[f32] = if is_reset && gdn_in.is_some() && slot.valid_len > 0 {
                // Matches `bank.zero_kv_buf` passed at pos == 0 with gdn_override.
                zero_view = vec![0.0; self.cap];
                &zero_view
            } else {
                if !is_reset && gdn_in.is_some() && pos < slot.valid_len {
                    // Matches `zero_recurrent_kv_tail_u16` in `exec_recurrent.cpp`.
                    slot.kv[pos..slot.valid_len].fill(0.0);
                    did_rewind = true;
                }
                &slot.kv
            };
            let roundtrip_f16 = |v: f32| -> f32 {
                let mut buf = [v];
                assert!(voice_hal::f16_kernels::roundtrip_f16_slice(&mut buf));
                buf[0]
            };
            let base_gdn = if let Some(g) = gdn_in {
                // Matches `convert_f32_to_f16_checked` on `gdn_in` in `exec_recurrent.cpp`.
                roundtrip_f16(g.data[CE])
            } else if pos == 0 {
                0.0
            } else {
                slot.gdn
            };
            let shard_bias = (self.id.as_bytes()[5] - b'0') as f32 + 1.0;
            // Read FULL [0..cap) KV buffer with finite -10000 mask leakage:
            // un-zeroed stale KV in [pos..cap) strictly contaminates `kv_sum`.
            let kv_sum: f32 = kv_view
                .iter()
                .enumerate()
                .map(|(i, &v)| if i < pos { v } else { v * FINITE_MASK_LEAK })
                .sum();
            let mut h_out = vec![0.0f32; n * LM_WIDTH];
            let mut new_gdn_steps = Vec::with_capacity(n);
            let mut g = base_gdn;
            for r in 0..n {
                let tok_sig = h_in.data[r * LM_WIDTH] + h_in.data[r * LM_WIDTH + 1] * 0.5;
                g = (g * 0.5 + tok_sig * 0.1 + kv_sum * 0.05 + shard_bias * 0.01).clamp(-100.0, 100.0);
                new_gdn_steps.push(g);
                h_out[r * LM_WIDTH] = g;
                h_out[r * LM_WIDTH + 1] = tok_sig * 0.25 + kv_sum * 0.01;
            }
            // Commit KV update (pos==0 && gdn_in clears entire buffer first, matching plugin).
            if is_reset && gdn_in.is_some() {
                slot.kv.fill(0.0);
            }
            for r in 0..n {
                let tok_sig = h_in.data[r * LM_WIDTH] + h_in.data[r * LM_WIDTH + 1] * 0.5;
                slot.kv[pos + r] = tok_sig * 0.01 + shard_bias * 0.001;
            }
            // Matches `slot.gdn_buf[nxt]` stored as FP16 in `exec_recurrent.cpp`.
            let final_gdn = roundtrip_f16(*new_gdn_steps.last().unwrap());
            slot.gdn = final_gdn;
            slot.valid_len = pos + n;
            if did_rewind {
                st.rewinds_zeroed += 1;
            }
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "hidden_out" => o.data.copy_from_slice(&h_out),
                    "tap_out" => {
                        for r in 0..n {
                            o.data[r * LM_WIDTH] = new_gdn_steps[r] + shard_bias;
                        }
                    }
                    "gdn_out" => o.data[CE] = final_gdn,
                    "gdn_trace" => {
                        let (ko, uo, doff, wo) = (PE, PE + KU, PE + 2 * KU, PE + 2 * KU + DE);
                        for p in 0..n {
                            o.data[ko] = 0.0;
                            if n > 1 {
                                // Exact linear recurrence: S_p = 0.5^(p+1) * S_{-1} + delta_p.
                                let delta = new_gdn_steps[p] - base_gdn * 0.5f32.powi((p + 1) as i32);
                                o.data[uo + p * DSPARK_GDN_HEAD_DIM] = delta;
                                o.data[doff + p] = 0.5f32.powi((p + 1) as i32);
                            } else {
                                let prev_s = if p == 0 { base_gdn } else { new_gdn_steps[p - 1] };
                                o.data[uo + p * DSPARK_GDN_HEAD_DIM] = new_gdn_steps[p] - prev_s * 0.5;
                                o.data[doff + p] = 0.5;
                            }
                            o.data[wo + p * B + p] = 1.0;
                        }
                    }
                    _ => {}
                }
            }
            return Ok(());
        }
        if self.id == "dspark_draft" && outs.is_empty() {
            if pos != 0 && pos != st.draft_valid_len {
                return Err(format!("non-contiguous kv_pair append pos={pos} valid_len={}", st.draft_valid_len));
            }
            if pos == 0 {
                st.draft_kv.clear();
                st.draft_kv.resize(self.cap, 0.0);
            }
            let taps = ins.iter().find(|i| i.name.to_str() == Ok("taps_in")).unwrap();
            st.draft_kv[pos] = taps.data[0];
            st.draft_valid_len = pos + 1;
            st.appended.push((pos, taps.data.to_vec()));
            return Ok(());
        }
        if self.id == "dspark_draft" {
            if pos != st.draft_valid_len {
                return Err(format!("kv_pair draft pos mismatch: pos={pos} valid_len={}", st.draft_valid_len));
            }
            let kv_sig: f32 = st
                .draft_kv
                .iter()
                .enumerate()
                .map(|(i, &v)| if i < pos { v } else { v * FINITE_MASK_LEAK })
                .sum();
            for o in outs {
                o.data.fill(0.0);
                for r in 0..(o.data.len() / LM_WIDTH) {
                    o.data[r * LM_WIDTH] = kv_sig * 0.01 + r as f32;
                }
            }
            return Ok(());
        }
        if self.id == "write" {
            for o in outs { o.data.copy_from_slice(ins[0].data); }
            return Ok(());
        }
        if self.id == "head_raw" {
            let rows = ins[0].data.len() / LM_WIDTH;
            let o = &mut outs[0];
            for r in 0..rows {
                let base = ins[0].data[r * LM_WIDTH];
                let aux = ins[0].data[r * LM_WIDTH + 1];
                let pick = ((base.abs() * 13.0) as usize) % 4;
                let row = &mut o.data[r * LM_VOCAB..(r + 1) * LM_VOCAB];
                for (c, val) in row.iter_mut().enumerate() {
                    *val = base * 0.01 + aux * 0.001 + (c as f32) * 1e-5;
                }
                row[pick] += 10.0;
            }
            st.head_inputs.push((rows, ins[0].data.to_vec()));
            st.head_outputs.push((rows, o.data.to_vec()));
            return Ok(());
        }
        Err(format!("unexpected subgraph {}", self.id))
    }
}
struct SimBe { cap: usize, health: Arc<AccelBackendHealth>, sim: Arc<Mutex<StatefulSim>> }
impl AccelBackend for SimBe {
    fn backend_id(&self) -> &str { "qnn" }
    fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
    fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
    fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
        Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
    }
    fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
        let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
        Ok(Arc::new(SimSg { id: id.to_string(), cap: self.cap, health: self.health.clone(), info, sim: self.sim.clone() }))
    }
}

fn assert_f32_slice_bits_eq(got: &[f32], exp: &[f32], label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    if let Some((idx, (&g, &e))) = got
        .iter()
        .zip(exp.iter())
        .enumerate()
        .find(|(_, (&g, &e))| g.to_bits() != e.to_bits())
    {
        panic!("{label}: bit mismatch at [{idx}]: got={g} (0x{:08x}) exp={e} (0x{:08x})", g.to_bits(), e.to_bits());
    }
}

#[test]
fn prefix_prefill_cache_matches_cold_bit_for_bit_across_depths_and_lengths() {
    for (depth, cap, prefix_len, max_tokens) in [
        (1usize, 64usize, 8usize, 18usize),   // exact multiple of 8, depth=1
        (1usize, 64usize, 11usize, 18usize),  // non-multiple of 8, depth=1
        (1usize, 64usize, 3usize, 18usize),   // prefix < 8, depth=1
        (2usize, 64usize, 16usize, 18usize),  // exact multiple of 8, depth=2 (slot 0 & 1)
        (2usize, 64usize, 10usize, 18usize),  // non-multiple of 8, depth=2 (slot 0 & 1)
        (1usize, 32usize, 27usize, 5usize),   // immediate verify_single tail (27+8 > 32)
    ] {
        let tmp = crate::TempTestDir::new(&format!("dsf_pfcache_d{depth}_p{prefix_len}"));
        let (frames, pmax, lmax, budget, fp) = (16, 16, 16, 24, [0x77; 16]);
        let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp);
        let cfg = AceConfig {
            backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, loop_depth: depth, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            flat_layout: true, model_fp: Some(fp),
            dspark: Some(DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
            short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles::default(),
        solver_override: None,
        };
        write_dspark_audits(&tmp.0, &cfg, true);
        let sim = Arc::new(Mutex::new(StatefulSim::default()));
        let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
        let flash = Flash::from_backend(
            Arc::new(SimBe { cap, health: Arc::new(AccelBackendHealth::new()), sim: sim.clone() }),
            &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp),
            Some((assets.model_fp(), assets.dims_tuple())),
        ).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
        flash.activate_npu().unwrap();
        let mut mk_bytes = Vec::with_capacity(16 + 4 * LM_VOCAB);
        mk_bytes.extend_from_slice(crate::dspark::MARKOV_MAGIC);
        mk_bytes.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
        mk_bytes.extend_from_slice(&1u32.to_le_bytes());
        mk_bytes.resize(16 + 4 * LM_VOCAB, 0);
        let markov = MarkovHead::from_bytes(&mk_bytes).unwrap();
        let prefix_ids: Vec<u32> = (0..prefix_len).map(|i| 100 + (i as u32 % 13)).collect();
        let params = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };

        // Capture independent cold reference `last_hidden` & `prev_gdn` directly.
        let ref_sim = Arc::new(Mutex::new(StatefulSim::default()));
        let ref_flash = Flash::from_backend(
            Arc::new(SimBe { cap, health: Arc::new(AccelBackendHealth::new()), sim: ref_sim }),
            &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp),
            Some((assets.model_fp(), assets.dims_tuple())),
        ).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
        ref_flash.activate_npu().unwrap();
        let mut ref_backend = FlashDsparkBackend::new(&ref_flash, &assets, &cfg).unwrap();
        let ref_emb = assets.embed_lm_ids(&prefix_ids).unwrap();
        let (ref_last_hidden, ref_prev_gdn, _, _, _) =
            ref_backend.prefill_prefix(&ref_emb, prefix_len, false, &CancelToken::new()).unwrap();
        drop(ref_backend);

        // Run 1: cold prefill populates `cache_slot`.
        let mut cache_slot: Option<PrefixPrefillCache> = None;
        let (mut b1, mut s1, hit1) = start_dspark_flash_session_with_cache(
            &flash, &assets, &cfg, &markov, &prefix_ids, max_tokens, 42, params, &mut cache_slot, &CancelToken::new(),
        ).unwrap();
        assert!(!hit1, "first run must miss cache");
        let cached_entry = cache_slot.as_ref().unwrap();
        assert_eq!(cached_entry.flash_instance_id, flash.instance_id());
        assert_f32_slice_bits_eq(&cached_entry.last_hidden, &ref_last_hidden, &format!("last_hidden d={depth} p={prefix_len}"));
        assert_eq!(cached_entry.prev_gdn.len(), ref_prev_gdn.len());
        for (step, (g, e)) in cached_entry.prev_gdn.iter().zip(ref_prev_gdn.iter()).enumerate() {
            assert_f32_slice_bits_eq(g, e, &format!("prev_gdn[{step}] d={depth} p={prefix_len}"));
        }
        let _ = s1.step_until(&mut b1, &markov, max_tokens, params, None, None, &CancelToken::new()).unwrap();
        drop(b1);
        let cold_tokens = s1.into_result().tokens;
        let (cold_draft_kv, cold_head_inputs, cold_head_outputs, cold_gdn_at_prefix) = {
            let st = sim.lock().unwrap();
            let gdn_at_p: Vec<(String, u8, Vec<f32>)> = st
                .gdn_inputs_at
                .iter()
                .filter(|(_, _, p, _)| *p == prefix_len)
                .map(|(id, sl, _, v)| (id.clone(), *sl, v.clone()))
                .collect();
            (st.draft_kv[..prefix_len].to_vec(), st.head_inputs.clone(), st.head_outputs.clone(), gdn_at_p)
        };

        // Poison real stale KV entries in `[prefix_len..valid_len)` to prove rewind zeroing
        // prevents finite -10000 mask leakage into outputs.
        {
            let mut st = sim.lock().unwrap();
            for slot in st.rec_slots.values_mut() {
                let vlen = slot.valid_len;
                assert!(vlen > prefix_len, "expected generated tokens beyond prefix_len");
                for v in &mut slot.kv[prefix_len..vlen] { *v = 9999.0; }
            }
            st.calls.clear();
            st.gdn_inputs_at.clear();
            st.head_inputs.clear();
            st.head_outputs.clear();
            st.appended.clear();
            st.rewinds_zeroed = 0;
        }

        // Run 2: cache hit skips ALL `music0..5` prefill calls, replays `dspark_draft.append`,
        // zeros stale KV tail [prefix_len..valid_len), forces `gdn_override = true` at
        // `pos = prefix_len`, and matches `last_hidden`, `logits`, `prev_gdn`, and `tokens` bit-for-bit.
        let (mut b2, mut s2, hit2) = start_dspark_flash_session_with_cache(
            &flash, &assets, &cfg, &markov, &prefix_ids, max_tokens, 42, params, &mut cache_slot, &CancelToken::new(),
        ).unwrap();
        assert!(hit2, "second run must hit cache (d={depth}, p={prefix_len})");
        let _ = s2.step_until(&mut b2, &markov, max_tokens, params, None, None, &CancelToken::new()).unwrap();
        drop(b2);
        let hit_tokens = s2.into_result().tokens;
        assert_eq!(hit_tokens, cold_tokens, "cold vs cache-hit token mismatch (d={depth}, p={prefix_len})");

        let st = sim.lock().unwrap();
        assert!(st.rewinds_zeroed >= ref_prev_gdn.len(), "expected rewind zeroing on every visit");
        assert!(
            st.calls.iter().all(|c| c.2 >= prefix_len),
            "cache hit must NOT invoke music0..5 at pos < {prefix_len}: {:?}", st.calls
        );
        assert!(
            st.calls.iter().filter(|c| c.2 == prefix_len).all(|c| c.3),
            "cache hit must pass gdn_override=true on every visit at pos={prefix_len}: {:?}", st.calls
        );
        // Bit-for-bit check on every head_raw input (starts with RMS-normed last_hidden) and output (full logits).
        assert_eq!(st.head_inputs.len(), cold_head_inputs.len());
        assert_eq!(st.head_outputs.len(), cold_head_outputs.len());
        for (call_idx, ((hr, hin), (cr, cin))) in st.head_inputs.iter().zip(cold_head_inputs.iter()).enumerate() {
            assert_eq!(*hr, *cr);
            assert_f32_slice_bits_eq(hin, cin, &format!("head_in[{call_idx}] d={depth} p={prefix_len}"));
        }
        for (call_idx, ((hr, hout), (cr, cout))) in st.head_outputs.iter().zip(cold_head_outputs.iter()).enumerate() {
            assert_eq!(*hr, *cr);
            assert_f32_slice_bits_eq(hout, cout, &format!("logits[{call_idx}] d={depth} p={prefix_len}"));
        }
        // Bit-for-bit check on every visit's `prev_gdn` override passed at `pos = prefix_len`.
        let hit_gdn_at_p: Vec<&Vec<f32>> = st
            .gdn_inputs_at
            .iter()
            .filter(|(_, _, p, _)| *p == prefix_len)
            .map(|(_, _, _, v)| v)
            .collect();
        assert_eq!(hit_gdn_at_p.len(), ref_prev_gdn.len());
        for (step, (got_g, exp_g)) in hit_gdn_at_p.iter().zip(ref_prev_gdn.iter()).enumerate() {
            assert_f32_slice_bits_eq(got_g, exp_g, &format!("hit gdn_in[{step}] d={depth} p={prefix_len}"));
        }
        if !cold_gdn_at_prefix.is_empty() {
            assert_eq!(cold_gdn_at_prefix.len(), ref_prev_gdn.len());
            for (step, ((_, _, cold_g), exp_g)) in cold_gdn_at_prefix.iter().zip(ref_prev_gdn.iter()).enumerate() {
                assert_f32_slice_bits_eq(cold_g, exp_g, &format!("cold gdn_in[{step}] d={depth} p={prefix_len}"));
            }
        }
        assert!(
            st.appended.len() >= prefix_len
                && st.appended[..prefix_len].iter().enumerate().all(|(i, (p, _))| *p == i),
            "dspark_draft.append must replay 0..{prefix_len}: {:?}",
            st.appended.iter().map(|a| a.0).collect::<Vec<_>>()
        );
        assert_f32_slice_bits_eq(&st.draft_kv[..prefix_len], &cold_draft_kv, "draft_kv");
    }

    // Verify cache key invalidates on any mismatch (flash_instance_id, prefix_ids, loop_depth,
    // capacity, model_fp, assets_fp, append_seq).
    let base_key = PrefixPrefillKey {
        prefix_ids: vec![1, 2, 3], loop_depth: 1, capacity: 64,
        model_fp: Some([1; 16]), assets_fp: [2; 16], dspark_append_seq: Some(1),
        align_shard: None, align_prefix_cap: None,
    };
    let entry = PrefixPrefillCache {
        flash_instance_id: 42,
        key: base_key.clone(), last_hidden: Vec::new(), prev_gdn: Vec::new(), prefix_taps: Vec::new(),
        last_align_row: None,
    };
    assert!(entry.matches(&base_key));
    assert!(entry.matches_for_flash(42, &base_key));
    assert!(!entry.matches_for_flash(43, &base_key));
    for mutated in [
        PrefixPrefillKey { prefix_ids: vec![1, 2, 4], ..base_key.clone() },
        PrefixPrefillKey { loop_depth: 2, ..base_key.clone() },
        PrefixPrefillKey { capacity: 128, ..base_key.clone() },
        PrefixPrefillKey { model_fp: Some([9; 16]), ..base_key.clone() },
        PrefixPrefillKey { assets_fp: [9; 16], ..base_key.clone() },
        PrefixPrefillKey { dspark_append_seq: Some(2), ..base_key.clone() },
    ] {
        assert!(!entry.matches(&mutated));
        assert!(!entry.matches_for_flash(42, &mutated));
    }
}

#[test]
fn prefix_prefill_cache_rejects_different_flash_instance() {
    let tmp = crate::TempTestDir::new("dsf_pfcache_cross_flash");
    let (cap, frames, pmax, lmax, budget, fp) = (64, 16, 16, 16, 24, [0x88; 16]);
    let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp);
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 1, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None, align_attn: None,
        render_profiles: crate::RenderProfiles::default(),
        solver_override: None,
    };
    write_dspark_audits(&tmp.0, &cfg, true);
    let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
    let sim_a = Arc::new(Mutex::new(StatefulSim::default()));
    let sim_b = Arc::new(Mutex::new(StatefulSim::default()));
    let flash_a = Flash::from_backend(
        Arc::new(SimBe { cap, health: Arc::new(AccelBackendHealth::new()), sim: sim_a.clone() }),
        &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp),
        Some((assets.model_fp(), assets.dims_tuple())),
    ).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    let flash_b = Flash::from_backend(
        Arc::new(SimBe { cap, health: Arc::new(AccelBackendHealth::new()), sim: sim_b.clone() }),
        &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp),
        Some((assets.model_fp(), assets.dims_tuple())),
    ).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    assert_ne!(flash_a.instance_id(), flash_b.instance_id());
    flash_a.activate_npu().unwrap();
    flash_b.activate_npu().unwrap();

    let mut mk_bytes = Vec::with_capacity(16 + 4 * LM_VOCAB);
    mk_bytes.extend_from_slice(crate::dspark::MARKOV_MAGIC);
    mk_bytes.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
    mk_bytes.extend_from_slice(&1u32.to_le_bytes());
    mk_bytes.resize(16 + 4 * LM_VOCAB, 0);
    let markov = MarkovHead::from_bytes(&mk_bytes).unwrap();
    let prefix_ids: Vec<u32> = (0..11).map(|i| 100 + i).collect();
    let params = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };

    let mut cache_slot: Option<PrefixPrefillCache> = None;
    let (mut ba, mut sa, hit_a) = start_dspark_flash_session_with_cache(
        &flash_a, &assets, &cfg, &markov, &prefix_ids, 10, 42, params, &mut cache_slot, &CancelToken::new(),
    ).unwrap();
    assert!(!hit_a);
    let _ = sa.step_until(&mut ba, &markov, 10, params, None, None, &CancelToken::new()).unwrap();
    drop(ba);
    let snap_a_lh = cache_slot.as_ref().unwrap().last_hidden.clone();
    let snap_a_gdn = cache_slot.as_ref().unwrap().prev_gdn.clone();
    assert_eq!(cache_slot.as_ref().unwrap().flash_instance_id, flash_a.instance_id());
    let toks_a = sa.into_result().tokens;

    // Pass `flash_a`'s cache snapshot into `flash_b`: MUST miss, run cold prefill from pos=0,
    // and repopulate `cache_slot` bound to `flash_b.instance_id()`.
    let (mut bb, mut sb, hit_b) = start_dspark_flash_session_with_cache(
        &flash_b, &assets, &cfg, &markov, &prefix_ids, 10, 42, params, &mut cache_slot, &CancelToken::new(),
    ).unwrap();
    assert!(!hit_b, "cross-Flash cache entry MUST be rejected");
    assert_eq!(cache_slot.as_ref().unwrap().flash_instance_id, flash_b.instance_id());
    assert_f32_slice_bits_eq(&cache_slot.as_ref().unwrap().last_hidden, &snap_a_lh, "cross-flash last_hidden");
    for (i, (gb, ga)) in cache_slot.as_ref().unwrap().prev_gdn.iter().zip(snap_a_gdn.iter()).enumerate() {
        assert_f32_slice_bits_eq(gb, ga, &format!("cross-flash prev_gdn[{i}]"));
    }
    let _ = sb.step_until(&mut bb, &markov, 10, params, None, None, &CancelToken::new()).unwrap();
    drop(bb);
    let toks_b = sb.into_result().tokens;
    assert_eq!(toks_b, toks_a);

    {
        let sa_st = sim_a.lock().unwrap();
        let sb_st = sim_b.lock().unwrap();
        assert!(sb_st.calls.iter().any(|c| c.0 == "music0" && c.2 == 0), "flash_b must run cold prefill from pos=0");
        assert_eq!(sb_st.head_outputs.len(), sa_st.head_outputs.len());
        for (i, ((_, hb), (_, ha))) in sb_st.head_outputs.iter().zip(sa_st.head_outputs.iter()).enumerate() {
            assert_f32_slice_bits_eq(hb, ha, &format!("cross-flash logits[{i}]"));
        }
    }

    // Subsequent run on `flash_b` hits its own snapshot.
    let (mut bb2, mut sb2, hit_b2) = start_dspark_flash_session_with_cache(
        &flash_b, &assets, &cfg, &markov, &prefix_ids, 10, 42, params, &mut cache_slot, &CancelToken::new(),
    ).unwrap();
    assert!(hit_b2, "subsequent run on flash_b must hit");
    let _ = sb2.step_until(&mut bb2, &markov, 10, params, None, None, &CancelToken::new()).unwrap();
    drop(bb2);
    assert_eq!(sb2.into_result().tokens, toks_b);
}

#[test]
fn dspark_align_attn_matches_serial_on_partial_accept_early_eos_and_cache_hit() {
    use crate::config::AlignAttnMeta;
    use crate::frontend::PreparedLyricsAlignment;
    use crate::pipeline::align::AlignAttnCollector;
    use crate::pipeline::music::{
        generate_stateful_in_memory_with_align, shard_ids as serial_shard_ids, FallbackLmHead,
    };
    use voice_align::lyric_align::{LyricLineSpec, LyricWordSpec};

    const ALIGN_CAP: usize = 16;
    const VOCAL_COLS: [usize; 4] = [2, 3, 5, 6];

    struct AlignParityState {
        seq_pos_calls: Vec<(String, usize, usize, bool)>,
    }
    struct AlignParitySg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, state: Arc<Mutex<AlignParityState>> }
    impl CompiledSubgraph for AlignParitySg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, ins: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], p: &AccelRunParams) -> Result<(), String> {
            let pos = (p.seq_pos & 0x00FF_FFFF) as usize;
            let n = if self.id == "dspark_draft" && outs.is_empty() {
                return Ok(());
            } else {
                ins[0].data.len() / LM_WIDTH
            };
            let has_align = outs.iter().any(|o| o.name.to_str() == Ok("align_attn"));
            self.state.lock().unwrap().seq_pos_calls.push((self.id.clone(), pos, n, has_align));
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "hidden_out" if self.id == "music5" => {
                        o.data.fill(4.0);
                    }
                    "align_attn" => {
                        for r in 0..n {
                            let abs_p = pos + r;
                            // Position-specific row across ALL columns so reading padded pos 15
                            // instead of valid pos 11 fails bit-for-bit parity immediately.
                            let row = &mut o.data[r * ALIGN_CAP..(r + 1) * ALIGN_CAP];
                            for (c, v) in row.iter_mut().enumerate() {
                                *v = (abs_p as f32 + 1.0) * 0.001 + (c as f32) * 0.0001;
                            }
                            let target_col = if abs_p < 18 { VOCAL_COLS[0] } else { VOCAL_COLS[2] };
                            row[target_col] = 0.80 + (abs_p as f32) * 0.005;
                            row[target_col + 1] = 0.75 + (abs_p as f32) * 0.005;
                        }
                    }
                    "y" if self.id == "head_raw" || self.id == "head" => {
                        for r in 0..n {
                            o.data[r * LM_VOCAB + 2] = 10.0;
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
    }
    struct AlignParityBe { health: Arc<AccelBackendHealth>, state: Arc<Mutex<AlignParityState>> }
    impl AccelBackend for AlignParityBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn probe_subgraph_variants(&self, id: &str, dir: &Path) -> Option<voice_runtime::SubgraphVariantCapabilities> {
            Some(voice_runtime::accel::probe_qnn_ctx_onnx_variants(id, dir))
        }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(AlignParitySg { id: id.to_string(), health: self.health.clone(), info, state: self.state.clone() }))
        }
    }

    let tmp = crate::TempTestDir::new("dsf_align_parity");
    let (cap, frames, pmax, lmax, budget, fp) = (64, 16, 16, 16, 24, [0x77; 16]);
    let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp);
    let align_meta = AlignAttnMeta { shard: "music4".into(), prefix_cap: ALIGN_CAP, lookahead_ms: 0, blank_prob: 0.20 };
    let cfg = AceConfig {
        backend_id: "qnn".into(), target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
        dit_seq: budget + 2 + frames, loop_depth: 2, dit_steps: 2, dit_cache: 0,
        tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
        flat_layout: true, model_fp: Some(fp),
        dspark: Some(DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), append_seqs: None, markov_asset: None }),
        short_dit: None, npu_decoder: None, align_attn: Some(align_meta.clone()),
        render_profiles: crate::RenderProfiles::default(), solver_override: None,
    };
    write_dspark_audits(&tmp.0, &cfg, true);
    std::fs::write(tmp.0.join("head.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}}}}"#)).unwrap();
    // Upgrade music4 audit to declare align_attn.
    let (cw, gr, tr) = (cfg.ctrl_width().unwrap(), DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD);
    std::fs::write(tmp.0.join("music4.audit.json"), format!(
        r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256],"align_attn":[1,{ALIGN_CAP}]}},"v8_inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256],"tap_out":[8,{LM_WIDTH}],"gdn_trace":[{tr},128],"align_attn":[8,{ALIGN_CAP}]}}}}"#
    )).unwrap();

    let state = Arc::new(Mutex::new(AlignParityState { seq_pos_calls: Vec::new() }));
    let serial_state = Arc::new(Mutex::new(AlignParityState { seq_pos_calls: Vec::new() }));
    let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cw, prefill: cfg.prefill };
    let flash = Flash::from_backend(Arc::new(AlignParityBe { health: Arc::new(AccelBackendHealth::new()), state: state.clone() }), &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp), Some((assets.model_fp(), assets.dims_tuple()))).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    flash.activate_npu().unwrap();
    let serial_flash = Flash::from_backend(Arc::new(AlignParityBe { health: Arc::new(AccelBackendHealth::new()), state: serial_state }), &tmp.0, serial_shard_ids(), PerfHint::Burst, Some(exp), true, Some(fp), Some((assets.model_fp(), assets.dims_tuple()))).unwrap().with_npu(Some(voice_hal::NpuCapability::qualcomm(79, true)));
    serial_flash.activate_npu().unwrap();

    let mut mk_bytes = Vec::with_capacity(16 + 4 * LM_VOCAB);
    mk_bytes.extend_from_slice(crate::dspark::MARKOV_MAGIC);
    mk_bytes.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
    mk_bytes.extend_from_slice(&1u32.to_le_bytes());
    mk_bytes.resize(16 + 4 * LM_VOCAB, 0);
    let markov = MarkovHead::from_bytes(&mk_bytes).unwrap();

    let la = PreparedLyricsAlignment {
        prefix_token_indices: VOCAL_COLS.to_vec(),
        lines: vec![
            LyricLineSpec { line_index: 0, text: "line zero".into(), token_start: 0, token_end: 2, words: vec![LyricWordSpec { text: "line".into(), token_start: 0, token_end: 1 }, LyricWordSpec { text: "zero".into(), token_start: 1, token_end: 2 }] },
            LyricLineSpec { line_index: 1, text: "line one".into(), token_start: 2, token_end: 4, words: vec![LyricWordSpec { text: "line".into(), token_start: 2, token_end: 3 }, LyricWordSpec { text: "one".into(), token_start: 3, token_end: 4 }] },
        ],
    };
    let prefix_ids = vec![256u32; 12];
    let params = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };

    // Real serial LM collector baseline (prefix_len=12, 12 tokens -> frames from pos 11..=22).
    let mut serial_col = AlignAttnCollector::try_new(&cfg, &serial_flash, Some(&la)).unwrap().unwrap();
    let serial_toks = generate_stateful_in_memory_with_align(
        &serial_flash, &assets, &cfg, &prefix_ids, 12, 7, params, FallbackLmHead::FusedHead, None, Some(&mut serial_col), &CancelToken::new(),
    ).unwrap();
    let serial_bits: Vec<u32> = serial_col.raw_probs().iter().map(|v| v.to_bits()).collect();
    let serial_tl = serial_col.finish(&la, &align_meta).unwrap();
    assert_eq!(serial_toks.len(), 12);

    // Run 1: cold prefill + DSpark verify (12 tokens) MUST match real serial LM bit-for-bit including frame 0.
    let mut cache_slot = None;
    let col1 = AlignAttnCollector::try_new(&cfg, &flash, Some(&la)).unwrap().unwrap();
    let (mut b1, mut s1, hit1) = start_dspark_flash_session_with_cache_and_align(
        &flash, &assets, &cfg, &markov, &prefix_ids, 12, 7, params, &mut cache_slot, 0, Some(col1), &CancelToken::new(),
    ).unwrap();
    assert!(!hit1);
    let _ = s1.step_until(&mut b1, &markov, 12, params, None, None, &CancelToken::new()).unwrap();
    drop(b1);
    let c1 = s1.take_align_collector().unwrap();
    let toks1 = s1.into_result().tokens;
    assert_eq!(toks1, serial_toks);
    assert_eq!(c1.frames(), 12);
    assert_eq!(c1.raw_probs().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), serial_bits);
    assert_eq!(c1.finish(&la, &align_meta).unwrap(), serial_tl);
    // Verify music4 align_attn was only captured on the final prefill chunk (pos=8, not pos=0).
    let m4_prefill_0 = state.lock().unwrap().seq_pos_calls.iter().find(|c| c.0 == "music4" && c.1 == 0).unwrap().3;
    assert!(!m4_prefill_0);

    // Run 2: prefix cache HIT skips prefill and preserves exact frame 0 & raw rows bit-for-bit.
    state.lock().unwrap().seq_pos_calls.clear();
    let col2 = AlignAttnCollector::try_new(&cfg, &flash, Some(&la)).unwrap().unwrap();
    let (mut b2, mut s2, hit2) = start_dspark_flash_session_with_cache_and_align(
        &flash, &assets, &cfg, &markov, &prefix_ids, 12, 7, params, &mut cache_slot, 0, Some(col2), &CancelToken::new(),
    ).unwrap();
    assert!(hit2);
    let _ = s2.step_until(&mut b2, &markov, 12, params, None, None, &CancelToken::new()).unwrap();
    drop(b2);
    let c2 = s2.take_align_collector().unwrap();
    assert_eq!(s2.into_result().tokens, serial_toks);
    assert_eq!(c2.raw_probs().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), serial_bits);
    assert!(!state.lock().unwrap().seq_pos_calls.iter().any(|c| c.0 == "music4" && c.1 < 12));

    // Run 3: forced cache invalidation (poison cached last_align_row) MUST miss, re-run prefill,
    // repopulate a finite last_align_row, and match serial raw rows bit-for-bit including frame 0.
    state.lock().unwrap().seq_pos_calls.clear();
    cache_slot.as_mut().unwrap().last_align_row.as_mut().unwrap()[VOCAL_COLS[0]] = f32::NAN;
    let col3 = AlignAttnCollector::try_new(&cfg, &flash, Some(&la)).unwrap().unwrap();
    let (mut b3, mut s3, hit3) = start_dspark_flash_session_with_cache_and_align(
        &flash, &assets, &cfg, &markov, &prefix_ids, 12, 7, params, &mut cache_slot, 0, Some(col3), &CancelToken::new(),
    ).unwrap();
    assert!(!hit3, "poisoned cached last_align_row MUST trigger cache miss");
    let _ = s3.step_until(&mut b3, &markov, 12, params, None, None, &CancelToken::new()).unwrap();
    drop(b3);
    let c3 = s3.take_align_collector().unwrap();
    assert_eq!(s3.into_result().tokens, serial_toks);
    assert_eq!(c3.raw_probs().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), serial_bits);
    assert!(cache_slot.as_ref().unwrap().last_align_row.as_ref().unwrap().iter().all(|v| v.is_finite()));
    assert!(state.lock().unwrap().seq_pos_calls.iter().any(|c| c.0 == "music4" && c.1 == 8 && c.3));

    // Run 4: forced cache key invalidation (align_prefix_cap mismatch) MUST miss and recompute cleanly.
    state.lock().unwrap().seq_pos_calls.clear();
    cache_slot.as_mut().unwrap().key.align_prefix_cap = Some(ALIGN_CAP - 1);
    let col4 = AlignAttnCollector::try_new(&cfg, &flash, Some(&la)).unwrap().unwrap();
    let (mut b4, mut s4, hit4) = start_dspark_flash_session_with_cache_and_align(
        &flash, &assets, &cfg, &markov, &prefix_ids, 12, 7, params, &mut cache_slot, 0, Some(col4), &CancelToken::new(),
    ).unwrap();
    assert!(!hit4, "mutated cache key align_prefix_cap MUST trigger cache miss");
    let _ = s4.step_until(&mut b4, &markov, 12, params, None, None, &CancelToken::new()).unwrap();
    drop(b4);
    let c4 = s4.take_align_collector().unwrap();
    assert_eq!(s4.into_result().tokens, serial_toks);
    assert_eq!(c4.raw_probs().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), serial_bits);
    assert!(state.lock().unwrap().seq_pos_calls.iter().any(|c| c.0 == "music4" && c.1 == 8 && c.3));

    // Run 3: Distinct per-position raw attention rows & distinct draft/target tokens covering
    // partial accept + replacement, bonus token, tail step (pos + b > cap), early EOS, and cache key invalidation.
    struct RawParityBe { cap: usize, target_seq: Vec<usize>, eos_at: Option<usize> }
    impl RawParityBe {
        fn row(abs_pos: usize) -> Vec<f32> {
            let mut r = vec![0.0f32; ALIGN_CAP];
            for (c, v) in r.iter_mut().enumerate() {
                *v = (abs_pos as f32 + 1.0) * 0.001 + (c as f32) * 0.0001;
            }
            r
        }
    }
    impl DsparkBackend for RawParityBe {
        fn block_size(&self) -> usize { DSPARK_BLOCK_SIZE }
        fn vocab_size(&self) -> usize { LM_VOCAB }
        fn capacity(&self) -> usize { self.cap }
        fn gdn_layers_per_shard(&self) -> usize { DSPARK_GDN_LAYERS_PER_SHARD }
        fn num_visits(&self) -> usize { 1 }
        fn draft_logits(&mut self, pos: usize, _: usize, _: &CancelToken) -> Result<Vec<f32>, TtsError> {
            let mut l = vec![-10.0f32; DSPARK_BLOCK_SIZE * LM_VOCAB];
            // Agree on offsets 0..2, diverge on offset 2 (forces partial accept + replacement on round 1),
            // agree on all 7 drafts on round 2 (forces full accept + bonus token).
            for r in 0..DSPARK_BLOCK_SIZE {
                let abs_next = pos + r + 1;
                let draft_tok = if abs_next == 15 { 99 } else { self.target_seq.get(abs_next - 12).copied().unwrap_or(2) };
                l[r * LM_VOCAB + draft_tok] = 10.0;
            }
            Ok(l)
        }
        fn verify_block(&mut self, pos: usize, _: &[usize], _: &[Option<&[f32]>], _: &CancelToken) -> Result<VerifyOutput, TtsError> {
            let mut l = vec![-10.0f32; DSPARK_BLOCK_SIZE * LM_VOCAB];
            let mut eos = vec![(-10.0f32, -10.0f32); DSPARK_BLOCK_SIZE];
            let mut align = Vec::with_capacity(DSPARK_BLOCK_SIZE * ALIGN_CAP);
            for r in 0..DSPARK_BLOCK_SIZE {
                let abs_next = pos + r + 1;
                let tok = self.target_seq.get(abs_next - 12).copied().unwrap_or(2);
                l[r * LM_VOCAB + tok] = 10.0;
                if self.eos_at == Some(abs_next - 12) { eos[r] = (100.0, -10.0); }
                align.extend_from_slice(&Self::row(pos + r));
            }
            Ok(VerifyOutput {
                logits: l, eos_logits: eos, taps: vec![0.0; DSPARK_BLOCK_SIZE * DSPARK_TAP_TOTAL_DIM],
                gdn_outs: vec![vec![0.0; GDN_SHARD_ELEMS]], gdn_traces: vec![vec![0.0; TRACE_SHARD_ELEMS]],
                align_attn: Some(align),
            })
        }
        fn verify_single(&mut self, pos: usize, _: usize, _: &[Option<&[f32]>], _: &CancelToken) -> Result<VerifySingleOutput, TtsError> {
            let mut l = vec![-10.0f32; LM_VOCAB];
            let abs_next = pos + 1;
            let tok = self.target_seq.get(abs_next - 12).copied().unwrap_or(2);
            l[tok] = 10.0;
            let eos = if self.eos_at == Some(abs_next - 12) { (100.0, -10.0) } else { (-10.0, -10.0) };
            Ok(VerifySingleOutput { logits: l, eos_logit: eos, gdn_outs: vec![vec![0.0; GDN_SHARD_ELEMS]], align_attn: Some(Self::row(pos)) })
        }
        fn append_kv(&mut self, _: usize, _: &[f32], _: usize, _: &CancelToken) -> Result<(), TtsError> { Ok(()) }
    }

    let target_seq: Vec<usize> = (0..16).map(|i| 10 + i).collect();
    // (a) Partial accept + reject/replace + bonus token + tail step (cap=26, prefix=12, max=14 -> tail at pos=19..25).
    let mut full_be = RawParityBe { cap: 26, target_seq: target_seq.clone(), eos_at: None };
    let mut full_sess = DsparkSession::new(&full_be, &markov, 12, target_seq[0], vec![vec![0.0; GDN_SHARD_ELEMS]], false, 14, 1).unwrap();
    let col_full = AlignAttnCollector::try_new(&cfg, &flash, Some(&la)).unwrap().unwrap();
    full_sess.attach_align_collector(col_full, &RawParityBe::row(11)).unwrap();
    let done_full = full_sess.step_until(&mut full_be, &markov, 14, params, None, None, &CancelToken::new()).unwrap();
    assert!(done_full);
    let c_full = full_sess.take_align_collector().unwrap();
    let full_res = full_sess.into_result();
    assert_eq!(full_res.tokens, target_seq[..14]);
    assert!(full_res.stats.rollbacks >= 1 && full_res.stats.tail_steps >= 1);
    let mut expected_raw = Vec::new();
    for abs_p in 11..25usize {
        let r = RawParityBe::row(abs_p);
        for &idx in &VOCAL_COLS { expected_raw.push(r[idx]); }
    }
    assert_eq!(c_full.frames(), 14);
    assert_eq!(
        c_full.raw_probs().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected_raw.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "DSpark raw compact align rows must match serial oracle bit-for-bit"
    );

    // (b) Early EOS mid-block discards EOS-predicting row (eos at token index 5 -> 5 tokens, 5 frames).
    let mut eos_be = RawParityBe { cap: 32, target_seq: target_seq.clone(), eos_at: Some(5) };
    let mut eos_sess = DsparkSession::new(&eos_be, &markov, 12, target_seq[0], vec![vec![0.0; GDN_SHARD_ELEMS]], false, 16, 1).unwrap();
    let col_eos = AlignAttnCollector::try_new(&cfg, &flash, Some(&la)).unwrap().unwrap();
    eos_sess.attach_align_collector(col_eos, &RawParityBe::row(11)).unwrap();
    assert!(eos_sess.step_until(&mut eos_be, &markov, 16, params, None, None, &CancelToken::new()).unwrap());
    let c_eos = eos_sess.take_align_collector().unwrap();
    let eos_res = eos_sess.into_result();
    assert_eq!(eos_res.tokens.len(), 5);
    assert_eq!(c_eos.frames(), 5);
    assert_eq!(c_eos.raw_probs(), &expected_raw[..5 * VOCAL_COLS.len()]);

    // (c) Prefix cache invalidates when align_shard changes.
    let mut other_cfg = cfg.clone();
    other_cfg.align_attn.as_mut().unwrap().shard = "music5".into();
    let k_orig = PrefixPrefillKey::from_run(&cfg, &assets, &prefix_ids);
    let k_other = PrefixPrefillKey::from_run(&other_cfg, &assets, &prefix_ids);
    assert_ne!(k_orig, k_other);
}
