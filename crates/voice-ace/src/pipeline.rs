//! End-to-end staged ACE Music Flash pipeline (TextEnc -> LM -> Multi-Window DiT -> Streaming iSTFT).

use std::{cell::RefCell, path::{Path, PathBuf}, sync::{Arc, Mutex}};
use voice_contract::{CancelToken, TtsError};
use voice_runtime::{AccelBackend, LoadedModel};
use crate::{
    assets::AceAssets,
    audio::{LatentDecoder, StreamingLatentDecoder, ACE_CHANNELS, ACE_SAMPLE_RATE, ACE_SAMPLES_PER_LATENT},
    config::{AceConfig, DIT_HIDDEN_DIM, LM_WIDTH},
    flow, frontend::{prepare_song, SongPrompt}, invalid,
    music::{self, SampleParams}, perf_hint_from_env, vk_decoder::VkAceDecoder, wall_ms, ExpectedRecurrent, Flash,
};

const FLOW_SHARDS: [&str; 6] = ["front_cond", "front_step", "dit0", "dit1", "dit2", "tail"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MusicStage { EncodingText, ComposingLm, RenderingFlow, DecodingAudio }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusicProgress { pub stage: MusicStage, pub current: usize, pub total: usize }

#[derive(Debug, Clone)]
pub struct MusicRequest {
    pub prompt: SongPrompt, pub seed: u64, pub sample_params: SampleParams,
    pub dit_steps: Option<usize>, pub dit_cache: Option<u32>, pub loop_depth: Option<usize>,
    pub initial_reference_latents: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StageTimings { pub text_ms: f64, pub lm_ms: f64, pub flow_ms: f64, pub decode_ms: f64, pub total_ms: f64 }

#[derive(Debug, Clone)]
pub struct GeneratedSongInfo {
    pub sample_rate: u32, pub channels: usize, pub frames: usize, pub total_samples: usize,
    pub music_tokens: Vec<usize>, pub latents: Vec<f32>, pub timings: StageTimings, pub resolved_language: String,
}

#[derive(Debug, Clone)]
pub struct GeneratedSong {
    pub pcm_stereo: Vec<f32>, pub sample_rate: u32, pub channels: usize, pub frames: usize,
    pub music_tokens: Vec<usize>, pub latents: Vec<f32>, pub timings: StageTimings, pub resolved_language: String,
}

/// Staged ACE Music pipeline that activates and parks each subgraph group sequentially.
pub struct AceMusicPipeline {
    assets: Arc<AceAssets>,
    cfg: AceConfig,
    runtime_dir: PathBuf,
    bundle_dir: PathBuf,
    decoder: Arc<dyn LatentDecoder>,
    backend_override: Option<Arc<dyn AccelBackend>>,
    in_flight: Mutex<()>,
}

impl AceMusicPipeline {
    pub fn open(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, vk_mode: i32) -> Result<Self, TtsError> {
        cfg.verify_against_assets(&assets)?;
        let decoder = Arc::new(VkAceDecoder::open_auto(Some(&runtime_dir), assets.vk_decoder_blob()?, vk_mode)?);
        Ok(Self::with_decoder(assets, runtime_dir, bundle_dir, cfg, decoder))
    }
    pub fn with_decoder(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, decoder: Arc<dyn LatentDecoder>) -> Self {
        Self { assets, cfg, runtime_dir, bundle_dir, decoder, backend_override: None, in_flight: Mutex::new(()) }
    }
    pub fn with_backend_and_decoder(assets: Arc<AceAssets>, bundle_dir: PathBuf, cfg: AceConfig, backend: Arc<dyn AccelBackend>, decoder: Arc<dyn LatentDecoder>) -> Self {
        Self { assets, cfg, runtime_dir: PathBuf::new(), bundle_dir, decoder, backend_override: Some(backend), in_flight: Mutex::new(()) }
    }
    pub fn bundle_dir(&self) -> &Path { &self.bundle_dir }
    pub fn config(&self) -> &AceConfig { &self.cfg }
    pub fn is_healthy(&self) -> bool {
        !self.backend_override.as_ref().is_some_and(|b| b.health().is_poisoned())
    }

    fn effective_config(&self, req: &MusicRequest) -> Result<AceConfig, TtsError> {
        let mut cfg = self.cfg.clone();
        if let Some(s) = req.dit_steps { cfg.dit_steps = s; }
        if let Some(c) = req.dit_cache { cfg.dit_cache = c; }
        if let Some(d) = req.loop_depth { cfg.loop_depth = d; }
        cfg.verify_against_assets(&self.assets)?;
        Ok(cfg)
    }

    fn with_group<T>(&self, cfg: &AceConfig, ids: &[&str], cancel: &CancelToken, f: impl FnOnce(&Flash) -> Result<T, TtsError>) -> Result<T, TtsError> {
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let flash = match &self.backend_override {
            Some(be) => {
                let exp = ExpectedRecurrent { capacity: cfg.capacity, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width()?, prefill: cfg.prefill };
                Flash::from_backend(be.clone(), &self.bundle_dir, ids, perf_hint_from_env(), Some(exp), cfg.flat_layout, cfg.model_fp, Some((self.assets.model_fp(), self.assets.dims_tuple())))?
            }
            None => Flash::open_with_dirs(&self.runtime_dir, &self.bundle_dir, ids, cfg, &self.assets)?,
        };
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        flash.activate_npu()?;
        let res = f(&flash);
        let _ = flash.park_npu();
        res
    }

    /// Run all stages end-to-end, streaming interleaved 48 kHz stereo PCM chunks as windows finalize.
    pub fn generate_streaming(
        &self, req: &MusicRequest, cancel: &CancelToken,
        on_progress: &mut dyn FnMut(MusicProgress), on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<GeneratedSongInfo, TtsError> {
        let _in_flight = self.in_flight.try_lock()
            .map_err(|_| TtsError::Internal("AceMusicPipeline generation already in progress".into()))?;
        let (t_total, cfg) = (wall_ms(), self.effective_config(req)?);
        req.sample_params.validate()?;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let max_frames = cfg.capacity.min(cfg.frames.saturating_mul(16)).max(cfg.frames);
        let prepared = prepare_song(&req.prompt, self.assets.tokenizer(), self.assets.special_tokens(), &cfg, max_frames)?;
        let (p_len, l_len) = (prepared.prompt_ids.len(), prepared.lyrics_ids.len());
        let exp_l = cfg.lyrics_max.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("lyrics_max * DIT_HIDDEN_DIM overflow"))?;
        let keep_l = l_len.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("l_len * DIT_HIDDEN_DIM overflow"))?;
        let exp_p = cfg.prompt_max.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("prompt_max * DIT_HIDDEN_DIM overflow"))?;
        let keep_p = p_len.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("p_len * DIT_HIDDEN_DIM overflow"))?;

        // Stage 1: EncodingText (lyrics0/1 then prompt0/1, never both resident).
        let t_text = wall_ms();
        let lyrics_in = self.assets.embed_lyrics(&prepared.lyrics_ids, cfg.lyrics_max)?;
        let mut lyrics_proj = self.with_group(&cfg, &["lyrics0", "lyrics1"], cancel, |m| {
            let mid = m.run("lyrics0", &lyrics_in, cancel)?; m.run("lyrics1", &mid, cancel)
        })?;
        if lyrics_proj.len() != exp_l { return Err(invalid("lyrics1 output length mismatch")); }
        lyrics_proj.truncate(keep_l);
        on_progress(MusicProgress { stage: MusicStage::EncodingText, current: 1, total: 2 });
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }

        let prompt_in = self.assets.embed_prompt(&prepared.prompt_ids, cfg.prompt_max)?;
        let mut prompt_proj = self.with_group(&cfg, &["prompt0", "prompt1"], cancel, |m| {
            let mid = m.run("prompt0", &prompt_in, cancel)?; m.run("prompt1", &mid, cancel)
        })?;
        if prompt_proj.len() != exp_p { return Err(invalid("prompt1 output length mismatch")); }
        prompt_proj.truncate(keep_p);
        on_progress(MusicProgress { stage: MusicStage::EncodingText, current: 2, total: 2 });
        let text_ms = wall_ms() - t_text;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }

        // Stage 2: ComposingLm (music0..5 + write + head).
        let t_lm = wall_ms();
        let music_tokens = self.with_group(&cfg, music::shard_ids(), cancel, |m| {
            let mut lm_prog = |cur, tot| on_progress(MusicProgress { stage: MusicStage::ComposingLm, current: cur, total: tot });
            music::generate_stateful_in_memory(m, &self.assets, &cfg, &prepared.lm_prefix_ids, prepared.target_frames, req.seed, req.sample_params, Some(&mut lm_prog), cancel)
        })?;
        let lm_ms = wall_ms() - t_lm;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        if music_tokens.len() < 2 { return Err(invalid("music LM emitted fewer than 2 tokens")); }

        // Stage 3: RenderingFlow + incremental DecodingAudio (48 kHz Stereo iSTFT).
        let (t_flow_wall, mut decode_ms) = (wall_ms(), 0.0f64);
        let mut stream_dec = StreamingLatentDecoder::new(self.decoder.clone());
        let target_samples = music_tokens.len()
            .checked_mul(ACE_SAMPLES_PER_LATENT)
            .and_then(|n| n.checked_mul(ACE_CHANNELS))
            .ok_or_else(|| invalid("target_samples overflow"))?;
        let latents = self.with_group(&cfg, &FLOW_SHARDS, cancel, |m| {
            let prog_cell = RefCell::new(&mut *on_progress);
            let mut flow_prog = |cur, tot| (prog_cell.borrow_mut())(MusicProgress { stage: MusicStage::RenderingFlow, current: cur, total: tot });
            let mut on_win = |finalized: &[f32], _fin_frames: usize, is_final: bool| -> Result<(), TtsError> {
                let td = wall_ms();
                stream_dec.push_finalized_latents(finalized, is_final, |f, dst| self.assets.silence_latent_row(f, dst), cancel, on_pcm_chunk)?;
                decode_ms += wall_ms() - td;
                if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
                (prog_cell.borrow_mut())(MusicProgress { stage: MusicStage::DecodingAudio, current: stream_dec.emitted_samples(), total: target_samples });
                Ok(())
            };
            flow::render_multi_window_latents_streaming(
                m, &self.assets, &cfg, &prompt_proj, &lyrics_proj, &music_tokens,
                req.seed, req.initial_reference_latents.as_deref(), Some(&mut flow_prog), &mut on_win, cancel,
            )
        })?;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let flow_ms = (wall_ms() - t_flow_wall - decode_ms).max(0.0);
        let timings = StageTimings { text_ms, lm_ms, flow_ms, decode_ms, total_ms: wall_ms() - t_total };
        Ok(GeneratedSongInfo {
            sample_rate: ACE_SAMPLE_RATE, channels: ACE_CHANNELS, frames: music_tokens.len(),
            total_samples: stream_dec.emitted_samples(), music_tokens, latents, timings, resolved_language: prepared.resolved_language,
        })
    }

    pub fn generate_song(&self, req: &MusicRequest, cancel: &CancelToken, on_progress: &mut dyn FnMut(MusicProgress)) -> Result<GeneratedSong, TtsError> {
        let mut pcm_stereo = Vec::new();
        let info = self.generate_streaming(req, cancel, on_progress, &mut |c| pcm_stereo.extend_from_slice(c))?;
        Ok(GeneratedSong {
            pcm_stereo, sample_rate: info.sample_rate, channels: info.channels, frames: info.frames,
            music_tokens: info.music_tokens, latents: info.latents, timings: info.timings, resolved_language: info.resolved_language,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{ACE_STFT_BINS, ACE_STFT_STEPS, DECODER_CHUNK_FRAMES, DECODER_SPEC_FLOATS};
    use crate::config::{LATENT_DIM, LM_VOCAB, TEXT_DIM};
    use voice_hal::plugin_abi::{AccelInfo, AccelRunParams, TensorIn, TensorOut};
    use voice_runtime::{AccelBackendHealth, AccelTarget, CompiledSubgraph, PerfHint};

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
        put("front_cond", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{},128]}},"outputs":{{"y":[{f},{DIT_HIDDEN_DIM}]}}}}"#, f * 37));
        put("front_step", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{},128]}},"outputs":{{"y":[{},{DIT_HIDDEN_DIM}]}}}}"#, f + 2, f + 1));
        for id in ["dit0", "dit1", "dit2"] {
            put(id, format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{ds},{DIT_HIDDEN_DIM}],"valid_mask":[{ds},1]}},"outputs":{{"y":[{ds},{DIT_HIDDEN_DIM}]}}}}"#));
        }
        put("tail", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{ds},{DIT_HIDDEN_DIM}],"valid_mask":[{ds},1]}},"outputs":{{"y":[{f},{LATENT_DIM}]}}}}"#));
    }

    #[test]
    fn mock_pipeline_runs_end_to_end_multi_window_cancel_and_validation() {
        let tmp = crate::TempTestDir::new("pipe");
        // frames=72 (max time_embed tick=15 < 16 synthetic rows), 5.5s -> 137 frames (3 DiT windows, 2 decoder chunks).
        let (cap, frames, pmax, lmax, budget, fp) = (512, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp),
        };
        write_audits(&tmp.0, &cfg);
        let (dec_calls, opened) = (Arc::new(std::sync::atomic::AtomicUsize::new(0)), Arc::new(Mutex::new(Vec::new())));
        let pipe = AceMusicPipeline::with_backend_and_decoder(assets, tmp.0.clone(), cfg.clone(), Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }), Arc::new(MockDec(dec_calls.clone())));
        let req = MusicRequest {
            prompt: SongPrompt { caption: "ambient lofi beat".into(), lyrics: "".into(), duration_secs: 5.5, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 7, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        let (mut stages, mut chunks, mut streamed) = (Vec::new(), 0usize, Vec::new());
        let info = pipe.generate_streaming(&req, &CancelToken::new(), &mut |p| stages.push(p), &mut |c| { chunks += 1; streamed.extend_from_slice(c); }).unwrap();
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
            if p.stage == MusicStage::EncodingText && p.current == 1 && reenter_err.is_empty() {
                reenter_err = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap_err().to_string();
            }
        });
        assert!(reenter_err.contains("already in progress"), "got: {reenter_err}");

        // Regression: cancel inside final (2nd) on_pcm_chunk returns Cancelled and omits final DecodingAudio progress.
        let (fin_tok, mut fin_chunks, mut fin_prog) = (CancelToken::new(), 0usize, Vec::new());
        assert!(matches!(
            pipe.generate_streaming(&req, &fin_tok, &mut |p| fin_prog.push(p), &mut |_| {
                fin_chunks += 1;
                if fin_chunks == 2 { fin_tok.cancel(); }
            }),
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
}
