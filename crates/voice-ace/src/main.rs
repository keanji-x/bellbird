//! Manifest-driven CLI runner for ACE Music Flash on Bellbird ABI v3 plugins.

use std::{
    fs,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use voice_ace::{
    config::{AceConfig, DIT_HIDDEN_DIM, LATENT_DIM, MUSIC_EMB_DIM, TEXT_DIM, TIME_ROWS},
    flow, load_f32, music, save_f32, wall_ms, Flash,
};
use voice_contract::CancelToken;
use voice_hal::DeviceProfile;
use voice_runtime::EngineRuntime;

type AppResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn mul(a: usize, b: usize) -> AppResult<usize> {
    a.checked_mul(b).ok_or_else(|| "size overflow".into())
}

fn add(a: usize, b: usize) -> AppResult<usize> {
    a.checked_add(b).ok_or_else(|| "size overflow".into())
}

struct CliArgs {
    stage: String,
    manifest: PathBuf,
    compiled_dir: Option<PathBuf>,
    data_dir: PathBuf,
    out_dir: PathBuf,
    arch: Option<u16>,
    tokens: Option<usize>,
    quality_profile: Option<flow::QualityProfile>,
    depth: Option<usize>,
    dit_steps: Option<usize>,
    dit_cache: Option<u32>,
    seed: u64,
    replay_ids: Option<PathBuf>,
}

fn parse_args(args: &[String]) -> AppResult<CliArgs> {
    let (mut stage, mut manifest, mut compiled_dir, mut replay_ids) = (None, None, None, None);
    let (mut data_dir, mut out_dir) = (PathBuf::from("."), PathBuf::from("."));
    let (mut arch, mut tokens, mut quality_profile, mut depth, mut dit_steps, mut dit_cache) =
        (None, None, None, None, None, None);
    let mut seed = 43u64;
    let mut i = 0;
    while i < args.len() {
        let take = |idx: &mut usize, flag: &str| -> AppResult<&str> {
            *idx += 1;
            args.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}").into())
        };
        match args[i].as_str() {
            "--manifest" => manifest = Some(PathBuf::from(take(&mut i, "--manifest")?)),
            "--compiled-dir" => compiled_dir = Some(PathBuf::from(take(&mut i, "--compiled-dir")?)),
            "--data-dir" => data_dir = PathBuf::from(take(&mut i, "--data-dir")?),
            "--out-dir" => out_dir = PathBuf::from(take(&mut i, "--out-dir")?),
            "--arch" => arch = Some(take(&mut i, "--arch")?.parse()?),
            "--tokens" => tokens = Some(take(&mut i, "--tokens")?.parse()?),
            "--quality-profile" => {
                quality_profile = Some(flow::QualityProfile::parse_str(take(&mut i, "--quality-profile")?)?);
            }
            "--depth" => depth = Some(take(&mut i, "--depth")?.parse()?),
            "--dit-steps" => dit_steps = Some(take(&mut i, "--dit-steps")?.parse()?),
            "--dit-cache" => dit_cache = Some(take(&mut i, "--dit-cache")?.parse()?),
            "--seed" => seed = take(&mut i, "--seed")?.parse()?,
            "--replay-ids" => replay_ids = Some(PathBuf::from(take(&mut i, "--replay-ids")?)),
            other if other.starts_with('-') => return Err(format!("unknown flag: {other}").into()),
            pos if stage.is_none() => stage = Some(pos.to_string()),
            extra => return Err(format!("unexpected arg: {extra}").into()),
        }
        i += 1;
    }
    let stage = stage.ok_or("expected stage: text, music, replay, flow, decode, probe, or song")?;
    let manifest = manifest.unwrap_or_else(|| {
        compiled_dir
            .as_deref()
            .unwrap_or_else(|| Path::new("."))
            .join("..")
            .join("bundle_manifest.json")
    });
    Ok(CliArgs {
        stage,
        manifest,
        compiled_dir,
        data_dir,
        out_dir,
        arch,
        tokens,
        quality_profile,
        depth,
        dit_steps,
        dit_cache,
        seed,
        replay_ids,
    })
}

struct Runner {
    runtime: EngineRuntime,
    compiled_dir: PathBuf,
    data_dir: PathBuf,
    out_dir: PathBuf,
    cfg: AceConfig,
    cancel: CancelToken,
}

impl Runner {
    fn group<T>(&self, ids: &[&str], f: impl FnOnce(&Flash) -> AppResult<T>) -> AppResult<T> {
        let handle = self
            .runtime
            .register_loaded(Arc::new(Flash::open_with_config(&self.compiled_dir, ids, &self.cfg)?))?;
        let res = (|| {
            let _lease = self.runtime.acquire_npu_lease(handle)?;
            let model = self.runtime.get_typed::<Flash>(handle)?;
            if self.runtime.npu_owner() != Some(handle) {
                return Err("missing exclusive NPU owner".into());
            }
            f(&model)
        })();
        self.runtime.unload(handle)?;
        res
    }

    fn has(&self, id: &str) -> bool {
        self.compiled_dir.join(id).join("audit.json").is_file()
    }

    fn encode(&self) -> AppResult<()> {
        let t0 = wall_ms();
        let lyrics_ids = if self.has("words2") { vec!["lyrics0", "lyrics1", "words2"] } else { vec!["lyrics0", "lyrics1"] };
        let prompt_ids = if self.has("prompt2") { vec!["prompt0", "prompt1", "prompt2"] } else { vec!["prompt0", "prompt1"] };
        for (name, len, ids) in [("lyrics", self.cfg.lyrics_len, lyrics_ids), ("prompt", self.cfg.prompt_len, prompt_ids)] {
            let t_s = wall_ms();
            let (mut load_ms, mut infer_ms) = (0.0, 0.0);
            let input = load_f32(&self.data_dir.join(format!("{name}.emb")), mul(len, TEXT_DIM)?)?;
            let out = self.group(&ids, |model| {
                let t_l = wall_ms();
                load_ms = t_l - t_s;
                let mut x = input;
                for id in &ids {
                    x = model.run(id, &x, &self.cancel)?;
                }
                infer_ms = wall_ms() - t_l;
                Ok(x)
            })?;
            println!("text_{name} len={len} load_ms={load_ms:.1} infer_ms={infer_ms:.1}");
            save_f32(&self.out_dir.join(format!("{name}.encoded")), &out)?;
        }
        println!("text_total wall_ms={:.1}", wall_ms() - t0);
        Ok(())
    }

    fn flow(&self, ids_path: &Path) -> AppResult<()> {
        let (frames, dit_seq, prefix_rows) = (self.cfg.frames, self.cfg.dit_seq, self.cfg.dit_prefix());
        let (latent_size, time_floats) = (mul(frames, LATENT_DIM)?, mul(TIME_ROWS, LATENT_DIM)?);
        let (prompt_f, lyrics_f) = (mul(self.cfg.prompt_len, TEXT_DIM)?, mul(self.cfg.lyrics_len, TEXT_DIM)?);
        let text_off = add(latent_size, time_floats)?;
        let lyrics_off = add(text_off, prompt_f)?;
        let mut packed = load_f32(&self.data_dir.join("condition"), self.cfg.condition_floats()?)?;
        packed[text_off..lyrics_off].copy_from_slice(&load_f32(&self.out_dir.join("prompt.encoded"), prompt_f)?);
        packed[lyrics_off..add(lyrics_off, lyrics_f)?].copy_from_slice(&load_f32(&self.out_dir.join("lyrics.encoded"), lyrics_f)?);

        let ids = music::read_ids(ids_path, frames)?;
        let mut table = fs::File::open(self.data_dir.join("dit_emb"))?;
        let (music_floats, row_bytes) = (mul(frames, MUSIC_EMB_DIM)?, mul(MUSIC_EMB_DIM, 4)?);
        let music_off = packed.len().checked_sub(music_floats).ok_or("condition shorter than music embeddings")?;
        let mut row_buf = vec![0u8; row_bytes];
        for (i, id) in ids.iter().enumerate() {
            let off = u64::try_from(mul(*id, row_bytes)?).map_err(|_| "dit_emb offset overflow")?;
            table.seek(SeekFrom::Start(off))?;
            table.read_exact(&mut row_buf)?;
            let dst_row = add(music_off, mul(i, MUSIC_EMB_DIM)?)?;
            for (j, &b) in row_buf.as_chunks::<4>().0.iter().enumerate() {
                packed[dst_row + j] = f32::from_le_bytes(b);
            }
        }

        let split_front = self.has("front_cond") && self.has("front_step");
        let dit_blocks = if self.has("dit0") { vec!["dit0", "dit1", "dit2", "tail"] } else { vec!["flow0", "flow1", "flow2", "flow3", "flow4", "flow5", "tail"] };
        let mut graphs = if split_front { vec!["front_cond", "front_step"] } else { vec!["front"] };
        graphs.extend_from_slice(&dit_blocks);
        let (dit_floats, t_off, audio_off, delta_len) = (
            mul(dit_seq, DIT_HIDDEN_DIM)?,
            mul(prefix_rows.checked_sub(1).ok_or("dit_prefix underflow")?, DIT_HIDDEN_DIM)?,
            mul(prefix_rows, DIT_HIDDEN_DIM)?,
            mul(add(1, frames)?, DIT_HIDDEN_DIM)?,
        );
        let (state, solver, t_open) = (packed[..latent_size].to_vec(), self.cfg.effective_solver()?, wall_ms());
        let has_dit01 = dit_blocks.len() == 4 && dit_blocks[0] == "dit0" && dit_blocks[1] == "dit1";
        if matches!(solver.cache, flow::FlowCachePolicy::TaylorSeerDit01 { .. }) && !has_dit01 {
            return Err("TaylorSeer caching requires dit0/dit1/dit2/tail shard layout".into());
        }
        let cache_policy = if has_dit01 { &solver.cache } else { &flow::FlowCachePolicy::None };
        self.group(&graphs, |model| {
            let t_loaded = wall_ms();
            let base = if split_front {
                packed[..text_off].fill(0.0);
                let b = model.run("front_cond", &packed, &self.cancel)?;
                if b.len() != dit_floats { return Err("front_cond size mismatch".into()); }
                Some(b)
            } else { None };
            let (mut step_in, mut dit_in) = (vec![0.0; text_off], vec![0.0; dit_floats]);
            let mut residual_cache = flow::FlowResidualCache::new(cache_policy);
            let (mut nfe, mut cached_nfe): (usize, usize) = (0, 0);
            let mut predict = |x_cur: &[f32], t: f32, cache_action: flow::CacheStepAction| -> Result<Vec<f32>, voice_contract::TtsError> {
                let to_err = |e: Box<dyn std::error::Error>| voice_contract::TtsError::Internal(e.to_string());
                nfe += 1;
                let front_out: Vec<f32>;
                let block0_in: &[f32] = if let Some(ref base_buf) = base {
                    step_in[..latent_size].copy_from_slice(x_cur);
                    flow::fill_time_embed(&mut step_in[latent_size..text_off], t)?;
                    let delta = model.run("front_step", &step_in, &self.cancel)?;
                    if delta.len() != delta_len {
                        return Err(voice_contract::TtsError::InvalidModel("front_step size mismatch".into()));
                    }
                    dit_in.copy_from_slice(base_buf);
                    let t_end = add(t_off, DIT_HIDDEN_DIM).map_err(to_err)?;
                    dit_in[t_off..t_end].copy_from_slice(&delta[..DIT_HIDDEN_DIM]);
                    for (d, s) in dit_in[audio_off..dit_floats].iter_mut().zip(&delta[DIT_HIDDEN_DIM..delta_len]) { *d += *s; }
                    &dit_in
                } else {
                    packed[..latent_size].copy_from_slice(x_cur);
                    flow::fill_time_embed(&mut packed[latent_size..text_off], t)?;
                    front_out = model.run("front", &packed, &self.cancel)?;
                    &front_out
                };
                let mut x = if has_dit01 {
                    let (h1, reused) = residual_cache.eval_dit01(
                        block0_in,
                        t,
                        cache_action,
                        |inp| model.run("dit0", inp, &self.cancel),
                        |inp| model.run("dit1", inp, &self.cancel),
                    )?;
                    if reused {
                        cached_nfe += 1;
                    }
                    h1
                } else {
                    let h0 = model.run(dit_blocks[0], block0_in, &self.cancel)?;
                    model.run(dit_blocks[1], &h0, &self.cancel)?
                };
                for id in &dit_blocks[2..] { x = model.run(id, &x, &self.cancel)?; }
                if x.len() != latent_size {
                    return Err(voice_contract::TtsError::InvalidModel("bad velocity size".into()));
                }
                Ok(x)
            };
            let result = flow::solve_standalone_ab3_spec(state, &solver, &mut predict)?;
            let infer_ms = wall_ms() - t_loaded;
            println!(
                "flow frames={frames} dit_seq={dit_seq} steps={} cache={} rk2={} nfe={nfe} cached_mid={cached_nfe} load_ms={:.1} infer_ms={infer_ms:.1} flow_rtf={:.3}",
                solver.steps,
                cache_policy_label(&solver.cache),
                solver.use_rk2,
                t_loaded - t_open,
                (infer_ms / 1000.0) / (frames as f64 / 25.0),
            );
            Ok(save_f32(&self.out_dir.join("latent.out"), &result)?)
        })
    }

    fn decode_stage(&self, input: &Path, output: &Path) -> AppResult<()> {
        let (latent_size, window_secs) = (mul(self.cfg.frames, LATENT_DIM)?, self.cfg.frames as f64 / 25.0);
        let expected_bytes = u64::try_from(mul(latent_size, 4)?).map_err(|_| "latent byte size overflow")?;
        if !self.cfg.include_decoder && !self.has("dec_pre") && !self.has("ace.decoder") {
            let actual = fs::metadata(input)?.len();
            if actual != expected_bytes {
                return Err(format!("latent size mismatch: got {actual}, expected {expected_bytes}").into());
            }
            println!("decode skipped (Vulkan decoder bundle); latent at {}", input.display());
            return Ok(());
        }
        let latent = load_f32(input, latent_size)?;
        let t_open = wall_ms();
        let spectrum = if self.has("dec_pre") && self.has("dec_side") {
            self.group(&["dec_pre", "dec_side"], |model| {
                let t_loaded = wall_ms();
                let pre = model.run("dec_pre", &latent, &self.cancel)?;
                if pre.is_empty() || pre.len() % 2 != 0 { return Err("dec_pre output not evenly divisible".into()); }
                let half = pre.len() / 2;
                let (left, right) = (model.run("dec_side", &pre[..half], &self.cancel)?, model.run("dec_side", &pre[half..], &self.cancel)?);
                let infer_ms = wall_ms() - t_loaded;
                println!("decode_split load_ms={:.1} infer_ms={infer_ms:.1} decode_rtf={:.3}", t_loaded - t_open, (infer_ms / 1000.0) / window_secs);
                Ok([left, right].concat())
            })?
        } else {
            self.group(&["ace.decoder"], |model| {
                let t_loaded = wall_ms();
                let out = model.run("ace.decoder", &latent, &self.cancel)?;
                let infer_ms = wall_ms() - t_loaded;
                println!("decode_full load_ms={:.1} infer_ms={infer_ms:.1} decode_rtf={:.3}", t_loaded - t_open, (infer_ms / 1000.0) / window_secs);
                Ok(out)
            })?
        };
        Ok(save_f32(output, &spectrum)?)
    }
}

fn cache_policy_label(policy: &flow::FlowCachePolicy) -> &'static str {
    match policy {
        flow::FlowCachePolicy::None => "none",
        flow::FlowCachePolicy::ReuseDit1Odd => "reuse_dit1_odd",
        flow::FlowCachePolicy::ReuseDit1Interior => "reuse_dit1_interior",
        flow::FlowCachePolicy::TaylorSeerDit01 { .. } => "taylor_seer_dit01",
    }
}

fn plan_song_modes<'a>(stage: &'a str, cfg: &AceConfig, replay_ids: Option<&Path>) -> AppResult<Vec<&'a str>> {
    if stage != "song" { return Ok(vec![stage]); }
    if cfg.tokens != cfg.frames {
        return Err(format!("song mode requires tokens ({}) == frames ({})", cfg.tokens, cfg.frames).into());
    }
    if let Some(p) = replay_ids {
        music::read_ids(p, cfg.frames)?;
        Ok(vec!["text", "flow", "decode"])
    } else {
        Ok(vec!["text", "music", "flow", "decode"])
    }
}

fn main() -> AppResult<()> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let args = parse_args(&raw)?;
    let mut cfg = AceConfig::from_manifest_path(&args.manifest)?;
    if let Some(a) = args.arch { cfg.target = format!("v{a}"); }
    if let Some(t) = args.tokens { cfg.tokens = t; }
    cfg.apply_profile_and_overrides(args.quality_profile, args.depth, args.dit_steps, args.dit_cache)?;
    cfg.validate()?;
    let modes = plan_song_modes(&args.stage, &cfg, args.replay_ids.as_deref())?;
    let target_arch = cfg.target_arch()?;
    let device = DeviceProfile::probe();
    let probed = device.npu.qualcomm_arch().ok_or("no authorized Hexagon NPU")?;
    if probed != target_arch {
        return Err(format!("bundle targets v{target_arch} but device reports v{probed}").into());
    }
    let compiled_dir = args.compiled_dir.unwrap_or_else(|| {
        let parent = args.manifest.parent().unwrap_or_else(|| Path::new("."));
        let sub = parent.join("compiled");
        if sub.is_dir() { sub } else { parent.to_path_buf() }
    });
    fs::create_dir_all(&args.out_dir)?;
    let runner = Runner { runtime: EngineRuntime::new(device), compiled_dir, data_dir: args.data_dir, out_dir: args.out_dir, cfg, cancel: CancelToken::new() };
    let default_sample_ids = runner.out_dir.join("sample.ids");
    let flow_ids = args.replay_ids.as_deref().unwrap_or(&default_sample_ids);
    for mode in modes {
        let (start, wall0) = (Instant::now(), wall_ms());
        match mode {
            "text" => runner.encode()?,
            "music" | "replay" => {
                let def = runner.data_dir.join("reference.ids");
                let replay_ids = (mode == "replay").then(|| args.replay_ids.as_deref().unwrap_or(&def));
                runner.group(music::shard_ids(), |model| {
                    let req = music::LmRequest { cfg: &runner.cfg, data_dir: &runner.data_dir, out_dir: &runner.out_dir, seed: args.seed, replay_ids, sample_params: music::SampleParams::default() };
                    music::generate_stateful(model, &req, &runner.cancel)?;
                    Ok(())
                })?;
            }
            "flow" => runner.flow(flow_ids)?,
            "probe" | "decode" => {
                let (input, output) = if mode == "probe" {
                    (runner.data_dir.join("0.latent.f32"), runner.out_dir.join("0.spectrum.f32"))
                } else {
                    (runner.out_dir.join("latent.out"), runner.out_dir.join("song.spectrum.f32"))
                };
                runner.decode_stage(&input, &output)?;
            }
            other => return Err(format!("unknown stage: {other}").into()),
        }
        if runner.runtime.npu_owner().is_some() || !runner.runtime.list_models().is_empty() {
            return Err("unreleased model after stage".into());
        }
        println!("{mode} released, active elapsed {:?}, wall_ms={:.1}", start.elapsed(), wall_ms() - wall0);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ab3_integrates_fails_fast_and_marks_cache_steps() {
        let spec0 = flow::FlowSolverSpec::from_legacy(15, 0).unwrap();
        let mut passes = 0;
        let y = flow::solve_standalone_ab3_spec(vec![1.0, -1.0], &spec0, |_, _, _| {
            passes += 1;
            Ok(vec![0.75, -0.5])
        })
        .unwrap();
        assert_eq!(passes, 16);
        assert!((y[0] - 0.25).abs() < 1e-5 && (y[1] + 0.5).abs() < 1e-5);

        // Non-constant linear velocity v(t) = 2*(1 - t): exact integral over [0, 1] is 1.0.
        let spec_lin = flow::FlowSolverSpec::from_legacy(8, 0).unwrap();
        let y_lin = flow::solve_standalone_ab3_spec(vec![1.0], &spec_lin, |_, t, _| {
            Ok(vec![2.0 * (1.0 - t)])
        })
        .unwrap();
        assert!((y_lin[0] - 0.0).abs() < 1e-5, "got {}", y_lin[0]);
        let spec4 = flow::FlowSolverSpec::from_legacy(4, 0).unwrap();
        assert!(flow::solve_standalone_ab3_spec(vec![1.0, 2.0], &spec4, |_, _, _| Ok(vec![0.0])).is_err());

        let mut fail_passes = 0;
        assert!(flow::solve_standalone_ab3_spec(vec![1.0], &spec0, |_, _, _| {
            fail_passes += 1;
            Err(voice_contract::TtsError::Internal("interrupted".into()))
        })
        .is_err());
        assert_eq!(fail_passes, 1);

        let spec1 = flow::FlowSolverSpec::from_legacy(6, 1).unwrap();
        let mut actions = Vec::new();
        flow::solve_standalone_ab3_spec(vec![0.0], &spec1, |_, _, action| {
            actions.push(action);
            Ok(vec![0.0])
        })
        .unwrap();
        assert_eq!(
            actions,
            vec![
                flow::CacheStepAction::Record,
                flow::CacheStepAction::Bypass,
                flow::CacheStepAction::Record,
                flow::CacheStepAction::Record,
                flow::CacheStepAction::ReuseAndRelease,
                flow::CacheStepAction::Release,
                flow::CacheStepAction::Release,
            ]
        );

        // Step bounds fail fast before allocation.
        for mode in 0..=4 {
            assert!(flow::FlowSolverSpec::from_legacy(0, mode).is_err());
            assert!(flow::FlowSolverSpec::from_legacy(flow::MAX_DIT_STEPS + 1, mode).is_err());
            assert!(flow::FlowSolverSpec::from_legacy(usize::MAX, mode).is_err());
        }

        // dit_cache=3: power grid, no step-0 RK2 midpoint, exact `steps` NFE calls.
        let spec3 = flow::FlowSolverSpec::from_legacy(5, 3).unwrap();
        let mut p3_calls = Vec::new();
        let y3 = flow::solve_standalone_ab3_spec(vec![1.0, -1.0], &spec3, |_, t, action| {
            p3_calls.push((t, action));
            Ok(vec![0.25, -0.5])
        })
        .unwrap();
        assert_eq!(p3_calls.len(), 5);
        assert!(p3_calls.iter().all(|&(_, action)| action == flow::CacheStepAction::Release));
        assert!((y3[0] - 0.75).abs() < 1e-5 && (y3[1] + 0.5).abs() < 1e-5);

        let spec3_6 = flow::FlowSolverSpec::from_legacy(6, 3).unwrap();
        let y3_lin = flow::solve_standalone_ab3_spec(vec![1.0], &spec3_6, |_, t, _| {
            Ok(vec![2.0 * (1.0 - t)])
        })
        .unwrap();
        assert!(y3_lin[0].abs() < 0.08, "got {}", y3_lin[0]);

        // dit_cache=4: power grid + FlowResidualCache skips dit0/dit1 at step 2 and releases early.
        let spec4_ts = flow::FlowSolverSpec::from_legacy(5, 4).unwrap();
        let mut cache = flow::FlowResidualCache::new(&spec4_ts.cache);
        let (mut d0_calls, mut d1_calls, mut tail_calls, mut skip_actions) = (0usize, 0usize, 0usize, Vec::new());
        let y4 = flow::solve_standalone_ab3_spec(vec![1.0, 2.0], &spec4_ts, |inp, t, action| {
            skip_actions.push(action);
            tail_calls += 1;
            let (h1, _reused) = cache.eval_dit01(
                inp,
                t,
                action,
                |x| { d0_calls += 1; Ok(x.iter().map(|&v| v + 0.1 * t).collect()) },
                |x| { d1_calls += 1; Ok(x.iter().map(|&v| v + 0.2 * t).collect()) },
            )?;
            if matches!(action, flow::CacheStepAction::ReuseAndRelease | flow::CacheStepAction::Release) {
                assert!(cache.is_empty(), "residual buffers must be cleared on {action:?}");
            }
            Ok(vec![h1[0] * 0.0 + 0.5, h1[1] * 0.0 - 0.25])
        })
        .unwrap();
        assert_eq!(
            skip_actions,
            vec![
                flow::CacheStepAction::Record,
                flow::CacheStepAction::Record,
                flow::CacheStepAction::ReuseAndRelease,
                flow::CacheStepAction::Release,
                flow::CacheStepAction::Release,
            ]
        );
        assert_eq!((d0_calls, d1_calls, tail_calls), (4, 4, 5));
        assert!(cache.is_empty());
        assert!((y4[0] - 0.5).abs() < 1e-5 && (y4[1] - 2.25).abs() < 1e-5);
    }

    #[test]
    fn parse_args_supports_quality_profile_flag() {
        let a = parse_args(&[
            "flow".into(),
            "--quality-profile".into(),
            "fast".into(),
            "--dit-steps".into(),
            "7".into(),
        ])
        .unwrap();
        assert_eq!(a.quality_profile, Some(flow::QualityProfile::Fast));
        assert_eq!(a.dit_steps, Some(7));
        assert!(parse_args(&["flow".into(), "--quality-profile".into(), "ultra".into()]).is_err());
    }

    #[test]
    fn song_mode_validates_tokens_and_wires_replay_ids() {
        let mut cfg = AceConfig::from_manifest_json(
            r#"{"target":"v75","capacity":328,"frames":4,"prefill":16,"prompt_len":2,"lyrics_len":2,"dit_seq":10,"decoder_backend":"vulkan"}"#,
        ).unwrap();
        assert_eq!(plan_song_modes("song", &cfg, None).unwrap(), vec!["text", "music", "flow", "decode"]);
        let tmp = std::env::temp_dir().join("voice_ace_replay_test.ids");
        fs::write(&tmp, "1 2 3 4\n").unwrap();
        assert_eq!(plan_song_modes("song", &cfg, Some(&tmp)).unwrap(), vec!["text", "flow", "decode"]);
        let _ = fs::remove_file(&tmp);
        cfg.tokens = 5;
        assert!(plan_song_modes("song", &cfg, None).is_err());
    }
}
