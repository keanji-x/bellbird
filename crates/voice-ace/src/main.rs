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
    depth: Option<usize>,
    dit_steps: Option<usize>,
    dit_cache: Option<u32>,
    seed: u64,
    replay_ids: Option<PathBuf>,
}

fn parse_args(args: &[String]) -> AppResult<CliArgs> {
    let (mut stage, mut manifest, mut compiled_dir, mut replay_ids) = (None, None, None, None);
    let (mut data_dir, mut out_dir) = (PathBuf::from("."), PathBuf::from("."));
    let (mut arch, mut tokens, mut depth, mut dit_steps, mut dit_cache) = (None, None, None, None, None);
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
    Ok(CliArgs { stage, manifest, compiled_dir, data_dir, out_dir, arch, tokens, depth, dit_steps, dit_cache, seed, replay_ids })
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
        let (state, steps, cache_mode, t_open) = (packed[..latent_size].to_vec(), self.cfg.dit_steps, self.cfg.dit_cache, wall_ms());
        let has_dit01 = dit_blocks.len() == 4 && dit_blocks[0] == "dit0" && dit_blocks[1] == "dit1";
        if cache_mode == flow::DIT_CACHE_POWER_GRID_TAYLOR_SEER && !has_dit01 {
            return Err("dit_cache=4 requires dit0/dit1/dit2/tail shard layout".into());
        }
        self.group(&graphs, |model| {
            let t_loaded = wall_ms();
            let base = if split_front {
                packed[..text_off].fill(0.0);
                let b = model.run("front_cond", &packed, &self.cancel)?;
                if b.len() != dit_floats { return Err("front_cond size mismatch".into()); }
                Some(b)
            } else { None };
            let (mut step_in, mut dit_in) = (vec![0.0; text_off], vec![0.0; dit_floats]);
            let mut taylor = flow::TaylorSeerCache::new();
            let (mut cached_mid, mut nfe, mut cached_nfe): (Option<Vec<f32>>, usize, usize) = (None, 0, 0);
            let mut predict = |x_cur: &[f32], t: f32, allow_cache: bool| -> AppResult<Vec<f32>> {
                nfe += 1;
                let front_out: Vec<f32>;
                let block0_in: &[f32] = if let Some(ref base_buf) = base {
                    step_in[..latent_size].copy_from_slice(x_cur);
                    flow::fill_time_embed(&mut step_in[latent_size..text_off], t)?;
                    let delta = model.run("front_step", &step_in, &self.cancel)?;
                    if delta.len() != delta_len { return Err("front_step size mismatch".into()); }
                    dit_in.copy_from_slice(base_buf);
                    dit_in[t_off..add(t_off, DIT_HIDDEN_DIM)?].copy_from_slice(&delta[..DIT_HIDDEN_DIM]);
                    for (d, s) in dit_in[audio_off..dit_floats].iter_mut().zip(&delta[DIT_HIDDEN_DIM..delta_len]) { *d += *s; }
                    &dit_in
                } else {
                    packed[..latent_size].copy_from_slice(x_cur);
                    flow::fill_time_embed(&mut packed[latent_size..text_off], t)?;
                    front_out = model.run("front", &packed, &self.cancel)?;
                    &front_out
                };
                let mut x = if cache_mode == flow::DIT_CACHE_POWER_GRID_TAYLOR_SEER {
                    let (mut ran_d0, mut ran_d1) = (false, false);
                    let (_h0, h1) = taylor.eval_dit01(
                        block0_in,
                        t,
                        allow_cache,
                        |inp| { ran_d0 = true; model.run("dit0", inp, &self.cancel) },
                        |inp| { ran_d1 = true; model.run("dit1", inp, &self.cancel) },
                    )?;
                    if !ran_d0 && !ran_d1 {
                        cached_nfe += 1;
                    }
                    h1
                } else {
                    let h0 = model.run(dit_blocks[0], block0_in, &self.cancel)?;
                    let legacy_mid = cache_mode == 1 || cache_mode == 2;
                    match (legacy_mid && has_dit01, allow_cache, &cached_mid) {
                        (true, true, Some(d)) if d.len() == h0.len() => {
                            cached_nfe += 1;
                            h0.into_iter().zip(d).map(|(a, b)| a + b).collect()
                        }
                        (true, _, _) => {
                            let h1 = model.run("dit1", &h0, &self.cancel)?;
                            if h1.len() != h0.len() { return Err("dit1 residual shape mismatch".into()); }
                            cached_mid = Some(h1.iter().zip(&h0).map(|(a, b)| a - b).collect());
                            h1
                        }
                        (false, _, _) => model.run(dit_blocks[1], &h0, &self.cancel)?,
                    }
                };
                for id in &dit_blocks[2..] { x = model.run(id, &x, &self.cancel)?; }
                if x.len() != latent_size { return Err("bad velocity size".into()); }
                Ok(x)
            };
            let result = ab3_steps_cached(state, steps, cache_mode, &mut predict)?;
            let infer_ms = wall_ms() - t_loaded;
            println!(
                "flow frames={frames} dit_seq={dit_seq} steps={steps} cache={cache_mode} nfe={nfe} cached_mid={cached_nfe} load_ms={:.1} infer_ms={infer_ms:.1} flow_rtf={:.3}",
                t_loaded - t_open, (infer_ms / 1000.0) / (frames as f64 / 25.0),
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

/// Single-window AB3 solver for the standalone CLI (`Runner::flow`).
/// Modes `0..=2` keep fixed uniform-step (`dt = 1.0 / steps`) AB3 + step-0 RK2 bit-exact;
/// modes `3..=4` reuse [`voice_ace::flow::build_time_grid`] and [`voice_ace::flow::adams_weights`]
/// without step-0 RK2 midpoint.
fn ab3_steps_cached(
    mut x: Vec<f32>,
    steps: usize,
    cache_mode: u32,
    predict: &mut impl FnMut(&[f32], f32, bool) -> AppResult<Vec<f32>>,
) -> AppResult<Vec<f32>> {
    if cache_mode >= flow::DIT_CACHE_POWER_GRID_NO_CACHE {
        let grid = flow::build_time_grid(steps, cache_mode)?;
        let (mut history, mut nodes): (Vec<Vec<f32>>, Vec<f32>) = (Vec::with_capacity(3), Vec::with_capacity(3));
        for step in 0..steps {
            let (t, next) = (grid[step], grid[step + 1]);
            let allow_cache = flow::should_reuse_cached_mid(cache_mode, step, steps);
            let v = predict(&x, t, allow_cache)?;
            if v.len() != x.len() { return Err("velocity length mismatch".into()); }
            history.insert(0, v);
            nodes.insert(0, t);
            if history.len() > 3 { history.pop(); nodes.pop(); }
            let mut slope = vec![0.0f32; x.len()];
            for (w, h) in flow::adams_weights(&nodes, t, next).iter().zip(&history) {
                for (s, &hv) in slope.iter_mut().zip(h) { *s += w * hv; }
            }
            let dt = t - next;
            for (a, s) in x.iter_mut().zip(slope) { *a -= s * dt; }
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err("flow solver produced non-finite latents".into());
        }
        return Ok(x);
    }
    if steps == 0 || steps > flow::MAX_DIT_STEPS {
        return Err(format!("dit_steps {steps} must be within 1..={}", flow::MAX_DIT_STEPS).into());
    }
    let (mut last, mut older, dt) = (Vec::new(), Vec::new(), 1.0 / (steps as f32));
    for step in 0..steps {
        let t = 1.0 - (step as f32) * dt;
        let allow_cache = flow::should_reuse_cached_mid(cache_mode, step, steps);
        let v = predict(&x, t, allow_cache)?;
        if v.len() != x.len() { return Err("velocity length mismatch".into()); }
        if step == 0 {
            let mid: Vec<_> = x.iter().zip(&v).map(|(a, b)| a - b * (dt * 0.5)).collect();
            let slope = predict(&mid, t - dt * 0.5, false)?;
            if slope.len() != x.len() { return Err("midpoint slope length mismatch".into()); }
            for (a, s) in x.iter_mut().zip(slope) { *a -= s * dt; }
        } else {
            for j in 0..x.len() {
                let s = if step == 1 { (3.0 * v[j] - last[j]) / 2.0 } else { (23.0 * v[j] - 16.0 * last[j] + 5.0 * older[j]) / 12.0 };
                x[j] -= s * dt;
            }
        }
        older = last;
        last = v;
    }
    Ok(x)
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
    if let Some(d) = args.depth { cfg.loop_depth = d; }
    if let Some(s) = args.dit_steps { cfg.dit_steps = s; }
    if let Some(c) = args.dit_cache { cfg.dit_cache = c; }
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
        let mut passes = 0;
        let y = ab3_steps_cached(vec![1.0, -1.0], 15, 0, &mut |_, _, _| { passes += 1; Ok(vec![0.75, -0.5]) }).unwrap();
        assert_eq!(passes, 16);
        assert!((y[0] - 0.25).abs() < 1e-5 && (y[1] + 0.5).abs() < 1e-5);

        // Non-constant linear velocity v(t) = 2*(1 - t): exact integral over [0, 1] is 1.0.
        let y_lin = ab3_steps_cached(vec![1.0], 8, 0, &mut |_, t, _| Ok(vec![2.0 * (1.0 - t)])).unwrap();
        assert!((y_lin[0] - 0.0).abs() < 1e-5, "got {}", y_lin[0]);
        assert!(ab3_steps_cached(vec![1.0, 2.0], 4, 0, &mut |_, _, _| Ok(vec![0.0])).is_err());

        let mut fail_passes = 0;
        assert!(ab3_steps_cached(vec![1.0], 15, 0, &mut |_, _, _| { fail_passes += 1; Err("interrupted".into()) }).is_err());
        assert_eq!(fail_passes, 1);

        let mut flags = Vec::new();
        ab3_steps_cached(vec![0.0], 6, 1, &mut |_, _, allow| { flags.push(allow); Ok(vec![0.0]) }).unwrap();
        assert_eq!(flags, vec![false, false, false, false, true, false, false]);

        // Step bounds fail fast before allocation.
        for mode in 0..=4 {
            assert!(ab3_steps_cached(vec![0.0], 0, mode, &mut |_, _, _| Ok(vec![0.0])).is_err());
            assert!(ab3_steps_cached(vec![0.0], flow::MAX_DIT_STEPS + 1, mode, &mut |_, _, _| Ok(vec![0.0])).is_err());
            assert!(ab3_steps_cached(vec![0.0], usize::MAX, mode, &mut |_, _, _| Ok(vec![0.0])).is_err());
        }

        // dit_cache=3: power grid, no step-0 RK2 midpoint, exact `steps` NFE calls.
        let mut p3_calls = Vec::new();
        let y3 = ab3_steps_cached(vec![1.0, -1.0], 5, 3, &mut |_, t, allow| {
            p3_calls.push((t, allow));
            Ok(vec![0.25, -0.5])
        }).unwrap();
        assert_eq!(p3_calls.len(), 5);
        assert!(p3_calls.iter().all(|&(_, allow)| !allow));
        assert!((y3[0] - 0.75).abs() < 1e-5 && (y3[1] + 0.5).abs() < 1e-5);

        let y3_lin = ab3_steps_cached(vec![1.0], 6, 3, &mut |_, t, _| Ok(vec![2.0 * (1.0 - t)])).unwrap();
        assert!(y3_lin[0].abs() < 0.08, "got {}", y3_lin[0]);

        // dit_cache=4: power grid + damped TaylorSeer cache skips dit0/dit1 only at step 2 when steps >= 4.
        let mut taylor = flow::TaylorSeerCache::new();
        let (mut d0_calls, mut d1_calls, mut tail_calls, mut skip_flags) = (0usize, 0usize, 0usize, Vec::new());
        let y4 = ab3_steps_cached(vec![1.0, 2.0], 5, 4, &mut |inp, t, allow| {
            skip_flags.push(allow);
            tail_calls += 1;
            let (_h0, h1) = taylor.eval_dit01(
                inp,
                t,
                allow,
                |x| { d0_calls += 1; Ok(x.iter().map(|&v| v + 0.1 * t).collect()) },
                |x| { d1_calls += 1; Ok(x.iter().map(|&v| v + 0.2 * t).collect()) },
            )?;
            Ok(vec![h1[0] * 0.0 + 0.5, h1[1] * 0.0 - 0.25])
        }).unwrap();
        assert_eq!(skip_flags, vec![false, false, true, false, false]);
        assert_eq!((d0_calls, d1_calls, tail_calls), (4, 4, 5));
        assert!((y4[0] - 0.5).abs() < 1e-5 && (y4[1] - 2.25).abs() < 1e-5);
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
