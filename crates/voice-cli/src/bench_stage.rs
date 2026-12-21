//! Independent stage replay. Only the call producing each owned output is timed.
use std::error::Error;
use std::path::Path;
use std::time::Instant;

use serde_json::{json, Value};
use voice_contract::{CancelToken, ModelSource, AUDIO_SAMPLE_RATE};
use voice_dsp::{SonicTimeScaler, StreamingResampler};
use voice_hal::{ClusterRole, ClusterThreadPool, DeviceProfile};
use voice_models::text_frontend::split_sentences;
use voice_voxcpm::accel::{resolve_voxcpm_htp_bundle, PatchSolveInput};
use voice_voxcpm::{
    fill_deterministic_gaussian, AudioVaeDecoder, AudioVaeStage, VoxCpm15Dims, VoxCpm15Engine,
    VoxCpmGenerateConfig, VoxCpmSharedCache,
};
use voice_runtime::accel::{AccelOffloadConfig, AccelPolicy, PerfHint};
use voice_runtime::decoder::StreamingDecoder;
use voice_runtime::package::{ModelArch, QttsContainer};
use voice_runtime::VocoderPrecision;

pub const USAGE: &str = "voice-cli bench-stage --stage frontend|vox-ar|locdit|audiovae|resample|sonic (only `locdit` supports accelerator offload; frontend, vox-ar, audiovae, resample, sonic are CPU-only) [--qtts PATH] [--repack-dir DIR (required for AR/locdit)] [--plugin-dir DIR (locdit only)] [--graph-dir DIR (locdit only)] [--accel-policy auto|cpu|hybrid|hybrid-b4|full (locdit only; CPU-only stages accept only `cpu`)] [--accel-perf burst|sustained|balanced|eco (locdit only)] [--vocoder-precision fp16|auto] [--timesteps 1..64] [--warmup 0..100] [--rounds 1..1000] [--frames 1..256] [--threads 1..64]";
type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Options<'a> {
    stage: &'a str,
    qtts: Option<&'a str>,
    repack: Option<&'a str>,
    accel: AccelOffloadConfig,
    vocoder_precision: Option<VocoderPrecision>,
    timesteps: usize,
    warmup: usize,
    rounds: usize,
    frames: usize,
    threads: usize,
}

fn parse(args: &[String]) -> Result<Options<'_>> {
    let mut opts = Options {
        stage: "",
        qtts: None,
        repack: None,
        accel: AccelOffloadConfig {
            policy: AccelPolicy::CpuOnly,
            initial_perf_hint: PerfHint::Sustained,
            ..AccelOffloadConfig::default()
        },
        vocoder_precision: None,
        timesteps: 6,
        warmup: 1,
        rounds: 5,
        frames: 12,
        threads: 4,
    };
    let mut seen = std::collections::HashSet::new();
    let mut i = 0;
    while i < args.len() {
        let key = &args[i];
        if !seen.insert(key.as_str()) {
            return Err("duplicate option".into());
        }
        match key.as_str() {
            "--no-htp-lm" | "--htp-lm" | "--no-locenc-htp" => {
                i += 1;
                continue;
            }
            _ => {}
        }
        let Some(value) = args.get(i + 1) else {
            return Err("missing option value".into());
        };
        if value.is_empty() || value.starts_with("--") {
            return Err("duplicate option or missing value".into());
        }
        match key.as_str() {
            "--stage" => opts.stage = value,
            "--repack-dir" => opts.repack = Some(value),
            "--qtts" => opts.qtts = Some(value),
            "--plugin-dir" | "--graph-dir" | "--accel-policy" | "--accel-perf" | "--htp-perf" => {}
            "--vocoder-precision" => {
                opts.vocoder_precision = Some(VocoderPrecision::parse(value)?);
            }
            "--timesteps" => opts.timesteps = value.parse()?,
            "--warmup" => opts.warmup = value.parse()?,
            "--rounds" => opts.rounds = value.parse()?,
            "--frames" => opts.frames = value.parse()?,
            "--threads" => opts.threads = value.parse()?,
            _ => return Err("unknown option".into()),
        }
        i += 2;
    }
    let default_policy = if opts.stage == "locdit" {
        AccelPolicy::Hybrid {
            prefer_batch4: false,
            offload_encoder: false,
        }
    } else {
        AccelPolicy::CpuOnly
    };
    opts.accel = super::parse_accel_offload_config(args, default_policy, PerfHint::Sustained, None)
        .map_err(std::io::Error::other)?;
    if opts.warmup > 100
        || !(1..=1000).contains(&opts.rounds)
        || !(1..=256).contains(&opts.frames)
        || !(1..=64).contains(&opts.threads)
        || !(1..=64).contains(&opts.timesteps)
    {
        return Err("benchmark parameter out of range".into());
    }
    match opts.stage {
        "vox-ar" | "locdit" if opts.repack.is_none() || opts.qtts.is_none() => {
            return Err("AR/locdit requires --qtts and --repack-dir".into());
        }
        "audiovae" if opts.qtts.is_none() => {
            return Err("decoder requires --qtts".into());
        }
        "audiovae" | "frontend" | "sonic" | "resample" | "vox-ar" | "locdit" => {}
        _ => return Err("missing or unsupported stage".into()),
    }
    if opts.stage != "locdit" {
        let stage = opts.stage;
        if opts.accel.plugin_dir.is_some() {
            return Err(format!(
                "stage `{stage}` is CPU-only and does not accept --plugin-dir (only `--stage locdit` supports accelerator offload)"
            )
            .into());
        }
        if opts.accel.graph_dir.is_some() {
            return Err(format!(
                "stage `{stage}` is CPU-only and does not accept --graph-dir (only `--stage locdit` supports accelerator offload)"
            )
            .into());
        }
        if seen.contains("--no-htp-lm")
            || seen.contains("--htp-lm")
            || seen.contains("--no-locenc-htp")
        {
            return Err(format!(
                "stage `{stage}` is CPU-only and does not accept legacy HTP offload flags (only `--stage locdit` supports accelerator offload)"
            )
            .into());
        }
        if seen.contains("--accel-perf") || seen.contains("--htp-perf") {
            return Err(format!(
                "stage `{stage}` is CPU-only and does not accept --accel-perf / --htp-perf (only `--stage locdit` supports accelerator offload)"
            )
            .into());
        }
        if opts.accel.policy != AccelPolicy::CpuOnly {
            return Err(format!(
                "stage `{stage}` is CPU-only and rejects --accel-policy `{}` (only `cpu` is allowed; only `--stage locdit` supports accelerator offload)",
                opts.accel.policy
            )
            .into());
        }
    }
    Ok(opts)
}

// FNV-1a over little-endian float bits or NUL-separated UTF-8 sentences.
fn checksum(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf29ce484222325, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100000001b3)
    })
}

fn float_checksum(pcm: &[f32]) -> Result<u64> {
    if !pcm.iter().all(|x| x.is_finite()) {
        return Err("non-finite output".into());
    }
    Ok(checksum(pcm.iter().flat_map(|x| x.to_le_bytes())))
}

fn percentile(sorted: &[f64], percent: usize) -> f64 {
    sorted[(sorted.len() * percent).div_ceil(100) - 1]
}

impl Options<'_> {
    fn measure<T>(
        &self,
        backend: &str,
        threads: usize,
        input_unit: &str,
        output_unit: &str,
        mut replay: impl FnMut() -> Result<(Instant, Vec<T>)>,
        digest: impl Fn(&[T]) -> Result<u64>,
    ) -> Result<Value> {
        let mut times = Vec::with_capacity(self.rounds);
        let mut first_call_ms = 0.;
        let mut reference = (0, 0);
        let mut deterministic = true;
        for i in 0..self.warmup + self.rounds {
            let (start, output) = replay()?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            if output.is_empty() {
                return Err("empty stage output".into());
            }
            let signature = (output.len(), digest(&output)?);
            if i == 0 {
                first_call_ms = ms;
                reference = signature;
            }
            deterministic &= signature == reference;
            if i >= self.warmup {
                times.push(ms);
            }
        }
        let first_ms = times[0];
        times.sort_unstable_by(f64::total_cmp);
        Ok(json!({
            "stage":self.stage, "backend":backend, "warmup":self.warmup,
            "rounds":self.rounds, "samples":times.len(), "frames":self.frames,
            "input_unit":input_unit, "output_unit":output_unit, "output_count":reference.0,
            "threads_requested":self.threads, "threads":threads,
            "first_call_ms":first_call_ms, "first_ms":first_ms,
            "p50_ms":percentile(&times,50), "p95_ms":percentile(&times,95),
            "checksum":format!("{:016x}",reference.1), "deterministic":deterministic,
        }))
    }

    fn decoder<I: ?Sized>(
        &self,
        mut stage: impl StreamingDecoder<I>,
        input: &I,
        unit: &str,
    ) -> Result<Value> {
        let pool = ClusterThreadPool::for_role(
            &DeviceProfile::probe(),
            ClusterRole::AllNonLittle,
            Some(self.threads),
        );
        let cancel = CancelToken::new();
        self.measure(
            stage.backend(),
            pool.num_threads(),
            unit,
            "pcm_samples",
            || {
                stage.reset();
                Ok((Instant::now(), stage.decode(input, &pool, &cancel)?))
            },
            float_checksum,
        )
    }
}

pub fn run(args: &[String]) -> Result<Value> {
    let opts = parse(args)?;
    match opts.stage {
        "frontend" => {
            let text = super::DEFAULT_AUDIOBOOK_PARAGRAPH.repeat(opts.frames);
            opts.measure(
                "cpu",
                1,
                "paragraphs",
                "sentences",
                || Ok((Instant::now(), split_sentences(&text))),
                |sentences| {
                    Ok(checksum(
                        sentences.iter().flat_map(|s| s.bytes().chain([0])),
                    ))
                },
            )
        }
        "resample" => {
            let input: Vec<_> = (0..opts.frames * 882)
                .map(|i| (i as f32 * std::f32::consts::TAU * 220. / 44100.).sin() * 0.25)
                .collect();
            opts.measure(
                "cpu",
                1,
                "20ms_pcm_44100hz",
                "pcm_samples",
                || {
                    let mut stage = StreamingResampler::new(44100, AUDIO_SAMPLE_RATE);
                    Ok((Instant::now(), stage.push(&input, true)))
                },
                float_checksum,
            )
        }
        "sonic" => {
            let sr = AUDIO_SAMPLE_RATE as usize;
            let scaler = SonicTimeScaler::new(sr);
            let input: Vec<_> = (0..opts.frames * sr / 50)
                .map(|i| (i as f32 * std::f32::consts::TAU * 220. / sr as f32).sin() * 0.25)
                .collect();
            opts.measure(
                "cpu",
                1,
                "20ms_pcm_24khz",
                "pcm_samples",
                || Ok((Instant::now(), scaler.process(&input, 1.25))),
                float_checksum,
            )
        }
        _ => {
            let path = opts.qtts.ok_or("missing model")?;
            let container = QttsContainer::open(&ModelSource::FilePath(path.into()))?;
            match (opts.stage, container.arch()) {
                ("vox-ar", ModelArch::VoxCpm15) => {
                    let profile = DeviceProfile::probe();
                    let cache = container.open_or_build_repack_cache(
                        std::path::Path::new(opts.repack.ok_or("missing --repack-dir")?),
                        profile.isa_tier,
                    )?;
                    let pool = ClusterThreadPool::for_role(
                        &profile,
                        ClusterRole::AllNonLittle,
                        Some(opts.threads),
                    );
                    let text = "窗外的银杏叶又落了一层。".to_owned();
                    let ar = VoxCpm15Engine::load(&container, &cache, profile.isa_tier)?;
                    let cfg = VoxCpmGenerateConfig {
                        text,
                        min_len: opts.frames - 1,
                        max_len: opts.frames,
                        retry_badcase: false,
                        ..Default::default()
                    };
                    let cancel = CancelToken::new();
                    opts.measure(
                        "cpu",
                        pool.num_threads(),
                        "latent_patches",
                        "latent_values",
                        || {
                            Ok((
                                Instant::now(),
                                ar.generate_latents_streaming(&pool, &cfg, &cancel, |_, _| Ok(()))?
                                    .0,
                            ))
                        },
                        float_checksum,
                    )
                }
                ("locdit", ModelArch::VoxCpm15) => {
                    let profile = DeviceProfile::probe();
                    let cache_dir = Path::new(opts.repack.ok_or("missing --repack-dir")?);
                    let cache = container.open_or_build_repack_cache(cache_dir, profile.isa_tier)?;
                    let dims = VoxCpm15Dims::from_qtts(&container)?;
                    let htp_bundle = resolve_voxcpm_htp_bundle(
                        &profile,
                        cache_dir,
                        container.model_fingerprint,
                        dims.is_v2,
                        dims.dit_mean_mode,
                        &opts.accel,
                    );
                    let exec_profile = htp_bundle.profile;
                    let shared = VoxCpmSharedCache::from_qtts(&container)?;
                    let engine = VoxCpm15Engine::load_with_bundle(
                        &container,
                        &cache,
                        profile.isa_tier,
                        &shared,
                        &htp_bundle,
                    )?;
                    let pool = ClusterThreadPool::for_role(
                        &profile,
                        ClusterRole::AllNonLittle,
                        Some(opts.threads),
                    );
                    let cancel = CancelToken::new();

                    let p = engine.dims.patch_size;
                    let d = engine.dims.feat_dim;
                    let pd = p * d;
                    let mu_dim = if engine.dims.is_v2 {
                        2 * engine.dims.dit_hidden_size
                    } else {
                        engine.dims.dit_hidden_size
                    };
                    let mu: Vec<f32> = (0..mu_dim)
                        .map(|i| (((i * 31) % 251) as f32 - 125.0) / 125.0)
                        .collect();
                    let prefix_cond: Vec<f32> = (0..pd)
                        .map(|i| (((i * 17) % 199) as f32 - 99.0) / 99.0)
                        .collect();
                    let mut init_noise = vec![0.0f32; pd];
                    fill_deterministic_gaussian(42, 1.0, &mut init_noise);

                    let solve_in = PatchSolveInput {
                        batch_size: 1,
                        patch_size: p,
                        feat_dim: d,
                        mu: &mu,
                        prefix_cond: &prefix_cond,
                        init_noise: &init_noise,
                        steps: opts.timesteps,
                        cfg_scale: engine.dims.default_cfg_value,
                        use_cfg_zero_star: true,
                        perf_hint: opts.accel.initial_perf_hint,
                    };

                    let mut report = opts.measure(
                        engine.loc_dit_backend_name(),
                        pool.num_threads(),
                        "patch",
                        "latent_values",
                        || {
                            let mut out = vec![0.0f32; pd];
                            let t0 = Instant::now();
                            engine.solve_loc_dit_patch(&pool, &solve_in, &mut out, &cancel)?;
                            Ok((t0, out))
                        },
                        float_checksum,
                    )?;
                    report["execution_profile"] = json!(exec_profile.to_string());
                    report["timesteps"] = json!(opts.timesteps);
                    report["accel_policy"] = json!(opts.accel.policy.to_string());
                    report["htp_perf"] = json!(opts.accel.initial_perf_hint.to_string());
                    report["cpu_loc_dit_loaded"] = json!(engine.has_cpu_loc_dit());
                    report["peak_rss_mb"] = json!(crate::sys_metrics::read_peak_rss_mb());
                    Ok(report)
                }
                ("audiovae", ModelArch::VoxCpm15) => {
                    let dims = VoxCpm15Dims::from_qtts(&container)?;
                    let precision = opts.vocoder_precision.unwrap_or(VocoderPrecision::Auto);
                    let decoder = AudioVaeDecoder::load_with_precision(&container, &dims, precision)?;
                    if !(1..=4096).contains(&decoder.latent_dim) {
                        return Err("unsupported latent width".into());
                    }
                    let latents: Vec<_> = (0..opts.frames * decoder.latent_dim)
                        .map(|i| ((i * 37 % 257) as f32 - 128.) / 128.)
                        .collect();
                    opts.decoder(
                        AudioVaeStage::new(&decoder),
                        latents.as_slice(),
                        "latent_frames",
                    )
                }
                _ => Err("model architecture does not match stage".into()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn rejects_invalid_or_unbounded_replays() {
        for input in [
            "",
            "--stage unknown",
            "--stage qwen-ar --qtts file",
            "--stage vox-ar --repack-dir cache",
            "--stage code2wav",
            "--stage audiovae --qtts",
            "--stage sonic --rounds 0",
            "--stage sonic --threads 65",
            "--stage sonic --frames 257",
            "--stage sonic --frames -1",
            "--stage sonic --warmup 101",
            "--stage sonic --rounds 1001",
            "--stage frontend --text private",
            "--stage sonic --stage frontend",
            "--stage locdit --qtts file",
            "--stage locdit --repack-dir cache",
            "--stage locdit --qtts f --repack-dir c --htp-perf turbo",
            "--stage locdit --qtts f --repack-dir c --accel-perf turbo",
            "--stage locdit --qtts f --repack-dir c --accel-perf balanced --htp-perf balanced",
            "--stage locdit --qtts f --repack-dir c --accel-policy turbo",
            "--stage locdit --qtts f --repack-dir c --accel-policy cpu --no-htp-lm",
            "--stage locdit --qtts f --repack-dir c --timesteps 0",
            "--stage locdit --qtts f --repack-dir c --timesteps 65",
            "--stage audiovae --qtts f --vocoder-precision bf16",
            // Fixed CPU-only stages MUST reject accelerator flags instead of silently ignoring them
            "--stage vox-ar --qtts f --repack-dir c --plugin-dir /tmp/p",
            "--stage vox-ar --qtts f --repack-dir c --graph-dir /tmp/g",
            "--stage vox-ar --qtts f --repack-dir c --accel-policy auto",
            "--stage vox-ar --qtts f --repack-dir c --accel-policy full",
            "--stage vox-ar --qtts f --repack-dir c --accel-policy hybrid",
            "--stage vox-ar --qtts f --repack-dir c --accel-perf balanced",
            "--stage vox-ar --qtts f --repack-dir c --htp-lm",
            "--stage audiovae --qtts f --graph-dir /tmp/g",
            "--stage sonic --accel-perf eco",
        ] {
            assert!(parse(&args(input)).is_err(), "{input}");
        }
        // CPU-only stages explicitly accept `--accel-policy cpu`
        let vox_ar_args =
            args("--stage vox-ar --qtts f.qtts --repack-dir /tmp/c --accel-policy cpu");
        let vox_ar_cpu = parse(&vox_ar_args).unwrap();
        assert_eq!(vox_ar_cpu.stage, "vox-ar");
        assert_eq!(vox_ar_cpu.accel.policy, AccelPolicy::CpuOnly);
        let locdit_args = args(
            "--stage locdit --qtts f.qtts --repack-dir /tmp/c --plugin-dir /tmp/p --htp-perf balanced --timesteps 8 --rounds 3",
        );
        let ok = parse(&locdit_args).unwrap();
        assert_eq!(ok.stage, "locdit");
        assert_eq!(ok.accel.plugin_dir.as_deref(), Some(Path::new("/tmp/p")));
        assert_eq!(ok.accel.initial_perf_hint, PerfHint::Balanced);
        assert_eq!(ok.timesteps, 8);
        assert_eq!(ok.vocoder_precision, None);

        let unified_args = args(
            "--stage locdit --qtts f.qtts --repack-dir /tmp/c --plugin-dir /tmp/p --accel-policy cpu --accel-perf eco",
        );
        let ok2 = parse(&unified_args).unwrap();
        assert_eq!(ok2.accel.policy, AccelPolicy::CpuOnly);
        assert_eq!(ok2.accel.initial_perf_hint, PerfHint::Eco);

        let vae_args = args("--stage audiovae --qtts f.qtts --vocoder-precision fp16");
        assert_eq!(
            parse(&vae_args).unwrap().vocoder_precision,
            Some(VocoderPrecision::Fp16)
        );
        let vae_auto = args("--stage audiovae --qtts f.qtts --vocoder-precision auto");
        assert_eq!(
            parse(&vae_auto).unwrap().vocoder_precision,
            Some(VocoderPrecision::Auto)
        );
    }

    #[test]
    fn nearest_rank_includes_small_samples() {
        assert_eq!(percentile(&[3.], 95), 3.);
        let values: Vec<_> = (1..=20).map(f64::from).collect();
        assert_eq!(percentile(&values, 50), 10.);
        assert_eq!(percentile(&values, 95), 19.);
    }

    #[test]
    fn standalone_stages_report_only_metrics() {
        for stage in ["frontend", "sonic", "resample"] {
            let report = run(&args(&format!(
                "--stage {stage} --frames 1 --warmup 1 --rounds 3 --threads 2"
            )))
            .unwrap();
            assert_eq!(report["stage"], stage);
            assert_eq!(report["samples"], 3);
            assert_eq!(report["warmup"], 1);
            assert_eq!(report["deterministic"], true);
            assert_eq!(report["threads"], 1);
            assert!(report["output_count"].as_u64().unwrap() > 0);
            assert!(!report.to_string().contains("夜色"));
        }
    }

    #[test]
    fn detects_drift_and_invalid_pcm() {
        let input = args("--stage sonic --warmup 0 --rounds 2");
        let opts = parse(&input).unwrap();
        let mut calls = 0;
        let report = opts
            .measure(
                "cpu",
                1,
                "frames",
                "samples",
                || {
                    calls += 1;
                    Ok((Instant::now(), vec![calls as f32]))
                },
                float_checksum,
            )
            .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(report["deterministic"], false);
        assert_eq!(report["first_call_ms"], report["first_ms"]);
        assert!(float_checksum(&[f32::NAN]).is_err());
    }
}
