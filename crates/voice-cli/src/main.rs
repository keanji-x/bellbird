//! Developer CLI & Benchmark Harness (`voice-cli`).
//!
//! Subcommands:
//! - `voice-cli` / `voice-cli smoke`                      : Run 6-API Mock end-to-end streaming smoke check
//! - `voice-cli inspect-qtts <path> [--repack-dir <dir>]` : Validate `.qtts` container & test online ISA Repack
//! - `voice-cli synth --qtts <path> --repack-dir <dir> --text <txt> [--rate 1.0] --out <file.wav>`
//! - `voice-cli bench-vox2-batch --qtts <voxcpm2.qtts> --repack-dir <dir> ...`

#[cfg(feature = "full")]
mod bench_stage;
#[cfg(feature = "full")]
mod cmd;
#[cfg(feature = "full")]
mod music;
#[cfg(feature = "full")]
mod render_demo;
#[cfg(feature = "full")]
mod sys_metrics;
mod verify_plugin;
#[cfg(feature = "full")]
mod wav;

#[cfg(feature = "full")]
use std::path::PathBuf;

#[cfg(feature = "full")]
use voice_hal::{has_arm_kleidiai_kernels, DeviceProfile};
#[cfg(feature = "full")]
use voice_runtime::accel::{AccelOffloadConfig, AccelPolicy, PerfHint};
#[cfg(feature = "full")]
use voice_runtime::VocoderPrecision;

#[cfg(feature = "full")]
pub(crate) const DEFAULT_AUDIOBOOK_PARAGRAPH: &str = "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。他停下脚步，抬头望向黑沉沉的屋檐，心里忽然升起一丝不安。片刻后，一阵急促的马蹄声从巷口传来，打破了整条街的寂静。门扉吱呀一声被推开，微弱的烛光映出一张苍白而沉静的脸。两人对视片刻，谁也没有先开口，只有檐角的雨水滴答作响。";

#[cfg(feature = "full")]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("smoke");

    match cmd {
        "smoke" => cmd::run_smoke(),
        "bench-stage" => match bench_stage::run(&args[2..]) {
            Ok(report) => println!("{report}"),
            Err(error) => {
                eprintln!("bench-stage: {error}\n{}", bench_stage::USAGE);
                std::process::exit(2);
            }
        },
        "inspect-qtts" => cmd::run_inspect_qtts(&args[2..]),
        "synth" => cmd::run_synth(&args[2..]),
        "music" => music::run(&args[2..]),
        "bench-vox2-batch" => cmd::run_bench_vox2_batch(&args[2..]),
        "stress" => cmd::run_stress(&args[2..]),
        "stream-sim" => cmd::run_stream_sim(&args[2..]),
        "profile" => print_profile(&DeviceProfile::probe()),
        "probe-device" => cmd::run_probe_device(&args[2..]),
        "render-demo" => render_demo::run(&args[2..]),
        "verify-plugin" => std::process::exit(verify_plugin::run(&args[2..])),
        other => {
            eprintln!("Unknown subcommand: {other}");
            eprintln!("Usage:");
            eprintln!("  voice-cli smoke");
            eprintln!("  voice-cli profile");
            eprintln!("  voice-cli probe-device [--json] [--markdown] [--skip-bench] [--bench-ms <ms>] [--out-json <file>] [--out-md <file>]");
            eprintln!("  {}", verify_plugin::USAGE);
            eprintln!("  {}", bench_stage::USAGE);
            eprintln!("  voice-cli inspect-qtts <file.qtts> [--repack-dir <dir>]");
            eprintln!("  voice-cli synth --qtts <file.qtts> --repack-dir <dir> --text <text> [--rate 1.0] [--timesteps 6] [--cfg 2.0] [--threads N] [--vocoder-threads N] [--vocoder-precision fp16|auto] [--plugin-dir <dir>] [--graph-dir <dir>] [--accel-policy auto|cpu|hybrid|hybrid-b4|full] [--accel-perf burst|sustained|balanced|eco] --out <file.wav>");
            eprintln!("  {}", music::USAGE);
            eprintln!("  voice-cli bench-vox2-batch --qtts <voxcpm2.qtts> --repack-dir <dir> [--plugin-dir <dir>] [--graph-dir <dir>] [--accel-policy auto|cpu|hybrid|hybrid-b4|full] [--accel-perf sustained|balanced|burst|eco] [--vocoder-precision fp16|auto] [--batch-size 1|2|4] [--lock-voice] [--no-kv-prefix-cache] [--legado] [--rounds 1] [--pace-rate 0.0] [--timesteps 6] [--threads 4] [--vocoder-threads 1] [--seed 42] [--text <paragraph>] [--out <file.wav>]");
            eprintln!("  voice-cli stream-sim [--native-rate] --qtts <file.qtts> --repack-dir <dir> [--text <text>] [--speaker <id>] [--rate 1.0] [--rounds 1] [--pace-ms 0] [--pcm-budget-secs 3..60] [--print-obs] [--vocoder-precision fp16|auto] [--plugin-dir <dir>] [--graph-dir <dir>] [--accel-policy auto|cpu|hybrid|hybrid-b4|full] [--accel-perf balanced|sustained|burst|eco] [--out <file.wav>]");
            std::process::exit(2);
        }
    }
}

#[cfg(not(feature = "full"))]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    if cmd == "verify-plugin" {
        std::process::exit(verify_plugin::run(&args[2..]));
    }
    if cmd.is_empty() {
        eprintln!("voice-cli (static verify-plugin build): missing subcommand");
    } else {
        eprintln!(
            "voice-cli: subcommand `{cmd}` requires building with default `full` features"
        );
    }
    eprintln!("Usage:\n  {}", verify_plugin::USAGE);
    std::process::exit(2);
}

#[cfg(feature = "full")]
pub(crate) fn print_profile(profile: &DeviceProfile) {
    println!(
        "DeviceProfile: arch={} isa={:?} arm_kleidiai={} cores={} clusters={} rec_batch={} npu={:?} fast_rpc={}",
        profile.arch,
        profile.isa_tier,
        has_arm_kleidiai_kernels(),
        profile.logical_cores,
        profile.clusters.len(),
        profile.recommended_batch_size,
        profile.npu.vendor,
        profile.npu.fast_rpc_accessible,
    );
    for (i, c) in profile.clusters.iter().enumerate() {
        println!(
            "  cluster[{i}]: kind={:?} max_freq={}kHz l2={}KB cores={:?}",
            c.kind, c.max_freq_khz, c.l2_cache_kb, c.core_ids
        );
    }
    println!(
        "  affinity_plan: prime={:?} ar_b1={:?} ar_batch4={:?} vocoder={:?}",
        profile.prime_cores(),
        profile.ar_worker_cores_for_batch(1),
        profile.ar_worker_cores_for_batch(4),
        profile.vocoder_worker_cores(),
    );
}

#[cfg(feature = "full")]
pub(crate) fn parse_string_flag(args: &[String], flag: &str) -> Option<String> {
    for i in 0..args.len() {
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
    }
    None
}

#[cfg(feature = "full")]
pub(crate) fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

#[cfg(feature = "full")]
pub(crate) fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> usize {
    for i in 0..args.len() {
        if args[i] == flag {
            if let Some(val) = args.get(i + 1) {
                return val.parse::<usize>().unwrap_or(default);
            }
        }
    }
    default
}

#[cfg(feature = "full")]
pub(crate) fn parse_optional_usize_flag(args: &[String], flag: &str) -> Option<usize> {
    parse_string_flag(args, flag).and_then(|s| s.parse::<usize>().ok())
}

#[cfg(feature = "full")]
pub(crate) fn parse_vocoder_precision_flag(args: &[String]) -> Option<VocoderPrecision> {
    parse_string_flag(args, "--vocoder-precision").map(|raw| {
        VocoderPrecision::parse(&raw).unwrap_or_else(|err| {
            eprintln!("Invalid --vocoder-precision: {err}");
            std::process::exit(2);
        })
    })
}

#[cfg(feature = "full")]
fn parse_checked_value_flag(args: &[String], flag: &str) -> Result<Option<String>, String> {
    let mut found: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            if found.is_some() {
                return Err(format!("Duplicate {flag} flag"));
            }
            match args.get(i + 1) {
                Some(v) if !v.trim().is_empty() && !v.starts_with("--") => {
                    found = Some(v.clone());
                    i += 2;
                    continue;
                }
                _ => {
                    return Err(format!("Invalid {flag}: requires a non-empty value"));
                }
            }
        }
        i += 1;
    }
    Ok(found)
}

/// Unified accelerator CLI parser shared across `synth`, `stream-sim`, `bench-stage`, and
/// `bench-vox2-batch`. Supports `--accel-policy` + `--accel-perf` alongside backward-compatible
/// legacy flags (`--htp-perf`, `--no-htp-lm`, `--htp-lm`, `--no-locenc-htp`), rejecting
/// contradictory combinations with an explicit error.
#[cfg(feature = "full")]
pub(crate) fn parse_accel_offload_config(
    args: &[String],
    default_policy: AccelPolicy,
    default_perf: PerfHint,
    legacy_prefer_batch4: Option<bool>,
) -> Result<AccelOffloadConfig, String> {
    let policy_raw = parse_checked_value_flag(args, "--accel-policy")?;
    let no_htp_lm = has_flag(args, "--no-htp-lm");
    let htp_lm = has_flag(args, "--htp-lm");
    let no_locenc = has_flag(args, "--no-locenc-htp");
    let has_legacy_policy = no_htp_lm || htp_lm || no_locenc;

    if policy_raw.is_some() && has_legacy_policy {
        return Err(
            "Cannot combine --accel-policy with legacy flag(s) (--no-htp-lm / --htp-lm / --no-locenc-htp)"
                .into(),
        );
    }
    if htp_lm && no_htp_lm {
        return Err("Cannot combine --htp-lm and --no-htp-lm".into());
    }
    if htp_lm && no_locenc {
        return Err(
            "Cannot combine --htp-lm with --no-locenc-htp (Full-Accel LM requires LocEnc)".into(),
        );
    }

    let policy = if let Some(raw) = policy_raw {
        AccelPolicy::parse(&raw).map_err(|e| format!("Invalid --accel-policy: {e}"))?
    } else if has_legacy_policy {
        if htp_lm {
            AccelPolicy::FullAccel
        } else {
            AccelPolicy::Hybrid {
                prefer_batch4: legacy_prefer_batch4.unwrap_or(false),
                offload_encoder: !no_locenc,
            }
        }
    } else {
        default_policy
    };

    let accel_perf_raw = parse_checked_value_flag(args, "--accel-perf")?;
    let htp_perf_raw = parse_checked_value_flag(args, "--htp-perf")?;
    if accel_perf_raw.is_some() && htp_perf_raw.is_some() {
        return Err("Cannot combine --accel-perf with legacy --htp-perf".into());
    }
    let initial_perf_hint = match accel_perf_raw.or(htp_perf_raw) {
        Some(raw) => PerfHint::from_str_name(&raw).ok_or_else(|| {
            format!(
                "Invalid --accel-perf / --htp-perf `{raw}` (expected burst|sustained|balanced|eco)"
            )
        })?,
        None => default_perf,
    };

    let plugin_dir = parse_checked_value_flag(args, "--plugin-dir")?.map(PathBuf::from);
    let graph_dir = parse_checked_value_flag(args, "--graph-dir")?.map(PathBuf::from);

    Ok(AccelOffloadConfig {
        policy,
        plugin_dir,
        graph_dir,
        initial_perf_hint,
    })
}

#[cfg(all(test, feature = "full"))]
mod tests {
    use super::parse_accel_offload_config;
    use voice_runtime::accel::{AccelPolicy, PerfHint};

    fn svec(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn unified_accel_cli_flags_and_legacy_shim_validation() {
        // 1. Unified flags parse cleanly
        let c1 = parse_accel_offload_config(
            &svec("--plugin-dir /p --graph-dir /g --accel-policy hybrid-b4 --accel-perf eco"),
            AccelPolicy::Auto,
            PerfHint::Sustained,
            None,
        )
        .unwrap();
        assert_eq!(
            c1.policy,
            AccelPolicy::Hybrid {
                prefer_batch4: true,
                offload_encoder: true,
            }
        );
        assert_eq!(c1.initial_perf_hint, PerfHint::Eco);
        assert_eq!(c1.plugin_dir.as_deref(), Some(std::path::Path::new("/p")));
        assert_eq!(c1.graph_dir.as_deref(), Some(std::path::Path::new("/g")));

        // 2. Legacy flags map cleanly when --accel-policy is absent
        let c2 = parse_accel_offload_config(
            &svec("--no-htp-lm --no-locenc-htp --htp-perf balanced"),
            AccelPolicy::Auto,
            PerfHint::Sustained,
            None,
        )
        .unwrap();
        assert_eq!(
            c2.policy,
            AccelPolicy::Hybrid {
                prefer_batch4: false,
                offload_encoder: false,
            }
        );
        assert_eq!(c2.initial_perf_hint, PerfHint::Balanced);

        let c3 = parse_accel_offload_config(
            &svec("--htp-lm"),
            AccelPolicy::Hybrid {
                prefer_batch4: false,
                offload_encoder: true,
            },
            PerfHint::Sustained,
            Some(false),
        )
        .unwrap();
        assert_eq!(c3.policy, AccelPolicy::FullAccel);

        // 3. Contradictory combinations rejected explicitly
        for bad in [
            "--accel-policy full --no-htp-lm",
            "--accel-policy auto --htp-lm",
            "--accel-policy hybrid --no-locenc-htp",
            "--htp-lm --no-htp-lm",
            "--htp-lm --no-locenc-htp",
            "--accel-perf balanced --htp-perf sustained",
            "--accel-policy turbo",
            "--accel-perf nitro",
            "--accel-policy",
            "--graph-dir",
        ] {
            assert!(
                parse_accel_offload_config(
                    &svec(bad),
                    AccelPolicy::Auto,
                    PerfHint::Balanced,
                    None
                )
                .is_err(),
                "expected error for: {bad}"
            );
        }
    }
}
