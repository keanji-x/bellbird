//! `voice-cli stress` subcommand: sustained multi-paragraph CPU synthesis soak test.

use std::path::PathBuf;
use std::time::Instant;

use voice_contract::{CancelToken, ModelSource, SynthesisRequest, ThermalLevel};
use voice_engine::OutputMode;
use voice_hal::DeviceProfile;
use voice_models::text_frontend::split_sentences;
use voice_runtime::accel::{AccelPolicy, PerfHint};
use voice_runtime::package::{ModelArch, QttsContainer};
use voice_runtime::{ModelLoadConfig, VocoderPrecision};
use voice_voxcpm::accel::resolve_voxcpm_htp_bundle;
use voice_voxcpm::{VoxCpm15Dims, VoxCpm15Engine, VoxCpmGenerateConfig, VoxCpmSharedCache};

use super::{parse_optional_u64_flag, read_stream_to_f32, STRESS_NOVEL_PARAGRAPHS};
use crate::sys_metrics::{read_battery_temp_c, read_peak_rss_mb, read_vm_rss_mb};
use crate::wav::write_wav_pcm16_mono;
use crate::{
    has_flag, parse_accel_offload_config, parse_string_flag, parse_usize_flag,
    parse_vocoder_precision_flag, print_profile, reject_prosody_lm_for_tts_cli,
};

pub(crate) fn run_stress(args: &[String]) {
    let qtts_path = parse_string_flag(args, "--qtts").unwrap_or_else(|| {
        eprintln!("Missing required --qtts <path>");
        std::process::exit(2);
    });
    let repack_dir = parse_string_flag(args, "--repack-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/qtts_repack"));
    let rounds = parse_usize_flag(args, "--rounds", 3).max(1);
    let timesteps = parse_usize_flag(args, "--timesteps", 6);
    let paced_speed = parse_string_flag(args, "--paced")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|&v| v > 0.0);
    let out_wav = parse_string_flag(args, "--out").map(PathBuf::from);
    let explicit_seed = parse_optional_u64_flag(args, "--seed").unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    let seed_base = explicit_seed.unwrap_or(42);
    let accel_cfg = parse_accel_offload_config(args, AccelPolicy::Auto, PerfHint::Sustained, None)
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        });

    let profile = DeviceProfile::probe();
    print_profile(&profile);

    let source = ModelSource::FilePath(qtts_path.clone());
    let total_paras = rounds * STRESS_NOVEL_PARAGRAPHS.len();
    let total_chars: usize = (0..total_paras)
        .map(|i| {
            STRESS_NOVEL_PARAGRAPHS[i % STRESS_NOVEL_PARAGRAPHS.len()]
                .chars()
                .count()
        })
        .sum();

    let mut all_pcm: Vec<f32> = Vec::new();
    let mut total_audio_sec = 0.0f64;
    let mut total_wall_ms = 0.0f64;
    let mut min_rtf = f64::INFINITY;
    let mut max_rtf = 0.0f64;
    let rss_start = read_vm_rss_mb();
    let temp_start = read_battery_temp_c();
    let mut temp_peak = temp_start.unwrap_or(0.0);

    let out_sr: u32 = if has_flag(args, "--timesteps") || explicit_seed.is_some() {
        let t_open = Instant::now();
        let container = QttsContainer::open(&source).unwrap_or_else(|e| {
            eprintln!("Failed to open .qtts {qtts_path}: {e}");
            std::process::exit(2);
        });
        reject_prosody_lm_for_tts_cli(&container, "stress");
        if container.arch() != ModelArch::VoxCpm15 {
            eprintln!(
                "--timesteps/--seed offline stress path is only supported for voxcpm models (got {})",
                container.arch()
            );
            std::process::exit(2);
        }
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        let t_repack = Instant::now();
        let repack = container
            .open_or_build_repack_cache(&repack_dir, profile.isa_tier)
            .expect("open/build repack cache");
        let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;
        let dims_preview = VoxCpm15Dims::from_qtts(&container).expect("parse VoxCPM dims");
        let htp_bundle = resolve_voxcpm_htp_bundle(
            &profile,
            &repack_dir,
            container.model_fingerprint,
            dims_preview.is_v2,
            dims_preview.dit_mean_mode,
            &accel_cfg,
        );
        println!(
            "\n=== Sustained Chapter Stress Test: arch={} execution_profile={} htp_perf={} paragraphs={} chars={} open={:.2}ms repack={:.2}ms (hit={}) ===",
            container.arch(),
            htp_bundle.profile,
            accel_cfg.initial_perf_hint,
            total_paras,
            total_chars,
            open_ms,
            repack_ms,
            repack.was_cache_hit(),
        );
        let shared = VoxCpmSharedCache::from_qtts(&container).expect("load VoxCpmSharedCache");
        let vox = VoxCpm15Engine::load_with_bundle_and_precision(
            &container,
            &repack,
            profile.isa_tier,
            &shared,
            &htp_bundle,
            parse_vocoder_precision_flag(args).unwrap_or(VocoderPrecision::Auto),
        )
        .expect("load VoxCpm15Engine");
        let sr = vox.dims.sample_rate;
        for p_idx in 0..total_paras {
            let text = STRESS_NOVEL_PARAGRAPHS[p_idx % STRESS_NOVEL_PARAGRAPHS.len()];
            let sentences = split_sentences(text);
            let mut para_wall_ms = 0.0f64;
            let mut para_audio_sec = 0.0f64;
            let mut para_ttfa = 0.0f64;
            for (si, sent) in sentences.iter().enumerate() {
                let cfg = VoxCpmGenerateConfig {
                    text: sent.clone(),
                    inference_timesteps: timesteps,
                    seed: seed_base + (p_idx * 16 + si) as u64,
                    perf_hint: accel_cfg.initial_perf_hint,
                    ..Default::default()
                };
                let (pcm, st) = vox
                    .synthesize_native_44k(&profile, &cfg, None, None, &CancelToken::new())
                    .expect("VoxCPM stress synth");
                if si == 0 {
                    para_ttfa = st.ttfa_ms;
                }
                para_wall_ms += st.wall_ms;
                para_audio_sec += st.audio_sec;
                if out_wav.is_some() {
                    all_pcm.extend_from_slice(&pcm);
                    all_pcm.resize(all_pcm.len() + (sr as usize * 160) / 1000, 0.0);
                }
            }
            let rtf = para_wall_ms / (para_audio_sec * 1000.0).max(1e-6);
            min_rtf = min_rtf.min(rtf);
            max_rtf = max_rtf.max(rtf);
            total_audio_sec += para_audio_sec;
            total_wall_ms += para_wall_ms;
            let rss = read_vm_rss_mb();
            let peak_rss = read_peak_rss_mb();
            let temp = read_battery_temp_c();
            if let Some(t) = temp {
                temp_peak = temp_peak.max(t);
            }
            println!(
                "  [para {}/{}] chars={} audio={:.2}s wall={:.2}s rtf={:.4} ttfa={:.1}ms vm_rss={:.1}MB peak_rss={:.1}MB temp={}",
                p_idx + 1,
                total_paras,
                text.chars().count(),
                para_audio_sec,
                para_wall_ms / 1000.0,
                rtf,
                para_ttfa,
                rss,
                peak_rss,
                temp.map(|t| format!("{t:.1}C")).unwrap_or_else(|| "n/a".into()),
            );
            if let Some(spd) = paced_speed {
                let play_ms = (para_audio_sec * 1000.0) / spd;
                let sleep_ms = (play_ms - para_wall_ms).max(0.0) as u64;
                if sleep_ms > 0 && p_idx + 1 < total_paras {
                    std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
                }
            }
        }
        sr
    } else {
        let t_bind = Instant::now();
        let load_cfg = ModelLoadConfig {
            vocoder_precision: parse_vocoder_precision_flag(args),
            accel: accel_cfg,
        };
        let pipeline =
            voice_engine::open_tts_pipeline(&source, &repack_dir, OutputMode::Native, load_cfg)
                .unwrap_or_else(|e| {
                    eprintln!("Failed to initialize TTS pipeline for stress test: {e}");
                    std::process::exit(2);
                });
        let bind_ms = t_bind.elapsed().as_secs_f64() * 1000.0;
        let voices = pipeline.list_voices();
        let voice_id = parse_string_flag(args, "--speaker")
            .or_else(|| parse_string_flag(args, "--voice"))
            .unwrap_or_else(|| {
                voices
                    .first()
                    .map(|v| v.voice_id.clone())
                    .unwrap_or_default()
            });
        let sr = pipeline.output_sample_rate();
        println!(
            "\n=== Sustained Chapter Stress Test: pipeline={} paragraphs={} chars={} init={:.2}ms voice={} ===",
            pipeline.pipeline_name(),
            total_paras,
            total_chars,
            bind_ms,
            voice_id,
        );
        for p_idx in 0..total_paras {
            let text = STRESS_NOVEL_PARAGRAPHS[p_idx % STRESS_NOVEL_PARAGRAPHS.len()];
            let t_req = Instant::now();
            let mut stream = pipeline
                .synthesize_stream(
                    SynthesisRequest {
                        text: text.to_string(),
                        voice_id: voice_id.clone(),
                        speech_rate: 1.0,
                    },
                    CancelToken::new(),
                    ThermalLevel::None,
                )
                .unwrap_or_else(|e| {
                    eprintln!("Stress synthesis failed on paragraph {}: {e}", p_idx + 1);
                    std::process::exit(1);
                });
            let (pcm, ttfa_ms) = read_stream_to_f32(&mut *stream, sr, t_req).unwrap_or_else(|e| {
                eprintln!("Stress stream read failed on paragraph {}: {e}", p_idx + 1);
                std::process::exit(1);
            });
            let para_wall_ms = t_req.elapsed().as_secs_f64() * 1000.0;
            let para_audio_sec = pcm.len() as f64 / sr.max(1) as f64;
            if out_wav.is_some() {
                all_pcm.extend_from_slice(&pcm);
                all_pcm.resize(all_pcm.len() + (sr as usize * 160) / 1000, 0.0);
            }
            let rtf = para_wall_ms / (para_audio_sec * 1000.0).max(1e-6);
            min_rtf = min_rtf.min(rtf);
            max_rtf = max_rtf.max(rtf);
            total_audio_sec += para_audio_sec;
            total_wall_ms += para_wall_ms;
            let rss = read_vm_rss_mb();
            let peak_rss = read_peak_rss_mb();
            let temp = read_battery_temp_c();
            if let Some(t) = temp {
                temp_peak = temp_peak.max(t);
            }
            println!(
                "  [para {}/{}] chars={} audio={:.2}s wall={:.2}s rtf={:.4} ttfa={:.1}ms vm_rss={:.1}MB peak_rss={:.1}MB temp={}",
                p_idx + 1,
                total_paras,
                text.chars().count(),
                para_audio_sec,
                para_wall_ms / 1000.0,
                rtf,
                ttfa_ms.unwrap_or(0.0),
                rss,
                peak_rss,
                temp.map(|t| format!("{t:.1}C")).unwrap_or_else(|| "n/a".into()),
            );
            if let Some(spd) = paced_speed {
                let play_ms = (para_audio_sec * 1000.0) / spd;
                let sleep_ms = (play_ms - para_wall_ms).max(0.0) as u64;
                if sleep_ms > 0 && p_idx + 1 < total_paras {
                    std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
                }
            }
        }
        sr
    };

    let overall_rtf = total_wall_ms / (total_audio_sec * 1000.0).max(1e-6);
    let rss_end = read_vm_rss_mb();
    let peak_rss = read_peak_rss_mb();
    println!(
        "\n=== STRESS SUMMARY ===\n  \
         total_chars={} | total_audio={:.2}s ({:.2} min) | total_wall={:.2}s\n  \
         overall_rtf={:.4} (min={:.4}, max={:.4}) | 1.5x_ready={} | 2.0x_ready={}\n  \
         vm_rss: {:.1}MB -> {:.1}MB (peak={:.1}MB) | temp: {} -> peak {:.1}C",
        total_chars,
        total_audio_sec,
        total_audio_sec / 60.0,
        total_wall_ms / 1000.0,
        overall_rtf,
        min_rtf,
        max_rtf,
        overall_rtf <= 0.667,
        overall_rtf <= 0.50,
        rss_start,
        rss_end,
        peak_rss,
        temp_start.map(|t| format!("{t:.1}C")).unwrap_or_else(|| "n/a".into()),
        temp_peak,
    );

    if let Some(wav_path) = out_wav {
        write_wav_pcm16_mono(&wav_path, out_sr, &all_pcm).unwrap_or_else(|e| {
            eprintln!("Failed to write stress WAV {}: {e}", wav_path.display());
            std::process::exit(1);
        });
        println!("  Saved full stress chapter WAV -> {}", wav_path.display());
    }
}
