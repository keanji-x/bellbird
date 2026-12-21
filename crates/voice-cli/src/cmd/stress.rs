//! `voice-cli stress` subcommand: sustained multi-paragraph CPU synthesis soak test.

use std::path::PathBuf;
use std::time::Instant;

use voice_contract::{CancelToken, ModelSource};
use voice_hal::DeviceProfile;
use voice_models::text_frontend::split_sentences;
use voice_runtime::package::{ModelArch, QttsContainer};
use voice_runtime::VocoderPrecision;
use voice_voxcpm::{VoxCpm15Engine, VoxCpmGenerateConfig, VoxCpmSharedCache};

use super::STRESS_NOVEL_PARAGRAPHS;
use crate::sys_metrics::{read_battery_temp_c, read_peak_rss_mb, read_vm_rss_mb};
use crate::wav::write_wav_pcm16_mono;
use crate::{
    parse_string_flag, parse_usize_flag, parse_vocoder_precision_flag, print_profile,
    reject_prosody_lm_for_tts_cli,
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
    let seed_base = parse_string_flag(args, "--seed")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(42);

    let profile = DeviceProfile::probe();
    print_profile(&profile);

    let t_open = Instant::now();
    let container =
        QttsContainer::open(&ModelSource::FilePath(qtts_path.clone())).expect("open .qtts");
    reject_prosody_lm_for_tts_cli(&container, "synth");
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let t_repack = Instant::now();
    let repack = container
        .open_or_build_repack_cache(&repack_dir, profile.isa_tier)
        .expect("open/build repack cache");
    let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;

    let total_paras = rounds * STRESS_NOVEL_PARAGRAPHS.len();
    let total_chars: usize = (0..total_paras)
        .map(|i| {
            STRESS_NOVEL_PARAGRAPHS[i % STRESS_NOVEL_PARAGRAPHS.len()]
                .chars()
                .count()
        })
        .sum();
    println!(
        "\n=== Sustained Chapter Stress Test: arch={:?} paragraphs={} chars={} open={:.2}ms repack={:.2}ms (hit={}) ===",
        container.arch(),
        total_paras,
        total_chars,
        open_ms,
        repack_ms,
        repack.was_cache_hit(),
    );

    let mut all_pcm: Vec<f32> = Vec::new();
    let mut total_audio_sec = 0.0f64;
    let mut total_wall_ms = 0.0f64;
    let mut min_rtf = f64::INFINITY;
    let mut max_rtf = 0.0f64;
    let rss_start = read_vm_rss_mb();
    let temp_start = read_battery_temp_c();
    let mut temp_peak = temp_start.unwrap_or(0.0);

    let out_sr: u32 = match container.arch() {
        ModelArch::VoxCpm15 => {
            let shared = VoxCpmSharedCache::from_qtts(&container).expect("load VoxCpmSharedCache");
            let vox = VoxCpm15Engine::load_with_bundle_and_precision(
                &container,
                &repack,
                profile.isa_tier,
                &shared,
                &voice_voxcpm::accel::VoxCpmHtpBundle::cpu_only(),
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
        }
        ModelArch::ProsodyLm => {
            eprintln!("QTTS model is a prosody_lm director model, not a TTS engine");
            std::process::exit(2);
        }
        ModelArch::Unknown(other) => {
            eprintln!("Unsupported .qtts model architecture for stress test: {other}");
            std::process::exit(2);
        }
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
        write_wav_pcm16_mono(&wav_path, out_sr, &all_pcm).expect("write stress WAV");
        println!("  Saved full stress chapter WAV -> {}", wav_path.display());
    }
}
