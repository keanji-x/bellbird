//! `voice-cli synth` subcommand: single-utterance end-to-end VoxCPM synthesis.

use std::path::PathBuf;
use std::time::Instant;

use voice_contract::{CancelToken, ModelSource};
use voice_dsp::SonicTimeScaler;
use voice_hal::DeviceProfile;
use voice_runtime::accel::{AccelPolicy, PerfHint};
use voice_runtime::package::{ModelArch, QttsContainer};
use voice_runtime::VocoderPrecision;
use voice_voxcpm::accel::resolve_voxcpm_htp_bundle;
use voice_voxcpm::{VoxCpm15Dims, VoxCpm15Engine, VoxCpmGenerateConfig, VoxCpmSharedCache};

use crate::sys_metrics::read_peak_rss_mb;
use crate::wav::{compute_pcm_quality, write_wav_pcm16_mono};
use crate::{
    has_flag, parse_accel_offload_config, parse_optional_usize_flag, parse_string_flag,
    parse_usize_flag, parse_vocoder_precision_flag, print_profile, reject_prosody_lm_for_tts_cli,
};

pub(crate) fn run_synth(args: &[String]) {
    let qtts_path = parse_string_flag(args, "--qtts").unwrap_or_else(|| {
        eprintln!("Missing required --qtts <path>");
        std::process::exit(2);
    });
    let repack_dir = parse_string_flag(args, "--repack-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/qtts_repack"));
    let text =
        parse_string_flag(args, "--text").unwrap_or_else(|| "你好，欢迎收听有声书。".to_string());
    let rate = parse_string_flag(args, "--rate")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(1.0)
        .clamp(0.5, 2.5);
    let out_wav = parse_string_flag(args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/voxcpm_synth.wav"));
    let seed = parse_string_flag(args, "--seed")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(42);
    let ar_b1_threads_override = parse_optional_usize_flag(args, "--threads");
    let voc_threads_override = parse_optional_usize_flag(args, "--vocoder-threads");
    let accel_cfg = parse_accel_offload_config(args, AccelPolicy::Auto, PerfHint::Sustained, None)
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        });
    let htp_perf = accel_cfg.initial_perf_hint;
    let vocoder_precision = parse_vocoder_precision_flag(args);

    let profile = DeviceProfile::probe();
    print_profile(&profile);

    let t_open = Instant::now();
    let container =
        QttsContainer::open(&ModelSource::FilePath(qtts_path.clone())).expect("open .qtts");
    reject_prosody_lm_for_tts_cli(&container, "synth");
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    if container.arch() != ModelArch::VoxCpm15 {
        eprintln!(
            "Unsupported .qtts model architecture for synth: {}",
            container.arch()
        );
        std::process::exit(2);
    }

    let t_repack = Instant::now();
    let repack = container
        .open_or_build_repack_cache(&repack_dir, profile.isa_tier)
        .expect("open/build repack cache");
    let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;

    let timesteps = parse_usize_flag(args, "--timesteps", 6);
    let cfg_value = parse_string_flag(args, "--cfg")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(2.0);
    let vox_temp = parse_string_flag(args, "--temperature")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(1.0);
    let max_patches = parse_usize_flag(args, "--max-patches", 2000);
    let no_retry = has_flag(args, "--no-retry");

    let t_bind = Instant::now();
    let dims_preview = VoxCpm15Dims::from_qtts(&container).expect("parse VoxCPM dims");
    let htp_bundle = resolve_voxcpm_htp_bundle(
        &profile,
        &repack_dir,
        container.model_fingerprint,
        dims_preview.is_v2,
        dims_preview.dit_mean_mode,
        &accel_cfg,
    );
    let exec_profile = htp_bundle.profile;
    let shared = VoxCpmSharedCache::from_qtts(&container).expect("load VoxCpmSharedCache");
    let vox = VoxCpm15Engine::load_with_bundle_and_precision(
        &container,
        &repack,
        profile.isa_tier,
        &shared,
        &htp_bundle,
        vocoder_precision.unwrap_or(VocoderPrecision::Auto),
    )
    .expect("load VoxCpm15Engine");
    let bind_ms = t_bind.elapsed().as_secs_f64() * 1000.0;

    let vox_cfg = VoxCpmGenerateConfig {
        text: text.clone(),
        max_len: max_patches,
        inference_timesteps: timesteps,
        cfg_value,
        temperature: vox_temp,
        retry_badcase: !no_retry,
        seed,
        perf_hint: htp_perf,
        ..Default::default()
    };

    let (mut pcm_f32, stats) = vox
        .synthesize_native_44k(
            &profile,
            &vox_cfg,
            ar_b1_threads_override,
            voc_threads_override,
            &CancelToken::new(),
        )
        .expect("VoxCPM synthesis failed");

    let native_sr = vox.dims.sample_rate;
    if (rate - 1.0).abs() >= 1e-3 && !pcm_f32.is_empty() {
        let scaler = SonicTimeScaler::new(native_sr as usize);
        pcm_f32 = scaler.process(&pcm_f32, rate);
    }

    let (rms_db, peak, non_finite) = compute_pcm_quality(&pcm_f32);
    let peak_rss_mb = read_peak_rss_mb();
    write_wav_pcm16_mono(&out_wav, native_sr, &pcm_f32).expect("write WAV file");

    let model_label = if vox.dims.is_v2 {
        "VoxCPM2"
    } else {
        "VoxCPM 1.5"
    };
    println!(
        "\n{} E2E Synthesis Complete [backend={} isa={:?} execution_profile={} loc_dit_backend={} loc_enc_backend={} htp_perf={}] -> {}\n  \
         text_tokens={} | patches={} (6.25Hz) | stopped_by_head={} | timesteps={} | cfg={:.2} | rate={:.2}x\n  \
         cpu_loc_dit_loaded={} | cpu_loc_enc_loaded={} | threads(ar={}, voc={}) | samples={} ({}Hz PCM16 mono) | non_finite={} | peak={:.4}\n  \
         open_ms={:.2} | repack_ms={:.2} (hit={}) | bind_ms={:.2} | ttfa_ms={:.2}\n  \
         prefill_ms={:.2} | lm_ms={:.2} | locdit_ms={:.2} | locenc_ms={:.2} | ar_dit_ms={:.2} | vae_ms={:.2}\n  \
         wall_ms={:.2} | audio_sec={:.3} | rtf={:.4} | peak_rss_mb={:.1} | rms_db={:.2}",
        model_label,
        vox.backend_name(),
        profile.isa_tier,
        exec_profile,
        vox.loc_dit_backend_name(),
        stats.loc_enc_backend,
        htp_perf,
        out_wav.display(),
        stats.text_tokens,
        stats.patches_generated,
        stats.stopped_by_head,
        timesteps,
        cfg_value,
        rate,
        vox.has_cpu_loc_dit(),
        stats.cpu_loc_enc_loaded,
        stats.ar_threads,
        stats.vocoder_threads,
        pcm_f32.len(),
        native_sr,
        non_finite,
        peak,
        open_ms,
        repack_ms,
        repack.was_cache_hit(),
        bind_ms,
        stats.ttfa_ms,
        stats.prefill_ms,
        stats.lm_ms,
        stats.locdit_ms,
        stats.locenc_ms,
        stats.ar_dit_ms,
        stats.vae_ms,
        stats.wall_ms,
        stats.audio_sec,
        stats.rtf,
        peak_rss_mb,
        rms_db,
    );
}
