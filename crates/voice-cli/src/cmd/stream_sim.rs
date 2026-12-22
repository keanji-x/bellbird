//! `voice-cli stream-sim` subcommand: real-time AudioTrack streaming continuity simulator.

use std::path::{Path, PathBuf};
use std::time::Instant;

use voice_contract::{
    CancelToken, ModelSource, SynthesisRequest, ThermalLevel, AUDIO_BYTES_PER_SAMPLE,
};
use voice_engine::OutputMode;
use voice_runtime::accel::{AccelPolicy, PerfHint};
use voice_runtime::buffering::{Buffering, FixedBudget};
use voice_runtime::ModelLoadConfig;

use super::STRESS_NOVEL_PARAGRAPHS;
use crate::sys_metrics::read_vm_rss_mb;
use crate::wav::write_wav_pcm16_mono;
use crate::{
    has_flag, parse_accel_offload_config, parse_optional_usize_flag, parse_string_flag,
    parse_usize_flag, parse_vocoder_precision_flag,
};

/// Real-time Android `AudioTrack` streaming continuity simulator exercising the EXACT production
/// 6-API pipeline (`init_engine` -> `synthesize_stream` -> `read_pcm_into` in 200 ms chunks).
///
/// Tracks `TTFA`, `underrun_count`, `total_stall_ms`, `max_stall_ms`, and E2E `RTF` across one or
/// more consecutive synthesis calls (to verify warm Prefix KV / VoxCPM voice-lock persistence!).
pub(crate) fn run_stream_sim(args: &[String]) {
    let qtts_path = parse_string_flag(args, "--qtts").unwrap_or_else(|| {
        eprintln!("Missing required --qtts <path>");
        std::process::exit(2);
    });
    let repack_dir =
        parse_string_flag(args, "--repack-dir").unwrap_or_else(|| "/tmp/qtts_repack".to_string());
    let text_arg = parse_string_flag(args, "--text");
    let voice_arg =
        parse_string_flag(args, "--speaker").or_else(|| parse_string_flag(args, "--voice"));
    let rate = parse_string_flag(args, "--rate")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(1.0)
        .clamp(0.5, 2.5);
    let rounds = parse_usize_flag(args, "--rounds", 1).max(1);
    let out_wav = parse_string_flag(args, "--out").map(PathBuf::from);
    let pcm_budget_secs = parse_optional_usize_flag(args, "--pcm-budget-secs");
    let print_obs = has_flag(args, "--print-obs");
    let load_cfg = ModelLoadConfig {
        vocoder_precision: parse_vocoder_precision_flag(args),
        accel: parse_accel_offload_config(args, AccelPolicy::Auto, PerfHint::Balanced, None)
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(2);
            }),
    };

    let t_init = Instant::now();
    let source = ModelSource::FilePath(qtts_path.clone());
    let cache_path = Path::new(&repack_dir);
    let output_mode = if has_flag(args, "--native-rate") {
        OutputMode::Native
    } else {
        OutputMode::Contract
    };
    let pipeline = voice_engine::open_tts_pipeline(&source, cache_path, output_mode, load_cfg)
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        });
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
    let voices = pipeline.list_voices();
    let voice_id = voice_arg.unwrap_or_else(|| {
        voices
            .first()
            .map(|v| v.voice_id.clone())
            .unwrap_or_else(|| "zh_narrator_calm".to_string())
    });
    println!(
        "=== REAL-TIME AUDIOTRACK STREAM-SIM ===\n  pipeline={} | qtts={} | init={:.2}ms | voice={} | rate={:.2}x | rounds={}",
        pipeline.pipeline_name(), qtts_path, init_ms, voice_id, rate, rounds
    );

    // Optional simulated sink. Unlike throughput mode, limit delivery to this
    // much unread audio, then drain at real time before starting another request.
    let pace_ms = parse_usize_flag(args, "--pace-ms", 0);
    let wait_until = |origin: Instant, end_sec: f64| {
        let delay = end_sec - origin.elapsed().as_secs_f64();
        if delay > 0.0 {
            std::thread::sleep(std::time::Duration::from_secs_f64(delay));
        }
    };
    if pace_ms > 0 {
        println!("  paced_sink_ms={pace_ms} (wall and RTF include consumer waits)");
    }

    let mut all_pcm_f32: Vec<f32> = Vec::new();
    let output_hz = pipeline.output_sample_rate();
    println!("  output_hz={output_hz}");
    let bytes_per_sec = (output_hz as f64) * (AUDIO_BYTES_PER_SAMPLE as f64);

    for r in 0..rounds {
        let text = text_arg
            .clone()
            .unwrap_or_else(|| STRESS_NOVEL_PARAGRAPHS[r % STRESS_NOVEL_PARAGRAPHS.len()].to_string());
        let t_req = Instant::now();
        let mut stream = pipeline
            .synthesize_stream(
                SynthesisRequest {
                    text: text.clone(),
                    voice_id: voice_id.clone(),
                    speech_rate: rate,
                },
                CancelToken::new(),
                ThermalLevel::None,
            )
            .expect("synthesize_stream");
        if let Some(secs) = pcm_budget_secs {
            let clamped = (secs as u64).clamp(3, 60);
            stream
                .configure_buffering(
                    Buffering::new(
                        std::time::Duration::ZERO,
                        std::time::Duration::from_secs(clamped),
                        FixedBudget,
                    )
                    .expect("valid PCM budget"),
                )
                .expect("configure stream buffering");
        }

        let mut buf = vec![0u8; output_hz as usize / 5 * AUDIO_BYTES_PER_SAMPLE];
        let mut ttfa_ms: Option<f64> = None;
        let mut play_origin: Option<Instant> = None;
        let mut playhead_end_sec = 0.0f64;
        let mut total_bytes = 0usize;
        let mut underrun_count = 0usize;
        let mut total_stall_ms = 0.0f64;
        let mut max_stall_ms = 0.0f64;
        let mut chunk_idx = 0usize;

        while let Some(meta) = stream.read_pcm_into(&mut buf).expect("read_pcm_into") {
            let n = meta.bytes_written as usize;
            if n > 0 {
                let now = Instant::now();
                let chunk_audio_sec = (n as f64) / bytes_per_sec;
                if ttfa_ms.is_none() {
                    ttfa_ms = Some(t_req.elapsed().as_secs_f64() * 1000.0);
                    play_origin = Some(now);
                    playhead_end_sec = chunk_audio_sec;
                } else {
                    let elapsed_play = play_origin.unwrap().elapsed().as_secs_f64();
                    if elapsed_play > playhead_end_sec {
                        let stall_ms = (elapsed_play - playhead_end_sec) * 1000.0;
                        underrun_count += 1;
                        total_stall_ms += stall_ms;
                        max_stall_ms = max_stall_ms.max(stall_ms);
                        println!(
                            "    [UNDERRUN #{underrun_count}] at play_t={:.2}s (chunk {chunk_idx}): stall={:.1}ms",
                            elapsed_play, stall_ms
                        );
                        playhead_end_sec = elapsed_play + chunk_audio_sec;
                    } else {
                        playhead_end_sec += chunk_audio_sec;
                    }
                }
                total_bytes += n;
                chunk_idx += 1;

                if out_wav.is_some() {
                    for &pair in buf[..n].as_chunks::<2>().0 {
                        let s = i16::from_le_bytes(pair) as f32 / 32768.0;
                        all_pcm_f32.push(s);
                    }
                }
            }
            if pace_ms > 0 {
                if let Some(origin) = play_origin {
                    wait_until(origin, playhead_end_sec - pace_ms as f64 / 1000.0);
                }
            }
            if meta.is_final {
                break;
            }
        }

        if pace_ms > 0 {
            if let Some(origin) = play_origin {
                wait_until(origin, playhead_end_sec);
            }
        }
        let wall_sec = t_req.elapsed().as_secs_f64();
        let audio_sec = (total_bytes as f64) / bytes_per_sec;
        let rtf = wall_sec / audio_sec.max(1e-6);
        println!(
            "  [round {}/{}] chars={} | audio={:.2}s | wall={:.2}s | RTF={:.4} | TTFA={:.1}ms | underruns={} | total_stall={:.1}ms | max_stall={:.1}ms | vm_rss={:.1}MB",
            r + 1,
            rounds,
            text.chars().count(),
            audio_sec,
            wall_sec,
            rtf,
            ttfa_ms.unwrap_or(0.0),
            underrun_count,
            total_stall_ms,
            max_stall_ms,
            read_vm_rss_mb(),
        );
        if print_obs {
            if let Some(obs) = stream.observation() {
                obs.update(|f| {
                    let p = f.patches.max(1) as f64;
                    println!(
                        "    [obs] anchor_ms={:.1} prefill_ms={:.1} lm_ms={:.1} ({:.2}/p) dit_ms={:.1} ({:.2}/p) vae_ms={:.1} ({:.2}/p) total_ms={:.1} audit_ms={:.1} patches={} first_patch_ms={:.1} first_emit_ms={:.1} setup_ms={:.1}",
                        f.anchor_ms,
                        f.prefill,
                        f.lm,
                        f.lm / p,
                        f.dit,
                        f.dit / p,
                        f.vae,
                        f.vae / p,
                        f.total.unwrap_or(-1.0),
                        f.audit_ms,
                        f.patches,
                        f.first_patch_ms.unwrap_or(-1.0),
                        f.first_emit_ms.unwrap_or(-1.0),
                        f.setup_ms.unwrap_or(-1.0),
                    );
                    for &op in voice_runtime::observation::Op::ALL {
                        let m = f.metrics[op as usize];
                        let avg = if m.calls > 0 {
                            (m.ns as f64 / 1_000_000.0) / m.calls as f64
                        } else {
                            0.0
                        };
                        println!(
                            "    [op] {:?} (id={}) calls={} total_ms={:.1} avg_ms={:.2} bad={} failed={}",
                            op,
                            op.id(),
                            m.calls,
                            m.ns as f64 / 1_000_000.0,
                            avg,
                            m.bad,
                            m.failed,
                        );
                    }
                });
            }
        }
        if out_wav.is_some() && r + 1 < rounds {
            all_pcm_f32.resize(all_pcm_f32.len() + (output_hz as usize * 350) / 1000, 0.0);
        }
    }

    if let Some(wav_path) = out_wav {
        write_wav_pcm16_mono(&wav_path, output_hz, &all_pcm_f32)
            .expect("write stream-sim WAV");
        println!("  Saved streamed {output_hz} Hz WAV -> {}", wav_path.display());
    }
}
