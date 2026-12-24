//! Directed audiobook demo renderer (`voice-cli render-demo`).
//!
//! Exercises the exact production VoxCPM2 2.0B (Full-NPU / KleidiAI) pipeline to synthesize
//! synchronized multi-line listening demos, outputting 24 kHz / 48 kHz WAV audio plus ground-truth
//! per-line timestamps and waveform peaks for `site/player.js`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{json, Value};
use voice_contract::{
    CancelToken, ModelSource, ProsodyControlIntent, SynthesisRequest, ThermalLevel,
    AUDIO_SAMPLE_RATE,
};
use voice_hal::{ClusterRole, ClusterThreadPool, DeviceProfile};
use voice_voxcpm::accel::resolve_voxcpm_accel_bundle;
use voice_voxcpm::{
    VoxCpm15Dims, VoxCpm15Engine, VoxCpm15Pipeline, VoxCpmGenerateConfig, VoxCpmSharedCache,
    VoxCpmVoicePrompt,
};
use voice_models::{PipelineDiagnostics, VoiceAnchorStore, VoicePipeline};
use voice_runtime::accel::{AccelOffloadConfig, AccelPolicy, PerfHint};
use voice_runtime::package::QttsContainer;
use voice_runtime::stream::PcmStream;
use voice_runtime::{ModelLoadConfig, VocoderPrecision};

struct TrackSpec {
    id: String,
    lang: String,
    voice_design: Option<String>,
    anchor_text: Option<String>,
    rate: Option<f32>,
    seed: Option<u64>,
    timesteps: Option<usize>,
    lines: Vec<String>,
    line_controls: Vec<Option<String>>,
}

fn parse_tracks_manifest(text: &str) -> Vec<TrackSpec> {
    let val: Value = serde_json::from_str(text).expect("parse manifest json");
    val.as_array()
        .expect("manifest must be a JSON array")
        .iter()
        .map(|item| {
            let lines: Vec<String> = item["lines"]
                .as_array()
                .expect("track.lines")
                .iter()
                .map(|s| s.as_str().expect("line string").to_string())
                .collect();
            let line_controls: Vec<Option<String>> = item["line_controls"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_else(|| vec![None; lines.len()]);
            TrackSpec {
                id: item["id"].as_str().expect("track.id").to_string(),
                lang: item["lang"].as_str().expect("track.lang").to_string(),
                voice_design: item["voice_design"].as_str().map(str::to_string),
                anchor_text: item["anchor_text"].as_str().map(str::to_string),
                rate: item["rate"].as_f64().map(|v| v as f32),
                seed: item["seed"].as_u64(),
                timesteps: item["timesteps"].as_u64().map(|v| v as usize),
                lines,
                line_controls,
            }
        })
        .collect()
}

fn flag_str(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn collect_stream_pcm_i16(mut stream: Box<dyn PcmStream>) -> Vec<i16> {
    let mut out = Vec::new();
    let mut buf = vec![0u8; 9600];
    while let Some(meta) = stream.read_pcm_into(&mut buf).expect("read_pcm_into") {
        let n = meta.bytes_written as usize;
        for &pair in buf[..n].as_chunks::<2>().0 {
            out.push(i16::from_le_bytes(pair));
        }
        if meta.is_final {
            break;
        }
    }
    out
}

fn trim_edge_silence(pcm: &[i16], pad_samples: usize) -> &[i16] {
    let thresh: i16 = 180;
    let first = pcm.iter().position(|&s| s.saturating_abs() > thresh);
    let last = pcm.iter().rposition(|&s| s.saturating_abs() > thresh);
    match (first, last) {
        (Some(a), Some(b)) if b >= a => {
            let start = a.saturating_sub(pad_samples);
            let end = (b + 1 + pad_samples).min(pcm.len());
            &pcm[start..end]
        }
        _ => pcm,
    }
}

fn compute_peaks_126(pcm: &[i16]) -> Vec<u32> {
    const BARS: usize = 126;
    if pcm.is_empty() {
        return vec![10; BARS];
    }
    let mut raw = Vec::with_capacity(BARS);
    let mut max_rms = 1e-6f64;
    for i in 0..BARS {
        let start = i * pcm.len() / BARS;
        let end = ((i + 1) * pcm.len() / BARS).max(start + 1).min(pcm.len());
        let mut sum_sq = 0.0f64;
        for &s in &pcm[start..end] {
            let v = s as f64 / 32768.0;
            sum_sq += v * v;
        }
        let rms = (sum_sq / (end - start) as f64).sqrt();
        if rms > max_rms {
            max_rms = rms;
        }
        raw.push(rms);
    }
    raw.into_iter()
        .map(|r| {
            let norm = (r / max_rms).powf(0.75);
            (10.0 + norm * 75.0).round().clamp(10.0, 85.0) as u32
        })
        .collect()
}

fn trim_edge_silence_f32(pcm: &[f32], pad_samples: usize) -> &[f32] {
    let thresh = 0.0055f32;
    let first = pcm.iter().position(|&s| s.abs() > thresh);
    let last = pcm.iter().rposition(|&s| s.abs() > thresh);
    match (first, last) {
        (Some(a), Some(b)) if b >= a => {
            let start = a.saturating_sub(pad_samples);
            let end = (b + 1 + pad_samples).min(pcm.len());
            &pcm[start..end]
        }
        _ => pcm,
    }
}

fn active_rms_dbfs(samples: &[f32]) -> Option<f32> {
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for &s in samples {
        if s.abs() > 0.012 {
            let v = s as f64;
            sum_sq += v * v;
            count += 1;
        }
    }
    if count < 64 {
        return None;
    }
    let rms = (sum_sq / count as f64).sqrt();
    if rms > 1e-6 {
        Some((20.0 * rms.log10()) as f32)
    } else {
        None
    }
}

fn expressive_target_offset_db(ctrl: Option<&str>, director_gain_db: f32) -> f32 {
    match ctrl {
        Some(c) if c.contains("耳语") || c.contains("气声") => -2.0,
        Some(c) if c.contains("难过") || c.contains("悲伤") || c.contains("低沉") => -0.8,
        Some(c) if c.contains("温柔") || c.contains("轻柔") || c.contains("温暖") => -0.4,
        Some(c) if c.contains("紧张") || c.contains("压低") => 0.0,
        Some(c) if c.contains("生气") || c.contains("愤怒") || c.contains("激动") => 1.0,
        Some(c) if c.contains("愉快") || c.contains("笑意") => 0.3,
        _ => director_gain_db.clamp(-1.0, 1.0),
    }
}

fn apply_soft_edges_and_level(
    samples: &[f32],
    target_rms_db: f32,
    expressive_offset_db: f32,
    fade_samples: usize,
) -> (Vec<f32>, f32) {
    let desired_db = target_rms_db + expressive_offset_db;
    let applied_db = match active_rms_dbfs(samples) {
        Some(cur_db) => (desired_db - cur_db).clamp(-6.5, 6.5),
        None => expressive_offset_db.clamp(-3.0, 3.0),
    };
    let gain = 10.0f32.powf(applied_db / 20.0);
    let mut out: Vec<f32> = samples.iter().map(|&s| s * gain).collect();
    let n = out.len();
    let fade = fade_samples.min(n / 4);
    for i in 0..fade {
        let t = i as f32 / fade as f32;
        let w = 0.5 - 0.5 * (std::f32::consts::PI * t).cos();
        out[i] *= w;
        out[n - 1 - i] *= w;
    }
    (out, applied_db)
}

fn normalize_linear_to_i16(pcm: &[f32], target_peak: f32) -> Vec<i16> {
    let peak = pcm.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
    let scale = if peak > 1e-6 { target_peak / peak } else { 1.0 };
    pcm.iter()
        .map(|&s| ((s * scale).clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect()
}

fn parse_render_demo_accel_config(args: &[String]) -> Result<AccelOffloadConfig, String> {
    let has_plugin_dir = args.iter().any(|a| a == "--plugin-dir");
    let default_policy = if has_plugin_dir {
        AccelPolicy::FullAccel
    } else {
        AccelPolicy::CpuOnly
    };
    super::parse_accel_offload_config(args, default_policy, PerfHint::Sustained, None)
}

#[allow(clippy::too_many_arguments)]
fn run_native_48k(
    qtts_path: &str,
    repack_dir: &str,
    accel_cfg: AccelOffloadConfig,
    tracks: &[TrackSpec],
    out_dir: &Path,
) -> Result<(), String> {
    let profile = DeviceProfile::probe();
    let t0 = Instant::now();
    let container = QttsContainer::open(&ModelSource::FilePath(qtts_path.to_string()))
        .map_err(|e| format!("open qtts failed: {e}"))?;
    let dims = VoxCpm15Dims::from_qtts(&container)
        .map_err(|e| format!("invalid VoxCPM model: {e}"))?;
    let repack = container
        .open_or_build_repack_cache(Path::new(repack_dir), profile.isa_tier)
        .map_err(|e| format!("repack failed: {e}"))?;
    let shared = VoxCpmSharedCache::from_qtts(&container)
        .map_err(|e| format!("shared cache failed: {e}"))?;
    let perf_hint = accel_cfg.initial_perf_hint;
    let bundle = resolve_voxcpm_accel_bundle(
        &profile,
        Path::new(repack_dir),
        container.model_fingerprint,
        dims.dit_mean_mode,
        &accel_cfg,
        None,
    );
    let eng = VoxCpm15Engine::load_with_bundle_and_precision(
        &container,
        &repack,
        profile.isa_tier,
        &shared,
        &bundle,
        VocoderPrecision::Auto,
    )
    .map_err(|e| format!("load VoxCpm15Engine failed: {e}"))?;
    let sr = eng.dims.sample_rate;
    println!(
        "[render-demo 48k] loaded VoxCPM2 in {:.1}ms | sr={}Hz | profile={:?}",
        t0.elapsed().as_secs_f64() * 1000.0,
        sr,
        eng.execution_profile()
    );

    let ar_pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(1));

    for track in tracks {
        let base_seed = track.seed.unwrap_or(42);
        let steps = track.timesteps.unwrap_or(8);
        println!(
            "\n=== Rendering native {}Hz track `{}` (seed={}, steps={}) ===",
            sr, track.id, base_seed, steps
        );

        // 1. Native latent-space Voice Design anchor (ZERO 24kHz resample / ZERO VAE re-encode!)
        let prompt: Option<VoxCpmVoicePrompt> = if let (Some(desc), Some(anchor_text)) =
            (track.voice_design.as_deref(), track.anchor_text.as_deref())
        {
            let t_a = Instant::now();
            let anchor_cfg = VoxCpmGenerateConfig {
                text: anchor_text.to_string(),
                inference_timesteps: steps,
                retry_badcase: true,
                seed: base_seed,
                perf_hint,
                prompt: None,
                style_control: Some(desc.to_string()),
                ..Default::default()
            };
            let anchor_out = eng
                .synthesize_native_44k_with_patches(
                    &profile,
                    &anchor_cfg,
                    Some(1),
                    Some(1),
                    &CancelToken::new(),
                )
                .expect("native anchor synth");
            // Keep pristine native latent patches capped at 24 patches (~3.8s) so HTP KV has huge headroom.
            let patches: Vec<Vec<f32>> = anchor_out.patches.into_iter().take(24).collect();
            let embeds = eng
                .preencode_prompt_patches(
                    &ar_pool,
                    &patches,
                    perf_hint,
                    &CancelToken::new(),
                )
                .expect("preencode native anchor patches");
            println!(
                "  [native-anchor] {} patches ({:.2}s pristine {}Hz latents, 0 resample) in {:.1}ms | desc=\"{desc}\"",
                patches.len(),
                anchor_out.pcm.len() as f64 / sr as f64,
                sr,
                t_a.elapsed().as_secs_f64() * 1000.0
            );
            Some(VoxCpmVoicePrompt::new(
                anchor_text.to_string(),
                patches,
                Some(embeds),
            ))
        } else {
            None
        };

        let mut track_f32: Vec<f32> = Vec::new();
        let mut times: Vec<f64> = Vec::with_capacity(track.lines.len() + 1);
        let mut decisions: Vec<Value> = Vec::with_capacity(track.lines.len());
        const BASELINE_RMS_DB: f32 = -21.0;

        let resolved_lines: Vec<(Option<String>, u32, f32, &'static str)> = track
            .lines
            .iter()
            .enumerate()
            .map(|(j, _line)| {
                let manual_ctrl = track.line_controls.get(j).and_then(|c| c.clone());
                (manual_ctrl, 360, 0.0, "manual")
            })
            .collect();

        for (j, line) in track.lines.iter().enumerate() {
            let start_sec = track_f32.len() as f64 / sr as f64;
            times.push((start_sec * 100.0).round() / 100.0);

            let (ref ctrl, base_pause_ms, gain_db, src) = resolved_lines[j];
            let next_shifts_mood = resolved_lines
                .get(j + 1)
                .is_some_and(|(next_ctrl, _, _, _)| next_ctrl != ctrl);
            let pause_ms = if next_shifts_mood {
                (base_pause_ms + 180).clamp(440, 680)
            } else {
                base_pause_ms
            };

            let t_l = Instant::now();
            let line_cfg = VoxCpmGenerateConfig {
                text: line.clone(),
                inference_timesteps: steps,
                retry_badcase: true,
                seed: base_seed.wrapping_add(17).wrapping_add(j as u64),
                perf_hint,
                prompt: prompt.clone(),
                style_control: ctrl.clone(),
                ..Default::default()
            };
            let out = eng
                .synthesize_native_44k_with_patches(
                    &profile,
                    &line_cfg,
                    Some(1),
                    Some(1),
                    &CancelToken::new(),
                )
                .expect("native line synth");
            let trimmed = trim_edge_silence_f32(&out.pcm, (sr as usize * 85) / 1000);
            let target_offset = expressive_target_offset_db(ctrl.as_deref(), gain_db);
            let (shaped, applied_db) = apply_soft_edges_and_level(
                trimmed,
                BASELINE_RMS_DB,
                target_offset,
                (sr as usize * 18) / 1000,
            );
            track_f32.extend_from_slice(&shaped);

            let gap_ms = if j + 1 < track.lines.len() { pause_ms } else { 360 };
            let gap_samples = (gap_ms as usize * sr as usize) / 1000;
            track_f32.resize(track_f32.len() + gap_samples, 0.0);

            let end_sec = track_f32.len() as f64 / sr as f64;
            println!(
                "  [line {:02}] {:.2}s..{:.2}s ({:.1}ms wall) src={:<6} pause={}ms offset={:+.1}dB (applied={:+.1}dB) ctrl={:?} | {}",
                j + 1,
                start_sec,
                end_sec,
                t_l.elapsed().as_secs_f64() * 1000.0,
                src,
                pause_ms,
                target_offset,
                applied_db,
                ctrl.as_deref().unwrap_or("平静"),
                line
            );
            decisions.push(json!({
                "line": line,
                "start_sec": (start_sec * 100.0).round() / 100.0,
                "end_sec": (end_sec * 100.0).round() / 100.0,
                "control_prompt": ctrl,
                "pause_after_ms": pause_ms,
                "gain_db": target_offset,
                "source": src,
            }));
        }

        let duration_sec = (track_f32.len() as f64 / sr as f64 * 100.0).round() / 100.0;
        times.push(duration_sec);
        // Linear peak normalization to -1.0 dBTP (0.891) -> preserves 100% of whisper-vs-climax dynamics!
        let track_i16 = normalize_linear_to_i16(&track_f32, 0.891);
        let peaks = compute_peaks_126(&track_i16);

        let wav_path = out_dir.join(format!("{}.wav", track.id));
        crate::wav::write_wav_i16(&wav_path, sr, &track_i16).expect("write 48k wav");
        let meta = json!({
            "id": track.id,
            "sample_rate": sr,
            "duration_sec": duration_sec,
            "times": times,
            "peaks": peaks,
            "decisions": decisions,
        });
        let meta_path = out_dir.join(format!("{}.meta.json", track.id));
        std::fs::write(
            &meta_path,
            serde_json::to_string_pretty(&meta).expect("serialize meta"),
        )
        .expect("write meta json");
        println!(
            "  -> wrote {} ({}Hz, {:.2}s) + {}",
            wav_path.display(),
            sr,
            duration_sec,
            meta_path.display()
        );
    }
    Ok(())
}

fn load_demo_pipeline(
    qtts_path: &str,
    repack_dir: &Path,
    profile: DeviceProfile,
    load_cfg: &ModelLoadConfig,
) -> Result<VoxCpm15Pipeline, String> {
    let source = ModelSource::FilePath(qtts_path.to_string());
    let container = std::sync::Arc::new(
        QttsContainer::open(&source).map_err(|e| format!("open qtts failed: {e}"))?,
    );
    // Validate dims before building repack cache or parsing tokenizer so retired VoxCPM 1.5
    // packages always fail cleanly with the retirement diagnostic.
    let _dims = VoxCpm15Dims::from_qtts(&container)
        .map_err(|e| format!("load VoxCpm15Pipeline failed: {e}"))?;
    VoxCpm15Pipeline::from_container_with_config(container, repack_dir, profile, load_cfg)
        .map_err(|e| format!("load VoxCpm15Pipeline failed: {e}"))
}

pub fn run(args: &[String]) {
    let qtts_path = flag_str(args, "--qtts").expect("--qtts required");
    let repack_dir = flag_str(args, "--repack-dir").expect("--repack-dir required");
    let manifest_path = flag_str(args, "--manifest").expect("--manifest required");
    let out_dir = PathBuf::from(flag_str(args, "--out-dir").expect("--out-dir required"));
    let accel_cfg = parse_render_demo_accel_config(args).unwrap_or_else(|e| {
        eprintln!("render-demo: {e}");
        std::process::exit(2);
    });
    let native_48k = args.iter().any(|a| a == "--native-48k");

    std::fs::create_dir_all(&out_dir).expect("create out_dir");
    let tracks = parse_tracks_manifest(
        &std::fs::read_to_string(&manifest_path).expect("read manifest json"),
    );

    if native_48k {
        if let Err(err) = run_native_48k(
            &qtts_path,
            &repack_dir,
            accel_cfg,
            &tracks,
            &out_dir,
        ) {
            eprintln!("[render-demo 48k] {err}");
            std::process::exit(2);
        }
        return;
    }

    let profile = DeviceProfile::probe();
    let load_cfg = ModelLoadConfig {
        vocoder_precision: Some(VocoderPrecision::Auto),
        accel: accel_cfg,
    };

    let t0 = Instant::now();
    let pipeline = match load_demo_pipeline(
        &qtts_path,
        Path::new(&repack_dir),
        profile,
        &load_cfg,
    ) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("[render-demo] {err}");
            std::process::exit(2);
        }
    };
    println!(
        "[render-demo] loaded VoxCPM2 in {:.1}ms | htp_active={}",
        t0.elapsed().as_secs_f64() * 1000.0,
        pipeline.is_htp_active()
    );

    let default_voice_id = pipeline
        .list_voices()
        .first()
        .map(|v| v.voice_id.clone())
        .unwrap_or_else(|| "voxcpm_default".into());

    for track in &tracks {
        println!("\n=== Rendering track `{}` ({}) ===", track.id, track.lang);
        let rate = track.rate.unwrap_or(1.0);
        let voice_id = if let (Some(desc), Some(anchor_text)) =
            (track.voice_design.as_deref(), track.anchor_text.as_deref())
        {
            let t_a = Instant::now();
            let anchor_stream = pipeline
                .synthesize_stream_with_intent(
                    SynthesisRequest {
                        text: anchor_text.to_string(),
                        voice_id: default_voice_id.clone(),
                        speech_rate: 1.0,
                    },
                    ProsodyControlIntent::ManualOverride(Some(desc.to_string())),
                    CancelToken::new(),
                    ThermalLevel::None,
                )
                .expect("anchor synthesize");
            let raw_anchor = collect_stream_pcm_i16(anchor_stream);
            let trimmed_anchor = trim_edge_silence(&raw_anchor, 1200);
            let anchor_cancel = CancelToken::new();
            let meta = pipeline
                .create_voice_from_pcm(
                    &format!("demo_{}", track.id),
                    trimmed_anchor,
                    AUDIO_SAMPLE_RATE,
                    Some(&track.lang),
                    &anchor_cancel,
                )
                .expect("create_voice_from_pcm anchor");
            println!(
                "  [anchor] voice_id={} ({:.2}s PCM in {:.1}ms) desc=\"{desc}\"",
                meta.voice_id,
                trimmed_anchor.len() as f64 / AUDIO_SAMPLE_RATE as f64,
                t_a.elapsed().as_secs_f64() * 1000.0
            );
            meta.voice_id
        } else {
            default_voice_id.clone()
        };

        let mut track_pcm: Vec<i16> = Vec::new();
        let mut times: Vec<f64> = Vec::with_capacity(track.lines.len() + 1);
        let mut decisions: Vec<Value> = Vec::with_capacity(track.lines.len());

        for (j, line) in track.lines.iter().enumerate() {
            let start_sec = track_pcm.len() as f64 / AUDIO_SAMPLE_RATE as f64;
            times.push((start_sec * 100.0).round() / 100.0);

            let t_l = Instant::now();
            let manual_ctrl = track.line_controls.get(j).and_then(|c| c.clone());
            let stream = pipeline
                .synthesize_stream_with_intent(
                    SynthesisRequest {
                        text: line.clone(),
                        voice_id: voice_id.clone(),
                        speech_rate: rate,
                    },
                    ProsodyControlIntent::ManualOverride(manual_ctrl.clone()),
                    CancelToken::new(),
                    ThermalLevel::None,
                )
                .expect("synthesize line");
            let raw = collect_stream_pcm_i16(stream);
            let trimmed = trim_edge_silence(&raw, 1440); // 60ms natural breath padding
            track_pcm.extend_from_slice(trimmed);

            let (ctrl, pause_ms, gain_db, src) = (manual_ctrl, 280, 0.0, "manual");

            let gap_ms = if j + 1 < track.lines.len() {
                pause_ms
            } else {
                260
            };
            let gap_samples = (gap_ms as usize * AUDIO_SAMPLE_RATE as usize) / 1000;
            track_pcm.resize(track_pcm.len() + gap_samples, 0);

            let end_sec = track_pcm.len() as f64 / AUDIO_SAMPLE_RATE as f64;
            println!(
                "  [line {:02}] {:.2}s..{:.2}s ({:.1}ms wall) src={:<8} pause={}ms gain={:+.1}dB ctrl={:?} | {}",
                j + 1,
                start_sec,
                end_sec,
                t_l.elapsed().as_secs_f64() * 1000.0,
                src,
                pause_ms,
                gain_db,
                ctrl.as_deref().unwrap_or("平静"),
                line
            );
            decisions.push(json!({
                "line": line,
                "start_sec": (start_sec * 100.0).round() / 100.0,
                "end_sec": (end_sec * 100.0).round() / 100.0,
                "control_prompt": ctrl,
                "pause_after_ms": pause_ms,
                "gain_db": gain_db,
                "source": src,
            }));
        }

        let duration_sec = (track_pcm.len() as f64 / AUDIO_SAMPLE_RATE as f64 * 100.0).round() / 100.0;
        times.push(duration_sec);
        let peaks = compute_peaks_126(&track_pcm);

        let wav_path = out_dir.join(format!("{}.wav", track.id));
        crate::wav::write_wav_i16(&wav_path, AUDIO_SAMPLE_RATE, &track_pcm).expect("write wav");
        let meta = json!({
            "id": track.id,
            "duration_sec": duration_sec,
            "times": times,
            "peaks": peaks,
            "decisions": decisions,
        });
        let meta_path = out_dir.join(format!("{}.meta.json", track.id));
        std::fs::write(
            &meta_path,
            serde_json::to_string_pretty(&meta).expect("serialize meta"),
        )
        .expect("write meta json");
        println!(
            "  -> wrote {} ({:.2}s) + {}",
            wav_path.display(),
            duration_sec,
            meta_path.display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn render_demo_uses_shared_accel_config_and_honors_overrides() {
        // 1. No --plugin-dir -> CpuOnly + Sustained default
        let c_cpu = parse_render_demo_accel_config(&svec("--qtts m.qtts")).unwrap();
        assert_eq!(c_cpu.policy, AccelPolicy::CpuOnly);
        assert_eq!(c_cpu.initial_perf_hint, PerfHint::Sustained);
        assert!(c_cpu.plugin_dir.is_none());

        // 2. --plugin-dir without explicit policy/perf -> FullAccel + Sustained default
        let c_npu = parse_render_demo_accel_config(&svec("--plugin-dir /p")).unwrap();
        assert_eq!(c_npu.policy, AccelPolicy::FullAccel);
        assert_eq!(c_npu.initial_perf_hint, PerfHint::Sustained);
        assert_eq!(c_npu.plugin_dir.as_deref(), Some(Path::new("/p")));

        // 3. Explicit --accel-policy cpu overrides default even when --plugin-dir is present
        let c_force_cpu =
            parse_render_demo_accel_config(&svec("--plugin-dir /p --accel-policy cpu")).unwrap();
        assert_eq!(c_force_cpu.policy, AccelPolicy::CpuOnly);
        assert_eq!(c_force_cpu.plugin_dir.as_deref(), Some(Path::new("/p")));

        // 4. Explicit --accel-policy, --graph-dir, and --accel-perf honored
        let c_custom = parse_render_demo_accel_config(&svec(
            "--plugin-dir /p --graph-dir /g --accel-policy hybrid-b4 --accel-perf balanced",
        ))
        .unwrap();
        assert_eq!(
            c_custom.policy,
            AccelPolicy::Hybrid {
                prefer_batch4: true,
                offload_encoder: true,
            }
        );
        assert_eq!(c_custom.graph_dir.as_deref(), Some(Path::new("/g")));
        assert_eq!(c_custom.initial_perf_hint, PerfHint::Balanced);

        // 5. Invalid/contradictory flags rejected
        assert!(parse_render_demo_accel_config(&svec("--accel-policy full --no-htp-lm")).is_err());
        assert!(parse_render_demo_accel_config(&svec("--accel-policy invalid")).is_err());
    }

    fn write_retired_voxcpm15_qtts(model_arch: &str) -> PathBuf {
        use std::io::Write;
        use voice_runtime::package::crc32_ieee;

        let meta_json = format!(
            r#"{{
                "model_arch": "{model_arch}",
                "model_id": "openbmb/VoxCPM1.5",
                "preset": "voxcpm-1.5",
                "sample_rate": 44100,
                "frame_rate_hz": 6.25,
                "num_codebooks": 0,
                "model_config": {{ "architecture": "voxcpm" }}
            }}"#
        );
        let meta = meta_json.as_bytes();
        let name = "base_lm.embed_tokens.weight";
        let shape = [32u64, 16, 0, 0];
        let vals = vec![0.0f32; 32 * 16];
        let align64 = |n: usize| (n + 63) & !63;
        let meta_off = 128usize;
        let index_off = align64(meta_off + meta.len());
        let mut index = Vec::new();
        index.extend_from_slice(&(name.len() as u32).to_le_bytes());
        index.extend_from_slice(name.as_bytes());
        let data_base = align64(index_off + index.len() + 56);
        index.extend_from_slice(&0u16.to_le_bytes()); // module
        index.extend_from_slice(&0u16.to_le_bytes()); // dtype F32
        index.extend_from_slice(&0u16.to_le_bytes()); // group_size
        index.extend_from_slice(&2u16.to_le_bytes()); // ndim
        for d in shape {
            index.extend_from_slice(&d.to_le_bytes());
        }
        index.extend_from_slice(&(data_base as u64).to_le_bytes());
        index.extend_from_slice(&((vals.len() * 4) as u64).to_le_bytes());
        let total_len = data_base + align64(vals.len() * 4);
        let mut buf = vec![0u8; total_len];
        buf[0..8].copy_from_slice(b"QTTS0001");
        buf[8..12].copy_from_slice(&1u32.to_le_bytes());
        buf[32..40].copy_from_slice(&(meta_off as u64).to_le_bytes());
        buf[40..48].copy_from_slice(&(meta.len() as u64).to_le_bytes());
        buf[80..88].copy_from_slice(&(index_off as u64).to_le_bytes());
        buf[88..96].copy_from_slice(&(index.len() as u64).to_le_bytes());
        buf[96..100].copy_from_slice(&1u32.to_le_bytes());
        let header_crc = crc32_ieee(&buf[0..100]);
        buf[100..104].copy_from_slice(&header_crc.to_le_bytes());
        buf[meta_off..meta_off + meta.len()].copy_from_slice(meta);
        buf[index_off..index_off + index.len()].copy_from_slice(&index);
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "bellbird_render_demo_retired_{}_{}.qtts",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&buf).unwrap();
        path
    }

    #[test]
    fn render_demo_native_and_pipeline_reject_retired_voxcpm15_without_panic() {
        let work_dir = std::env::temp_dir().join(format!(
            "bellbird_render_demo_repack_{}",
            std::process::id()
        ));
        let repack_str = work_dir.to_string_lossy().into_owned();
        let cpu_accel = AccelOffloadConfig {
            policy: AccelPolicy::CpuOnly,
            plugin_dir: None,
            graph_dir: None,
            initial_perf_hint: PerfHint::Sustained,
        };
        let load_cfg = ModelLoadConfig {
            vocoder_precision: Some(VocoderPrecision::Auto),
            accel: cpu_accel.clone(),
        };

        for arch in ["voxcpm15", "voxcpm1.5", "voxcpm-1.5"] {
            let qtts_path = write_retired_voxcpm15_qtts(arch);
            let qtts_str = qtts_path.to_string_lossy().into_owned();

            let native_err = match run_native_48k(
                &qtts_str,
                &repack_str,
                cpu_accel.clone(),
                &[],
                &work_dir,
            ) {
                Ok(()) => panic!("expected native 48k to reject retired {arch}"),
                Err(e) => e,
            };
            assert!(
                native_err.contains("VoxCPM 1.5 is retired"),
                "unexpected native error for {arch}: {native_err}"
            );

            let pipe_err = match load_demo_pipeline(
                &qtts_str,
                &work_dir,
                DeviceProfile::probe(),
                &load_cfg,
            ) {
                Ok(_) => panic!("expected default pipeline to reject retired {arch}"),
                Err(e) => e,
            };
            assert!(
                pipe_err.contains("VoxCPM 1.5 is retired"),
                "unexpected pipeline error for {arch}: {pipe_err}"
            );

            let _ = std::fs::remove_file(&qtts_path);
        }

        let _ = std::fs::remove_dir_all(&work_dir);
    }
}
