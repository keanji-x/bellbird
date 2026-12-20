//! Directed audiobook demo renderer (`voice-cli render-demo`).
//!
//! Exercises the exact production VoxCPM2 2.0B (Full-NPU / KleidiAI) + System 1 Q8
//! Prosody Director pipeline to synthesize synchronized multi-line listening demos,
//! outputting 24 kHz WAV audio plus ground-truth per-line timestamps, waveform peaks,
//! and actual `ProsodyDecision` logs for `site/player.js`.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{json, Value};
use voice_contract::{
    CancelToken, ModelSource, ProsodyControlIntent, ProsodyDecision, ProsodyDecisionSource,
    ProsodyIntensity, ProsodyMode, ProsodyRequest, ProsodyResolver, SynthesisRequest, ThermalLevel,
    AUDIO_BYTES_PER_SAMPLE, AUDIO_SAMPLE_RATE,
};
use voice_engine::prosody as svc_prosody;
use voice_hal::{ClusterRole, ClusterThreadPool, DeviceProfile};
use voice_models::voxcpm15::accel::resolve_voxcpm_accel_bundle;
use voice_models::voxcpm15::{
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

struct RecordingResolver {
    inner: Arc<dyn ProsodyResolver>,
    last: Arc<Mutex<Option<ProsodyDecision>>>,
}

impl ProsodyResolver for RecordingResolver {
    fn resolve(&self, req: &ProsodyRequest<'_>) -> Option<ProsodyDecision> {
        let dec = self.inner.resolve(req);
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = dec.clone();
        dec
    }

    fn prefetch(&self, req: &ProsodyRequest<'_>) {
        self.inner.prefetch(req);
    }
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

fn write_wav_i16(path: &Path, pcm: &[i16], sample_rate: u32) -> std::io::Result<()> {
    let data_bytes = (pcm.len() * AUDIO_BYTES_PER_SAMPLE) as u32;
    let mut f = File::create(path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_bytes).to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&(sample_rate * 2).to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    let mut raw = Vec::with_capacity(pcm.len() * 2);
    for &s in pcm {
        raw.extend_from_slice(&s.to_le_bytes());
    }
    f.write_all(&raw)?;
    Ok(())
}

fn source_label(src: ProsodyDecisionSource) -> &'static str {
    match src {
        ProsodyDecisionSource::AutoModel => "model",
        ProsodyDecisionSource::Rules => "rule",
        ProsodyDecisionSource::Fallback => "fallback",
        ProsodyDecisionSource::ManualOverride => "manual",
    }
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

fn simplify_control_prompt(ctrl: Option<String>) -> Option<String> {
    let raw = ctrl?;
    let mapped = if raw.contains("轻柔") || raw.contains("温暖") {
        "温柔"
    } else if raw.contains("紧张") {
        "紧张"
    } else if raw.contains("愤怒") || raw.contains("激动") {
        "生气"
    } else if raw.contains("悲伤") || raw.contains("低沉") {
        "难过"
    } else if raw.contains("笑意") || raw.contains("愉快") {
        "愉快"
    } else {
        return Some(raw);
    };
    Some(mapped.to_string())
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
    prosody_qtts: Option<String>,
    intensity: ProsodyIntensity,
    simple_controls: bool,
    tracks: &[TrackSpec],
    out_dir: &Path,
) {
    let profile = DeviceProfile::probe();
    let t0 = Instant::now();
    let container = QttsContainer::open(&ModelSource::FilePath(qtts_path.to_string()))
        .expect("open qtts");
    let repack = container
        .open_or_build_repack_cache(Path::new(repack_dir), profile.isa_tier)
        .expect("repack");
    let shared = VoxCpmSharedCache::from_qtts(&container).expect("shared cache");
    let dims = VoxCpm15Dims::from_qtts(&container).expect("dims");
    let perf_hint = accel_cfg.initial_perf_hint;
    let bundle = resolve_voxcpm_accel_bundle(
        &profile,
        Path::new(repack_dir),
        container.model_fingerprint,
        true,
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
    .expect("load VoxCpm15Engine");
    let sr = eng.dims.sample_rate;
    println!(
        "[render-demo 48k] loaded VoxCPM2 in {:.1}ms | sr={}Hz | profile={:?}",
        t0.elapsed().as_secs_f64() * 1000.0,
        sr,
        eng.execution_profile()
    );

    let resolver: Option<Arc<dyn ProsodyResolver>> = if let Some(pq) = prosody_qtts {
        let mgr = svc_prosody::global_prosody();
        mgr.set_config(ProsodyMode::AutoModel, intensity);
        let t_p = Instant::now();
        mgr.load_from_source(
            ModelSource::FilePath(pq.clone()),
            Some(pq.clone()),
            profile.clone(),
        )
        .expect("load prosody director");
        println!(
            "[render-demo 48k] loaded Prosody Director ({pq}) in {:.1}ms | intensity={intensity:?}",
            t_p.elapsed().as_secs_f64() * 1000.0
        );
        Some(svc_prosody::service_resolver())
    } else {
        None
    };

    let ar_pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(1));

    for (t_idx, track) in tracks.iter().enumerate() {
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
        let stream_id = 1000 + t_idx as u64;
        const BASELINE_RMS_DB: f32 = -21.0;

        // Pre-resolve prosody decisions so transition pauses before emotional shifts feel organic.
        let mut resolved_lines: Vec<(Option<String>, u32, f32, &'static str)> =
            Vec::with_capacity(track.lines.len());
        for (j, line) in track.lines.iter().enumerate() {
            let manual_ctrl = track.line_controls.get(j).and_then(|c| c.clone());
            let item = if let Some(ref res) = resolver {
                let req = ProsodyRequest {
                    raw_text: line,
                    spoken_text: line,
                    stream_id,
                    sentence_index: j,
                    thermal: ThermalLevel::None,
                    cancel: &CancelToken::new(),
                    timeout_ms: 1500,
                };
                match res.resolve(&req) {
                    Some(d) => (
                        if simple_controls {
                            simplify_control_prompt(d.control_prompt)
                        } else {
                            d.control_prompt
                        },
                        d.pause_after_ms.clamp(320, 560),
                        d.gain_db,
                        source_label(d.source),
                    ),
                    None => (manual_ctrl, 360, 0.0, "fallback"),
                }
            } else {
                (manual_ctrl, 360, 0.0, "manual")
            };
            resolved_lines.push(item);
        }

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
        write_wav_i16(&wav_path, &track_i16, sr).expect("write 48k wav");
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

    svc_prosody::global_prosody().unload();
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
    let prosody_qtts = flag_str(args, "--prosody-qtts");
    let native_48k = args.iter().any(|a| a == "--native-48k");
    let simple_controls = args.iter().any(|a| a == "--simple-controls");
    let intensity = match flag_str(args, "--prosody-intensity")
        .unwrap_or_else(|| "dramatic".to_string())
        .as_str()
    {
        "subtle" => ProsodyIntensity::Subtle,
        "standard" => ProsodyIntensity::Standard,
        _ => ProsodyIntensity::Dramatic,
    };

    std::fs::create_dir_all(&out_dir).expect("create out_dir");
    let tracks = parse_tracks_manifest(
        &std::fs::read_to_string(&manifest_path).expect("read manifest json"),
    );

    if native_48k {
        run_native_48k(
            &qtts_path,
            &repack_dir,
            accel_cfg,
            prosody_qtts,
            intensity,
            simple_controls,
            &tracks,
            &out_dir,
        );
        return;
    }

    let profile = DeviceProfile::probe();
    let load_cfg = ModelLoadConfig {
        vocoder_precision: Some(VocoderPrecision::Auto),
        accel: accel_cfg,
    };

    let t0 = Instant::now();
    let pipeline = VoxCpm15Pipeline::load_with_config(
        &ModelSource::FilePath(qtts_path.clone()),
        Path::new(&repack_dir),
        profile.clone(),
        &load_cfg,
    )
    .expect("load VoxCpm15Pipeline");
    println!(
        "[render-demo] loaded VoxCPM2 in {:.1}ms | htp_active={}",
        t0.elapsed().as_secs_f64() * 1000.0,
        pipeline.is_htp_active()
    );

    let last_decision = Arc::new(Mutex::new(None::<ProsodyDecision>));
    let resolver: Option<Arc<dyn ProsodyResolver>> = if let Some(pq) = prosody_qtts {
        let mgr = svc_prosody::global_prosody();
        mgr.set_config(ProsodyMode::AutoModel, intensity);
        let t_p = Instant::now();
        mgr.load_from_source(
            ModelSource::FilePath(pq.clone()),
            Some(pq.clone()),
            profile.clone(),
        )
        .expect("load prosody director");
        println!(
            "[render-demo] loaded Prosody Director ({pq}) in {:.1}ms | intensity={intensity:?}",
            t_p.elapsed().as_secs_f64() * 1000.0
        );
        Some(Arc::new(RecordingResolver {
            inner: svc_prosody::service_resolver(),
            last: Arc::clone(&last_decision),
        }))
    } else {
        None
    };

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
                    None,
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
            *last_decision.lock().unwrap_or_else(|e| e.into_inner()) = None;
            let start_sec = track_pcm.len() as f64 / AUDIO_SAMPLE_RATE as f64;
            times.push((start_sec * 100.0).round() / 100.0);

            let t_l = Instant::now();
            let manual_ctrl = track.line_controls.get(j).and_then(|c| c.clone());
            let intent = if resolver.is_some() {
                ProsodyControlIntent::FollowSettings {
                    fallback_control: None,
                }
            } else {
                ProsodyControlIntent::ManualOverride(manual_ctrl.clone())
            };
            let stream = pipeline
                .synthesize_stream_with_intent(
                    SynthesisRequest {
                        text: line.clone(),
                        voice_id: voice_id.clone(),
                        speech_rate: rate,
                    },
                    intent,
                    resolver.clone(),
                    CancelToken::new(),
                    ThermalLevel::None,
                )
                .expect("synthesize line");
            let raw = collect_stream_pcm_i16(stream);
            let trimmed = trim_edge_silence(&raw, 1440); // 60ms natural breath padding
            track_pcm.extend_from_slice(trimmed);

            let dec = last_decision
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let (ctrl, pause_ms, gain_db, src) = match dec {
                Some(d) => (
                    d.control_prompt,
                    d.pause_after_ms.clamp(180, 440),
                    d.gain_db,
                    source_label(d.source),
                ),
                None => (manual_ctrl, 280, 0.0, "manual"),
            };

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
        write_wav_i16(&wav_path, &track_pcm, AUDIO_SAMPLE_RATE).expect("write wav");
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

    svc_prosody::global_prosody().unload();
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
                offload_locenc: true,
            }
        );
        assert_eq!(c_custom.graph_dir.as_deref(), Some(Path::new("/g")));
        assert_eq!(c_custom.initial_perf_hint, PerfHint::Balanced);

        // 5. Invalid/contradictory flags rejected
        assert!(parse_render_demo_accel_config(&svec("--accel-policy full --no-htp-lm")).is_err());
        assert!(parse_render_demo_accel_config(&svec("--accel-policy invalid")).is_err());
    }
}
