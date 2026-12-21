//! `voice-cli bench-vox2-batch` subcommand: multi-sentence VoxCPM2 batch / Full-Accel benchmark.

use std::path::PathBuf;
use std::time::Instant;

use voice_contract::{CancelToken, ModelSource};
use voice_hal::{ClusterRole, ClusterThreadPool, DeviceProfile};
use voice_models::text_frontend::split_sentences;
use voice_runtime::accel::{AccelOffloadConfig, AccelPolicy, PerfHint};
use voice_runtime::package::{ModelArch, QttsContainer};
use voice_runtime::VocoderPrecision;
use voice_voxcpm::accel::resolve_voxcpm_htp_bundle;
use voice_voxcpm::{VoxCpm15Dims, VoxCpm15Engine, VoxCpmGenerateConfig, VoxCpmSharedCache};

use crate::sys_metrics::read_peak_rss_mb;
use crate::wav::{compute_pcm_quality, write_wav_pcm16_mono};
use crate::{
    has_flag, parse_accel_offload_config, parse_optional_usize_flag, parse_string_flag,
    parse_usize_flag, parse_vocoder_precision_flag, print_profile,
};

const DEFAULT_VOX2_BATCH_SENTENCES: &[&str] = &[
    "夜色如墨，晚风穿过青石长街，檐下的灯笼在细雨里轻轻摇晃。",
    "他停下脚步，抬头望向黑沉沉的飞檐，心里忽然升起一丝淡淡的不安。",
    "片刻之后，一阵急促的马蹄声从巷口传来，瞬间打破了整条古街的寂静。",
    "木门吱呀一声被推开，微弱的烛光映出一张苍白却格外沉静的脸庞。",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Vox2BatchExecPlan {
    requested_batch: usize,
    effective_batch: usize,
    offloads_lm: bool,
    use_single_sentence_loop: bool,
}

fn parse_vox2_batch_config(args: &[String]) -> Result<(usize, AccelOffloadConfig), String> {
    let requested_batch = parse_usize_flag(args, "--batch-size", 4).clamp(1, 4);
    let default_batch_policy = AccelPolicy::Hybrid {
        prefer_batch4: requested_batch > 1,
        offload_encoder: true,
    };
    let accel_cfg = parse_accel_offload_config(
        args,
        default_batch_policy,
        PerfHint::Sustained,
        Some(requested_batch > 1),
    )?;
    if requested_batch > 1 && matches!(accel_cfg.policy, AccelPolicy::FullAccel) {
        return Err(format!(
            "Conflicting flags: --batch-size {requested_batch} cannot be combined with Full-Accel LM (--htp-lm / --accel-policy full). \
             Use --accel-policy auto to detect Full-Accel B4 capability, --accel-policy hybrid-b4 for Hybrid, or --batch-size 1 for explicit Full-Accel B=1."
        ));
    }
    Ok((requested_batch, accel_cfg))
}

fn plan_vox2_batch_execution(
    requested_batch: usize,
    exec_profile: voice_runtime::accel::ExecutionProfile,
    lock_voice: bool,
    has_loc_dit_b4: bool,
    has_loc_enc_b4: bool,
) -> Vox2BatchExecPlan {
    let offloads_lm = exec_profile.offloads_lm();
    let use_single_sentence_loop = if requested_batch == 1 {
        offloads_lm || lock_voice
    } else {
        offloads_lm && !(has_loc_dit_b4 && has_loc_enc_b4)
    };
    let effective_batch = if use_single_sentence_loop {
        1
    } else {
        requested_batch
    };
    Vox2BatchExecPlan {
        requested_batch,
        effective_batch,
        offloads_lm,
        use_single_sentence_loop,
    }
}

fn format_vox2_power_loop_header(
    rounds: usize,
    pace_rate: f64,
    plan: Vox2BatchExecPlan,
) -> String {
    format!(
        "=== Steady-State Power Loop Summary (rounds={}, pace={:.2}x, requested_batch={}, effective_batch={}, htp_lm={}) ===",
        rounds,
        pace_rate,
        plan.requested_batch,
        plan.effective_batch,
        plan.offloads_lm,
    )
}

fn format_vox2_benchmark_header(
    model_label: &str,
    backend_name: &str,
    isa_tier: voice_hal::IsaTier,
    plan: Vox2BatchExecPlan,
    execution_profile: &str,
    accel_perf: PerfHint,
) -> String {
    format!(
        "{model_label} Multi-Sentence Batch Benchmark [backend={backend_name} isa={isa_tier:?} requested_batch={} effective_batch={} execution_profile={execution_profile} htp_lm={} accel_perf={accel_perf}]",
        plan.requested_batch,
        plan.effective_batch,
        plan.offloads_lm,
    )
}

pub(crate) fn run_bench_vox2_batch(args: &[String]) {
    let qtts_path = parse_string_flag(args, "--qtts").unwrap_or_else(|| {
        eprintln!("Missing required --qtts <voxcpm2.qtts>");
        std::process::exit(2);
    });
    let repack_dir = parse_string_flag(args, "--repack-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/qtts_repack"));
    let (requested_batch, accel_cfg) = parse_vox2_batch_config(args).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    let htp_perf = accel_cfg.initial_perf_hint;
    let vocoder_precision = parse_vocoder_precision_flag(args);
    let timesteps = parse_usize_flag(args, "--timesteps", 6);
    let cfg_value = parse_string_flag(args, "--cfg")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(2.0);
    let temperature = parse_string_flag(args, "--temperature")
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(1.0);
    let max_patches = parse_usize_flag(args, "--max-patches", 2000);
    let ar_threads_override = parse_optional_usize_flag(args, "--threads");
    let voc_threads_override = parse_optional_usize_flag(args, "--vocoder-threads");
    let seed = parse_string_flag(args, "--seed")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(42);
    let rounds = parse_usize_flag(args, "--rounds", 1).max(1);
    let pace_rate = parse_string_flag(args, "--pace-rate")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let lock_voice = has_flag(args, "--lock-voice");
    let use_kv_prefix_cache = !has_flag(args, "--no-kv-prefix-cache");
    let use_legado_corpus = has_flag(args, "--legado");
    let out_wav = parse_string_flag(args, "--out").map(PathBuf::from);
    let sentences: Vec<String> = match parse_string_flag(args, "--text") {
        Some(t) => split_sentences(&t),
        None if use_legado_corpus => vec![
            "推开木门，微凉的夜风迎面吹了进来。".to_string(),
            "他低头看了眼掌心的铜钥匙，没有说话。".to_string(),
            "走廊尽头的油灯轻轻晃动，影子拉得很长。".to_string(),
            "远处钟楼敲响了三下，街道彻底安静下来。".to_string(),
            "她把旧信折叠好，轻轻放进外套内侧口袋。".to_string(),
            "明天清晨的第一班火车，绝不能再错过了。".to_string(),
        ],
        None => DEFAULT_VOX2_BATCH_SENTENCES
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
    };

    let profile = DeviceProfile::probe();
    print_profile(&profile);

    let t_open = Instant::now();
    let container =
        QttsContainer::open(&ModelSource::FilePath(qtts_path.clone())).expect("open .qtts");
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    if container.arch() != ModelArch::VoxCpm15 {
        eprintln!(
            "bench-vox2-batch requires a VoxCPM .qtts model, got {:?}",
            container.arch()
        );
        std::process::exit(2);
    }

    let t_repack = Instant::now();
    let repack = container
        .open_or_build_repack_cache(&repack_dir, profile.isa_tier)
        .expect("open/build repack cache");
    let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;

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
        max_len: max_patches,
        inference_timesteps: timesteps,
        cfg_value,
        temperature,
        retry_badcase: false,
        seed,
        perf_hint: htp_perf,
        use_ref_audio_prefix_cache: use_kv_prefix_cache,
        ..Default::default()
    };

    let mut locked_prompt: Option<voice_voxcpm::VoxCpmVoicePrompt> = None;

    let native_sr = vox.dims.sample_rate;
    let mut last_pcm = Vec::new();
    let mut last_stats = voice_voxcpm::VoxCpmBatchStats::default();
    let mut total_active_ms = 0.0f64;
    let mut total_sleep_ms = 0.0f64;
    let mut total_audio_sec = 0.0f64;
    let mut total_prefill_ms = 0.0f64;
    let mut total_lm_ms = 0.0f64;
    let mut total_locdit_ms = 0.0f64;
    let mut total_locenc_ms = 0.0f64;
    let mut total_vae_ms = 0.0f64;
    let t_session = Instant::now();

    let exec_plan = plan_vox2_batch_execution(
        requested_batch,
        vox.execution_profile(),
        lock_voice,
        vox.has_loc_dit_b4(),
        vox.has_loc_enc_b4(),
    );
    if exec_plan.requested_batch != exec_plan.effective_batch {
        eprintln!(
            "  [bench-vox2-batch] note: policy `{}` resolved to `{}` (offloads_lm={}); running effective_batch={} (requested_batch={})",
            accel_cfg.policy,
            vox.execution_profile(),
            exec_plan.offloads_lm,
            exec_plan.effective_batch,
            exec_plan.requested_batch,
        );
    }

    for round_idx in 0..rounds {
        let t_round = Instant::now();
        let (pcm_f32, stats) = if exec_plan.use_single_sentence_loop {
            let mut all_pcm = Vec::new();
            let mut st = voice_voxcpm::VoxCpmBatchStats {
                sentences: sentences.len(),
                batch_size: 1,
                execution_profile: vox.execution_profile().to_string(),
                loc_dit_backend: vox.loc_dit_backend_name().to_string(),
                loc_enc_backend: vox.loc_enc_backend_name().to_string(),
                cpu_loc_dit_loaded: vox.has_cpu_loc_dit(),
                cpu_loc_enc_loaded: vox.has_cpu_loc_enc(),
                ..Default::default()
            };
            let mut per_sentence_prefill_ms = Vec::with_capacity(sentences.len());
            for (s_idx, s) in sentences.iter().enumerate() {
                let mut scfg = vox_cfg.clone();
                scfg.text = s.clone();
                scfg.seed = seed.wrapping_add(s_idx as u64);
                scfg.prompt = locked_prompt.clone();
                let out = vox
                    .synthesize_native_44k_with_patches(
                        &profile,
                        &scfg,
                        ar_threads_override,
                        voc_threads_override,
                        &CancelToken::new(),
                    )
                    .expect("VoxCPM Full-NPU B=1 synthesis failed");
                let (spcm, spatches, sstats) = (out.pcm, out.patches, out.stats);
                if lock_voice
                    && locked_prompt.is_none()
                    && sstats.stopped_by_head
                    && spatches.len() >= 6
                {
                    let keep_n = spatches
                        .len()
                        .min(voice_voxcpm::VOXCPM2_REF_PREFIX_MAX_PATCHES);
                    let ref_patches = spatches[..keep_n].to_vec();
                    let ar_pool = ClusterThreadPool::for_role(
                        &profile,
                        ClusterRole::PerfSteady,
                        ar_threads_override.or(Some(4)),
                    );
                    let cached_embeds = vox
                        .preencode_prompt_patches(
                            &ar_pool,
                            &ref_patches,
                            htp_perf,
                            &CancelToken::new(),
                        )
                        .ok();
                    locked_prompt = Some(voice_voxcpm::VoxCpmVoicePrompt::new(
                        s.clone(),
                        ref_patches,
                        cached_embeds,
                    ));
                }
                per_sentence_prefill_ms.push(sstats.prefill_ms);
                st.per_sentence_patches.push(sstats.patches_generated);
                st.total_patches += sstats.patches_generated;
                st.prefill_ms += sstats.prefill_ms;
                st.lm_ms += sstats.lm_ms;
                st.locdit_ms += sstats.locdit_ms;
                st.locenc_ms += sstats.locenc_ms;
                st.vae_ms += sstats.vae_ms;
                if s_idx == 0 {
                    st.ttfa_ms = sstats.ttfa_ms;
                }
                all_pcm.extend_from_slice(&spcm);
            }
            if round_idx == 0 || rounds == 1 {
                println!(
                    "  [prefill_per_sentence_ms] {:?} (lock_voice={} kv_prefix_cache={})",
                    per_sentence_prefill_ms
                        .iter()
                        .map(|v| format!("{v:.1}"))
                        .collect::<Vec<_>>(),
                    lock_voice,
                    use_kv_prefix_cache,
                );
            }
            st.wall_ms = t_round.elapsed().as_secs_f64() * 1000.0;
            st.audio_sec = all_pcm.len() as f64 / native_sr as f64;
            st.rtf = if st.audio_sec > 0.0 {
                (st.wall_ms / 1000.0) / st.audio_sec
            } else {
                0.0
            };
            st.peak_rss_mb = read_peak_rss_mb();
            (all_pcm, st)
        } else {
            vox.synthesize_sentences_batch(
                &sentences,
                exec_plan.effective_batch,
                &vox_cfg,
                &profile,
                ar_threads_override,
                voc_threads_override,
                &CancelToken::new(),
            )
            .expect("VoxCPM batch synthesis failed")
        };

        let round_active_ms = t_round.elapsed().as_secs_f64() * 1000.0;
        let mut round_sleep_ms = 0.0f64;
        if pace_rate > 0.0 && round_idx + 1 < rounds {
            let target_ms = (stats.audio_sec / pace_rate) * 1000.0;
            if target_ms > round_active_ms {
                round_sleep_ms = target_ms - round_active_ms;
                std::thread::sleep(std::time::Duration::from_secs_f64(round_sleep_ms / 1000.0));
            }
        }
        total_active_ms += round_active_ms;
        total_sleep_ms += round_sleep_ms;
        total_audio_sec += stats.audio_sec;
        total_prefill_ms += stats.prefill_ms;
        total_lm_ms += stats.lm_ms;
        total_locdit_ms += stats.locdit_ms;
        total_locenc_ms += stats.locenc_ms;
        total_vae_ms += stats.vae_ms;
        if rounds > 1 {
            println!(
                "  [round {:02}/{}] requested_batch={} effective_batch={} htp_lm={} | audio={:.2}s | active={:.2}s | sleep={:.2}s | rtf={:.4} | lm={:.0}ms dit={:.0}ms enc={:.0}ms pre={:.0}ms",
                round_idx + 1,
                rounds,
                exec_plan.requested_batch,
                stats.batch_size,
                exec_plan.offloads_lm,
                stats.audio_sec,
                round_active_ms / 1000.0,
                round_sleep_ms / 1000.0,
                stats.rtf,
                stats.lm_ms,
                stats.locdit_ms,
                stats.locenc_ms,
                stats.prefill_ms,
            );
        }
        last_pcm = pcm_f32;
        last_stats = stats;
    }
    let session_wall_sec = t_session.elapsed().as_secs_f64();
    let (pcm_f32, stats) = (last_pcm, last_stats);
    if rounds > 1 {
        let duty_pct = if session_wall_sec > 0.0 {
            (total_active_ms / 1000.0) / session_wall_sec * 100.0
        } else {
            0.0
        };
        let power_hdr = format_vox2_power_loop_header(rounds, pace_rate, exec_plan);
        println!(
            "\n{power_hdr}\n  \
             session_wall={:.2}s | active={:.2}s ({:.1}% duty) | sleep={:.2}s | total_audio={:.2}s | avg_rtf={:.4}\n  \
             sum_ms: prefill={:.0} lm={:.0} locdit={:.0} locenc={:.0} vae={:.0} | peak_rss={:.1} MB",
            session_wall_sec,
            total_active_ms / 1000.0,
            duty_pct,
            total_sleep_ms / 1000.0,
            total_audio_sec,
            (total_active_ms / 1000.0) / total_audio_sec.max(1e-6),
            total_prefill_ms,
            total_lm_ms,
            total_locdit_ms,
            total_locenc_ms,
            total_vae_ms,
            read_peak_rss_mb(),
        );
    }

    let (rms_db, peak, non_finite) = compute_pcm_quality(&pcm_f32);
    if let Some(wav_path) = out_wav.as_ref() {
        write_wav_pcm16_mono(wav_path, native_sr, &pcm_f32).expect("write WAV file");
    }

    let model_label = if vox.dims.is_v2 {
        "VoxCPM2"
    } else {
        "VoxCPM 1.5"
    };
    let bench_hdr = format_vox2_benchmark_header(
        model_label,
        vox.backend_name(),
        profile.isa_tier,
        exec_plan,
        &stats.execution_profile,
        htp_perf,
    );
    println!("\n{bench_hdr}");
    for (i, s) in sentences.iter().enumerate() {
        println!(
            "  [{:02}] patches={:3} text={:?}",
            i + 1,
            stats.per_sentence_patches.get(i).copied().unwrap_or(0),
            s,
        );
    }
    println!(
        "  loc_dit_backend={} (b4={}, cpu_loaded={}) | loc_enc_backend={} (b4={}, cpu_loaded={})\n  \
         sentences={} | total_patches={} | timesteps={} | cfg={:.2} | samples={} ({}Hz PCM16 mono) | non_finite={} | peak={:.4}\n  \
         open_ms={:.2} | repack_ms={:.2} (hit={}) | bind_ms={:.2} | ttfa_ms={:.2}\n  \
         prefill_ms={:.2} | lm_ms={:.2} | locdit_ms={:.2} | locenc_ms={:.2} | vae_ms={:.2}\n  \
         wall_ms={:.2} | audio_sec={:.3} | rtf={:.4} | peak_rss_mb={:.1} | rms_db={:.2}",
        stats.loc_dit_backend,
        stats.loc_dit_b4_active,
        stats.cpu_loc_dit_loaded,
        stats.loc_enc_backend,
        stats.loc_enc_b4_active,
        stats.cpu_loc_enc_loaded,
        stats.sentences,
        stats.total_patches,
        timesteps,
        cfg_value,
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
        stats.vae_ms,
        stats.wall_ms,
        stats.audio_sec,
        stats.rtf,
        stats.peak_rss_mb,
        rms_db,
    );
    if let Some(wav_path) = out_wav.as_ref() {
        println!("  Saved WAV -> {}", wav_path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_hal::IsaTier;
    use voice_runtime::accel::{AccelPolicy, AccelTarget, ExecutionProfile, PerfHint};

    fn svec(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn vox2_full_accel_batch_requires_both_b4_graphs() {
        let profile = ExecutionProfile::FullAccel(AccelTarget::from_tag("qnn:v79").unwrap());
        for (dit, enc, expected) in [(true, true, 4), (true, false, 1), (false, true, 1)] {
            let plan = plan_vox2_batch_execution(4, profile, false, dit, enc);
            assert_eq!(plan.effective_batch, expected);
            assert_eq!(plan.use_single_sentence_loop, expected == 1);
            assert!(plan.offloads_lm);
        }
    }

    #[test]
    fn vox2_batch_rejects_full_accel_conflicts_and_reports_effective_batch_truthfully() {
        // 1. Explicit B>1 (or default B=4) + Full-Accel LM MUST fail before model load
        for bad in [
            "--batch-size 4 --htp-lm",
            "--batch-size 2 --htp-lm",
            "--htp-lm",
            "--batch-size 4 --accel-policy full",
            "--batch-size 2 --accel-policy full-accel",
            "--accel-policy full",
        ] {
            let err = parse_vox2_batch_config(&svec(bad)).unwrap_err();
            assert!(
                err.contains("B=1")
                    && err.contains("hybrid-b4")
                    && err.contains("--accel-policy auto"),
                "unexpected error for `{bad}`: {err}"
            );
        }

        // 2. Valid combinations parse cleanly
        let (b1_full, c_b1_full) = parse_vox2_batch_config(&svec("--batch-size 1 --htp-lm")).unwrap();
        assert_eq!(b1_full, 1);
        assert_eq!(c_b1_full.policy, AccelPolicy::FullAccel);

        let (b1_full2, c_b1_full2) =
            parse_vox2_batch_config(&svec("--batch-size 1 --accel-policy full")).unwrap();
        assert_eq!(b1_full2, 1);
        assert_eq!(c_b1_full2.policy, AccelPolicy::FullAccel);

        let (b4_auto, c_b4_auto) =
            parse_vox2_batch_config(&svec("--batch-size 4 --accel-policy auto")).unwrap();
        assert_eq!(b4_auto, 4);
        assert_eq!(c_b4_auto.policy, AccelPolicy::Auto);

        let (b4_def, c_b4_def) = parse_vox2_batch_config(&svec("--batch-size 4")).unwrap();
        assert_eq!(b4_def, 4);
        assert_eq!(
            c_b4_def.policy,
            AccelPolicy::Hybrid {
                prefer_batch4: true,
                offload_encoder: true,
            }
        );

        // 3. Summary truth: Auto + requested_batch=4 resolving to FullAccel without B4 graphs executes B=1 and reports BOTH
        let target_v79 = AccelTarget::from_tag("qnn:v79").unwrap();
        let p_auto_full = plan_vox2_batch_execution(
            4,
            ExecutionProfile::FullAccel(target_v79),
            false,
            false,
            false,
        );
        assert_eq!(p_auto_full.requested_batch, 4);
        assert_eq!(p_auto_full.effective_batch, 1);
        assert!(p_auto_full.offloads_lm);
        assert!(p_auto_full.use_single_sentence_loop);
        let loop_hdr = format_vox2_power_loop_header(4, 1.5, p_auto_full);
        assert!(loop_hdr.contains("requested_batch=4"));
        assert!(loop_hdr.contains("effective_batch=1"));
        assert!(loop_hdr.contains("htp_lm=true"));
        let bench_hdr = format_vox2_benchmark_header(
            "VoxCPM2",
            "voxcpm2",
            IsaTier::ArmI8mm,
            p_auto_full,
            "full-accel:qnn:v79",
            PerfHint::Sustained,
        );
        assert!(bench_hdr.contains("requested_batch=4"));
        assert!(bench_hdr.contains("effective_batch=1"));
        assert!(bench_hdr.contains("htp_lm=true"));

        // 4. Summary truth: B=1 + FullAccel falling back to CpuOnly / HybridAccel MUST report htp_lm=false!
        let p_fallback_cpu =
            plan_vox2_batch_execution(1, ExecutionProfile::CpuOnly, true, false, false);
        assert_eq!(p_fallback_cpu.requested_batch, 1);
        assert_eq!(p_fallback_cpu.effective_batch, 1);
        assert!(!p_fallback_cpu.offloads_lm);
        assert!(p_fallback_cpu.use_single_sentence_loop);
        let fb_loop = format_vox2_power_loop_header(2, 1.0, p_fallback_cpu);
        assert!(fb_loop.contains("htp_lm=false"));
        let fb_bench = format_vox2_benchmark_header(
            "VoxCPM2",
            "voxcpm2",
            IsaTier::ArmI8mm,
            p_fallback_cpu,
            "cpu-only",
            PerfHint::Balanced,
        );
        assert!(fb_bench.contains("htp_lm=false"));

        // 5. Hybrid B4 executes B=4 and reports requested=4, effective=4, htp_lm=false
        let p_hyb4 = plan_vox2_batch_execution(
            4,
            ExecutionProfile::HybridAccel(target_v79),
            false,
            true,
            true,
        );
        assert_eq!(p_hyb4.requested_batch, 4);
        assert_eq!(p_hyb4.effective_batch, 4);
        assert!(!p_hyb4.offloads_lm);
        assert!(!p_hyb4.use_single_sentence_loop);
    }
}
