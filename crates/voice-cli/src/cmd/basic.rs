//! Lightweight diagnostic subcommands: `smoke`, `inspect-qtts`, and `probe-device`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use voice_contract::{
    CancelToken, ModelSource, SynthesisRequest, ThermalLevel, AUDIO_BYTES_PER_SAMPLE,
    AUDIO_SAMPLE_RATE,
};
use voice_engine::TtsRegistration;
use voice_hal::DeviceProfile;
use voice_models::mock::MockModelFactory;
use voice_runtime::package::QttsContainer;
use voice_runtime::{EngineRuntime, ModelLoadConfig};

use crate::print_profile;

pub(crate) fn run_smoke() {
    let profile = DeviceProfile::probe();
    let rt = EngineRuntime::new(profile.clone());
    let entry = TtsRegistration::new(MockModelFactory);
    rt.register_factory(Arc::clone(entry.factory()));
    let handle = rt
        .load_with_arch(
            "mock",
            &ModelSource::FilePath("mock.qtts".into()),
            Path::new("/tmp/voice_cache"),
            ModelLoadConfig::default(),
        )
        .expect("load mock pipeline");
    let model = rt.get_model(handle).expect("get mock model");
    let pipeline = entry.pipeline(&model).expect("extract mock pipeline");

    print_profile(&profile);

    let voices = pipeline.list_voices();
    println!("Available voices ({}):", voices.len());
    for v in &voices {
        println!("  - {} [{}] {}", v.voice_id, v.language_tag, v.display_name);
    }

    let sample_text = &voices[0].preview_text;
    let t0 = Instant::now();
    let mut stream = pipeline
        .synthesize_stream(
            SynthesisRequest {
                text: sample_text.clone(),
                voice_id: voices[0].voice_id.clone(),
                speech_rate: 1.0,
            },
            CancelToken::new(),
            ThermalLevel::None,
        )
        .expect("open stream");

    let mut buf = vec![0u8; 9600];
    let mut total_bytes = 0usize;
    let mut ttfa_ms = None;
    while let Some(meta) = stream.read_pcm_into(&mut buf).expect("read pcm") {
        if ttfa_ms.is_none() {
            ttfa_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }
        total_bytes += meta.bytes_written as usize;
        if meta.is_final {
            break;
        }
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    let audio_s = (total_bytes / AUDIO_BYTES_PER_SAMPLE) as f64 / AUDIO_SAMPLE_RATE as f64;
    println!(
        "Synthesized {:.2}s audio ({} bytes) in {:.2}ms | TTFA={:.2}ms | RTF={:.4}",
        audio_s,
        total_bytes,
        elapsed_s * 1000.0,
        ttfa_ms.unwrap_or(0.0),
        elapsed_s / audio_s.max(1e-6)
    );
}

pub(crate) fn run_inspect_qtts(args: &[String]) {
    let Some(path) = args.first() else {
        eprintln!("Usage: voice-cli inspect-qtts <file.qtts> [--repack-dir <dir>]");
        std::process::exit(2);
    };
    let mut repack_dir: Option<PathBuf> = None;
    for i in 1..args.len() {
        if args[i] == "--repack-dir" {
            if let Some(d) = args.get(i + 1) {
                repack_dir = Some(PathBuf::from(d));
            }
        }
    }

    let t0 = Instant::now();
    let container = QttsContainer::open(&ModelSource::FilePath(path.clone())).expect("open qtts");
    let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let size_mib = container.file_size_bytes() as f64 / (1024.0 * 1024.0);
    let mut q4_cnt = 0usize;
    let mut q8_cnt = 0usize;
    let mut f16_cnt = 0usize;
    let mut f32_cnt = 0usize;
    for t in &container.tensors {
        match t.dtype {
            voice_hal::QuantDType::Q4_0G32 => q4_cnt += 1,
            voice_hal::QuantDType::Q8_0G32 => q8_cnt += 1,
            voice_hal::QuantDType::F16 => f16_cnt += 1,
            voice_hal::QuantDType::F32 => f32_cnt += 1,
            _ => {}
        }
    }
    println!(
        "Opened .qtts in {:.2}ms | arch={} model={} preset={} size={:.2} MiB sr={}Hz rate={:.2}Hz flags=0x{:x} tensors={} (Q4={} Q8={} F16={} F32={}) voices={} prefix_kv={}",
        open_ms,
        container.arch(),
        container.metadata.model_id,
        container.metadata.preset,
        size_mib,
        container.metadata.sample_rate,
        container.metadata.frame_rate_hz,
        container.flags,
        container.tensors.len(),
        q4_cnt,
        q8_cnt,
        f16_cnt,
        f32_cnt,
        container.metadata.voices.len(),
        container.prefix_kv.len(),
    );
    if !container.metadata.model_config.is_null() {
        println!(
            "  Embedded config.json: present ({} top-level keys)",
            container
                .metadata
                .model_config
                .as_object()
                .map(|m| m.len())
                .unwrap_or(0)
        );
    }
    if let Some(v) = &container.vocab {
        let pruned = (container.flags & voice_runtime::package::QTTS_FLAG_VOCAB_PRUNED) != 0;
        println!(
            "  {} Vocab: {} / {} tokens ({:.1}% kept), tokenizer_json={} bytes",
            if pruned { "Pruned" } else { "Full" },
            v.vocab_count,
            v.orig_vocab_size,
            (v.vocab_count as f64 / v.orig_vocab_size.max(1) as f64) * 100.0,
            v.tokenizer_json_len
        );
    }
    if let Some(dir) = repack_dir {
        let profile = DeviceProfile::probe();
        let t1 = Instant::now();
        let cache = container
            .open_or_build_repack_cache(&dir, profile.isa_tier)
            .expect("repack cache");
        println!(
            "  RepackCache [isa={:?} hit={} tensors={}]: {:.2}ms -> {}",
            cache.isa(),
            cache.was_cache_hit(),
            cache.tensor_count(),
            t1.elapsed().as_secs_f64() * 1000.0,
            cache.path().display()
        );
    }
}

pub(crate) fn run_probe_device(args: &[String]) {
    let mut emit_json = false;
    let mut emit_md = false;
    let mut run_bench = true;
    let mut bench_ms: u64 = 2000;
    let mut out_json: Option<PathBuf> = None;
    let mut out_md: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => emit_json = true,
            "--markdown" | "--md" => emit_md = true,
            "--skip-bench" => run_bench = false,
            "--bench-ms" => {
                i += 1;
                let raw = args.get(i).unwrap_or_else(|| {
                    eprintln!("probe-device: --bench-ms requires a value");
                    std::process::exit(2);
                });
                bench_ms = raw.parse::<u64>().unwrap_or_else(|_| {
                    eprintln!("probe-device: invalid --bench-ms value: {raw}");
                    std::process::exit(2);
                });
            }
            "--out-json" => {
                i += 1;
                let raw = args.get(i).unwrap_or_else(|| {
                    eprintln!("probe-device: --out-json requires a path");
                    std::process::exit(2);
                });
                out_json = Some(PathBuf::from(raw));
            }
            "--out-md" => {
                i += 1;
                let raw = args.get(i).unwrap_or_else(|| {
                    eprintln!("probe-device: --out-md requires a path");
                    std::process::exit(2);
                });
                out_md = Some(PathBuf::from(raw));
            }
            other => {
                eprintln!("probe-device: unknown flag: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let mut opts =
        voice_hal::probe_report::ProbeOptions::cli_default(env!("CARGO_PKG_VERSION"), run_bench);
    opts.bench_budget_ms = bench_ms;
    let report = voice_hal::probe_report::DeviceProbeReport::collect(&opts);
    let json = report.to_json();
    let md = report.to_markdown();

    if let Some(path) = out_json {
        if let Err(e) = std::fs::write(&path, &json) {
            eprintln!("probe-device: failed to write {}: {e}", path.display());
            std::process::exit(1);
        }
    }
    if let Some(path) = out_md {
        if let Err(e) = std::fs::write(&path, &md) {
            eprintln!("probe-device: failed to write {}: {e}", path.display());
            std::process::exit(1);
        }
    }

    if emit_json && !emit_md {
        print!("{json}");
    } else if emit_md && !emit_json {
        print!("{md}");
    } else if emit_json && emit_md {
        println!("{md}");
        println!("{json}");
    } else {
        print!("{md}");
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn probe_report_json_parses_cleanly_with_serde_json() {
        let opts = voice_hal::probe_report::ProbeOptions::cli_default("0.1.0", false);
        let report = voice_hal::probe_report::DeviceProbeReport::collect(&opts);
        let json = report.to_json();
        let parsed: serde_json::Value =
            serde_json::from_str(&json).expect("probe_report JSON must be valid JSON");
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["report_kind"], "bellbird-device-report");
        assert_eq!(parsed["collector"]["source"], "voice-cli");
        assert!(parsed["cpu"]["logical_cores"].as_u64().unwrap_or(0) >= 1);
        assert!(parsed["soc"]["registry_match"]["auth_policy"].is_string());
        assert!(parsed["qualcomm_fastrpc"]["dlopen_libcdsprpc_status"].is_string());
        assert!(parsed["nnapi"]["status"].is_string());
        assert!(parsed["vulkan_compute"]["status"].is_string());
    }
}
