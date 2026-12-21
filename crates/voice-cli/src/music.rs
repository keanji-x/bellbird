//! `voice-cli music` subcommand: drives music generation strictly through `voice-service`
//! (`voice_engine`), sharing the exact same runtime kernel as the Android app.

use std::path::PathBuf;
use std::time::Instant;

use voice_contract::{CancelToken, ModelSource};
use voice_engine::music::{
    parse_music_request_json, MusicRequestParams, MUSIC_CHANNELS, MUSIC_FRAME_BYTES,
    MUSIC_SAMPLE_RATE,
};
use voice_engine::ModelModality;
use voice_runtime::ModelLoadConfig;

use crate::wav::StreamingWavWriter;

pub(crate) const USAGE: &str = "voice-cli music --qtts <file.qtts> --out <out.wav> [--cache-dir <dir>] [--accel-dir <dir>] [--self-check | --request-json <json> | [--prompt <str>] [--lyrics <str>] [--bpm <f32>] [--key <str>] [--duration-secs <f32>] [--seed <u64>]]";

const DEFAULT_DURATION_SECS: f32 = 10.0;
const DEFAULT_SEED: u64 = 42;
/// Fixed 200 ms stereo PCM16 pull buffer so CLI music writing uses O(1) auxiliary memory.
const STREAM_CHUNK_BYTES: usize = (MUSIC_SAMPLE_RATE as usize / 5) * MUSIC_FRAME_BYTES;

#[derive(Debug, Clone)]
enum MusicRequestMode {
    SelfCheck,
    Params(Box<MusicRequestParams>),
}

#[derive(Debug, Clone)]
struct MusicCliArgs {
    qtts_path: PathBuf,
    out_wav: PathBuf,
    cache_dir: PathBuf,
    accel_dir: Option<PathBuf>,
    mode: MusicRequestMode,
}

struct EngineResetGuard;

impl Drop for EngineResetGuard {
    fn drop(&mut self) {
        let _ = voice_engine::reset_default_engine();
    }
}

fn take_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag: &str,
    allow_empty: bool,
) -> Result<&'a str, String> {
    let Some(val) = args.get(*idx + 1).map(String::as_str) else {
        return Err(format!("missing value for {flag}"));
    };
    if !allow_empty && val.trim().is_empty() {
        return Err(format!("{flag} requires a non-empty value"));
    }
    *idx += 2;
    Ok(val)
}

fn set_once<T>(slot: &mut Option<T>, value: T, flag: &str) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("duplicate {flag} flag"));
    }
    *slot = Some(value);
    Ok(())
}

fn parse_bpm_flag(raw: &str) -> Result<u16, String> {
    let val: f32 = raw
        .parse()
        .map_err(|_| format!("invalid --bpm `{raw}` (expected positive integer BPM)"))?;
    if !val.is_finite() || val < 1.0 || val > f32::from(u16::MAX) || val.fract() != 0.0 {
        return Err(format!(
            "invalid --bpm `{raw}` (expected finite integer in 1..={})",
            u16::MAX
        ));
    }
    Ok(val as u16)
}

fn parse_args(args: &[String]) -> Result<MusicCliArgs, String> {
    let mut qtts_path: Option<PathBuf> = None;
    let mut out_wav: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut accel_dir: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut lyrics: Option<String> = None;
    let mut bpm: Option<u16> = None;
    let mut key: Option<String> = None;
    let mut duration_secs: Option<f32> = None;
    let mut seed: Option<u64> = None;
    let mut request_json: Option<String> = None;
    let mut self_check = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--qtts" => {
                let v = take_value(args, &mut i, "--qtts", false)?;
                set_once(&mut qtts_path, PathBuf::from(v), "--qtts")?;
            }
            "--out" => {
                let v = take_value(args, &mut i, "--out", false)?;
                set_once(&mut out_wav, PathBuf::from(v), "--out")?;
            }
            "--cache-dir" => {
                let v = take_value(args, &mut i, "--cache-dir", false)?;
                set_once(&mut cache_dir, PathBuf::from(v), "--cache-dir")?;
            }
            "--accel-dir" => {
                let v = take_value(args, &mut i, "--accel-dir", false)?;
                set_once(&mut accel_dir, PathBuf::from(v), "--accel-dir")?;
            }
            "--prompt" => {
                let v = take_value(args, &mut i, "--prompt", false)?;
                set_once(&mut prompt, v.to_owned(), "--prompt")?;
            }
            "--lyrics" => {
                let v = take_value(args, &mut i, "--lyrics", true)?;
                set_once(&mut lyrics, v.to_owned(), "--lyrics")?;
            }
            "--bpm" => {
                let v = take_value(args, &mut i, "--bpm", false)?;
                set_once(&mut bpm, parse_bpm_flag(v)?, "--bpm")?;
            }
            "--key" => {
                let v = take_value(args, &mut i, "--key", false)?;
                set_once(&mut key, v.to_owned(), "--key")?;
            }
            "--duration-secs" => {
                let v = take_value(args, &mut i, "--duration-secs", false)?;
                let d: f32 = v
                    .parse()
                    .map_err(|_| format!("invalid --duration-secs `{v}`"))?;
                set_once(&mut duration_secs, d, "--duration-secs")?;
            }
            "--seed" => {
                let v = take_value(args, &mut i, "--seed", false)?;
                let s: u64 = v.parse().map_err(|_| format!("invalid --seed `{v}`"))?;
                set_once(&mut seed, s, "--seed")?;
            }
            "--request-json" => {
                let v = take_value(args, &mut i, "--request-json", false)?;
                set_once(&mut request_json, v.to_owned(), "--request-json")?;
            }
            "--self-check" => {
                if self_check {
                    return Err("duplicate --self-check flag".into());
                }
                self_check = true;
                i += 1;
            }
            other => return Err(format!("unexpected argument: {other}")),
        }
    }

    let qtts_path = qtts_path.ok_or("missing required --qtts <path>")?;
    let out_wav = out_wav.ok_or("missing required --out <out.wav>")?;
    let cache_dir = cache_dir.unwrap_or_else(|| std::env::temp_dir().join("bellbird_music_cache"));

    let has_field_flags = prompt.is_some()
        || lyrics.is_some()
        || bpm.is_some()
        || key.is_some()
        || duration_secs.is_some()
        || seed.is_some();

    if self_check && (request_json.is_some() || has_field_flags) {
        return Err(
            "cannot combine --self-check with --request-json or standalone request flags".into(),
        );
    }
    if request_json.is_some() && has_field_flags {
        return Err("cannot combine --request-json with standalone request flags".into());
    }

    let mode = if self_check {
        MusicRequestMode::SelfCheck
    } else if let Some(json) = request_json {
        let params = parse_music_request_json(&json).map_err(|e| format!("{e}"))?;
        MusicRequestMode::Params(Box::new(params))
    } else {
        let caption = prompt.ok_or("missing required --prompt <str> (or --request-json / --self-check)")?;
        let params = MusicRequestParams {
            caption,
            lyrics: lyrics.unwrap_or_default(),
            duration_secs: duration_secs.unwrap_or(DEFAULT_DURATION_SECS),
            bpm,
            keyscale: key,
            timesignature: None,
            language: None,
            seed: seed.unwrap_or(DEFAULT_SEED),
            temperature: None,
            top_k: None,
            top_p: None,
            rep_penalty: None,
            dit_steps: None,
            dit_cache: None,
            loop_depth: None,
            continue_rolling: false,
            rolling_session_id: None,
        };
        params.validate().map_err(|e| format!("{e}"))?;
        MusicRequestMode::Params(Box::new(params))
    };

    Ok(MusicCliArgs {
        qtts_path,
        out_wav,
        cache_dir,
        accel_dir,
        mode,
    })
}

fn execute(cli: MusicCliArgs) -> Result<(), String> {
    let source = ModelSource::FilePath(cli.qtts_path.to_string_lossy().into_owned());
    let cache_dir_str = cli.cache_dir.to_string_lossy().into_owned();
    let t_init = Instant::now();
    if let Some(accel_dir) = cli.accel_dir {
        let mut load_cfg = ModelLoadConfig::default();
        load_cfg.accel.plugin_dir = Some(accel_dir);
        voice_engine::init_engine_with_config(source, cache_dir_str, load_cfg)
            .map_err(|e| format!("init_engine_with_config failed: {e}"))?;
    } else {
        voice_engine::init_engine(source, cache_dir_str)
            .map_err(|e| format!("init_engine failed: {e}"))?;
    }
    let _reset_guard = EngineResetGuard;
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    let modality = voice_engine::active_modality();
    if modality != ModelModality::Music {
        return Err(format!(
            "expected music model (.qtts), but loaded modality is {modality:?}"
        ));
    }

    let sample_rate = voice_engine::output_sample_rate();
    if sample_rate == 0 {
        return Err("active music engine reported sample_rate = 0".into());
    }

    if let Some(parent) = cli.out_wav.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create output dir {}: {e}", parent.display()))?;
    }

    let cancel = CancelToken::new();
    let t_req = Instant::now();
    let handle = match cli.mode {
        MusicRequestMode::SelfCheck => voice_engine::open_music_self_check(cancel),
        MusicRequestMode::Params(params) => voice_engine::open_music_stream(*params, cancel),
    }
    .map_err(|e| format!("open music stream failed: {e}"))?;

    let mut wav = StreamingWavWriter::create(&cli.out_wav, sample_rate, MUSIC_CHANNELS)
        .map_err(|e| format!("create {}: {e}", cli.out_wav.display()))?;
    let mut chunk_buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut ttfa_ms: Option<f64> = None;

    let stream_res = (|| -> Result<u32, String> {
        while let Some(meta) = handle
            .read_pcm_into(&mut chunk_buf)
            .map_err(|e| format!("read_pcm_into failed: {e}"))?
        {
            let n = meta.bytes_written as usize;
            if n > 0 {
                if ttfa_ms.is_none() {
                    ttfa_ms = Some(t_req.elapsed().as_secs_f64() * 1000.0);
                }
                wav.write_pcm16_bytes(&chunk_buf[..n])
                    .map_err(|e| format!("write {}: {e}", cli.out_wav.display()))?;
            }
            if meta.is_final {
                break;
            }
        }
        wav.finish()
            .map_err(|e| format!("finalize {}: {e}", cli.out_wav.display()))
    })();

    // Ensure the music stream handle (and its exclusive NPU lease) drops before `_reset_guard`.
    drop(handle);

    let data_bytes = match stream_res {
        Ok(bytes) => bytes,
        Err(err) => {
            let _ = std::fs::remove_file(&cli.out_wav);
            return Err(err);
        }
    };

    let wall_ms = t_req.elapsed().as_secs_f64() * 1000.0;
    let bytes_per_sec = f64::from(sample_rate) * f64::from(MUSIC_CHANNELS) * 2.0;
    let audio_secs = data_bytes as f64 / bytes_per_sec;
    let rtf = if audio_secs > 0.0 {
        (wall_ms / 1000.0) / audio_secs
    } else {
        0.0
    };
    println!(
        "Music Complete -> {}\n  {}Hz {}ch PCM16 | data_bytes={} | audio_sec={:.3} | init_ms={:.1} | ttfa_ms={:.1} | wall_ms={:.1} | rtf={:.4}",
        cli.out_wav.display(),
        sample_rate,
        MUSIC_CHANNELS,
        data_bytes,
        audio_secs,
        init_ms,
        ttfa_ms.unwrap_or(0.0),
        wall_ms,
        rtf,
    );
    Ok(())
}

pub(crate) fn run(args: &[String]) {
    let cli = parse_args(args).unwrap_or_else(|err| {
        eprintln!("music: {err}\nUsage: {USAGE}");
        std::process::exit(2);
    });
    if let Err(err) = execute(cli) {
        eprintln!("music: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parse_args_supports_standalone_json_and_self_check() {
        let a = parse_args(&svec(&[
            "--qtts",
            "model.qtts",
            "--out",
            "song.wav",
            "--cache-dir",
            "cache",
            "--accel-dir",
            "accel",
            "--prompt",
            "warm ambient piano",
            "--lyrics",
            "",
            "--bpm",
            "92",
            "--key",
            "C major",
            "--duration-secs",
            "15.5",
            "--seed",
            "7",
        ]))
        .unwrap();
        assert_eq!(a.qtts_path, PathBuf::from("model.qtts"));
        assert_eq!(a.out_wav, PathBuf::from("song.wav"));
        assert_eq!(a.cache_dir, PathBuf::from("cache"));
        assert_eq!(a.accel_dir, Some(PathBuf::from("accel")));
        match a.mode {
            MusicRequestMode::Params(p) => {
                assert_eq!(p.caption, "warm ambient piano");
                assert_eq!(p.lyrics, "");
                assert_eq!(p.bpm, Some(92));
                assert_eq!(p.keyscale.as_deref(), Some("C major"));
                assert_eq!(p.duration_secs, 15.5);
                assert_eq!(p.seed, 7);
            }
            MusicRequestMode::SelfCheck => panic!("expected Params"),
        }

        let j = parse_args(&svec(&[
            "--qtts",
            "m.qtts",
            "--out",
            "o.wav",
            "--request-json",
            r#"{"caption":"lofi beats","duration_secs":8.0,"bpm":80}"#,
        ]))
        .unwrap();
        assert!(matches!(j.mode, MusicRequestMode::Params(_)));
        assert_ne!(j.cache_dir, PathBuf::from("/tmp"));

        let sc = parse_args(&svec(&["--qtts", "m.qtts", "--out", "o.wav", "--self-check"])).unwrap();
        assert!(matches!(sc.mode, MusicRequestMode::SelfCheck));
    }

    #[test]
    fn parse_args_fails_fast_on_invalid_or_conflicting_inputs() {
        for bad in [
            // Missing required flags
            &["--out", "o.wav", "--self-check"][..],
            &["--qtts", "m.qtts", "--self-check"][..],
            &["--qtts", "m.qtts", "--out", "o.wav"][..],
            // Invalid duration / bpm / seed
            &["--qtts", "m.qtts", "--out", "o.wav", "--prompt", "p", "--duration-secs", "1.0"][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--prompt", "p", "--duration-secs", "121.0"][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--prompt", "p", "--duration-secs", "NaN"][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--prompt", "p", "--bpm", "0"][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--prompt", "p", "--bpm", "120.5"][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--prompt", "p", "--bpm", "99999"][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--prompt", "p", "--seed", "-1"][..],
            // Invalid request-json
            &["--qtts", "m.qtts", "--out", "o.wav", "--request-json", "{bad json"][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--request-json", r#"{"caption":" ","duration_secs":8}"#][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--request-json", r#"{"caption":"ok","duration_secs":0.5}"#][..],
            // Mutually exclusive flags
            &["--qtts", "m.qtts", "--out", "o.wav", "--request-json", r#"{"caption":"ok","duration_secs":8}"#, "--prompt", "x"][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--self-check", "--prompt", "x"][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--self-check", "--request-json", r#"{"caption":"ok","duration_secs":8}"#][..],
            // Duplicate / unknown / missing value
            &["--qtts", "m.qtts", "--qtts", "m2.qtts", "--out", "o.wav", "--self-check"][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--self-check", "--bogus"][..],
            &["--qtts", "m.qtts", "--out"][..],
            &["--qtts", "m.qtts", "--out", "o.wav", "--prompt", "   "][..],
        ] {
            assert!(parse_args(&svec(bad)).is_err(), "expected error for {bad:?}");
        }
    }
}
