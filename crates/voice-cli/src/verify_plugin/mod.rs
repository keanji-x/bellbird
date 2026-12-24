//! Automated ABI v3 plugin compliance verifier (`voice-cli verify-plugin`).
//!
//! Security boundary:
//! - Default mode is **static-only**: pure-Rust, bounds-checked ELF64 header/segment/symbol audit
//!   with ZERO `dlopen` and ZERO execution of untrusted plugin code.
//! - Passing `--execute` runs each dynamic compliance case in an **isolated child subprocess**
//!   authorized strictly via an inherited private Unix control pipe (`BELLBIRD_VERIFY_CTRL_FD`),
//!   with canonical pinned `.so` identity `(dev, ino, size)`, verified `RLIMIT_CPU`, process-group
//!   isolation (`setpgid`), concurrent bounded output draining, wall-clock group kill timeout, and
//!   per-case nonce completion verification.
//! - Public CLI rejects any internal worker flag; cross-arch binaries (e.g. Android `aarch64`
//!   audited on Linux `x86_64`) NEVER report `PASS` when dynamic tests are skipped—they report
//!   `STATIC_PASS_DYNAMIC_SKIPPED`.

#[cfg(feature = "full")]
mod cases;
mod elf;
mod report;
#[cfg(feature = "full")]
mod sandbox;

use std::path::PathBuf;

use serde_json::{json, Value};

#[cfg(all(unix, feature = "full"))]
use std::path::Path;

pub const USAGE: &str = "\
voice-cli verify-plugin <plugin.so> [--runtime-dir <dir>] [--target-tag <backend:tag>] \
[--model-fp <32-hex>] [--execute] [--case-timeout-ms <ms>] [--ref-vel <f32-bin>] \
[--min-cosine <f64>] [--min-snr-db <f64>] [--json]";

#[cfg(any(test, feature = "full"))]
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = voice_runtime::package::Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub(crate) fn parse_hex_fp16(s: &str) -> Result<[u8; 16], String> {
    let trimmed = s.trim();
    if trimmed.len() != 32 {
        return Err(format!(
            "--model-fp must be exactly 32 hex characters (got len={})",
            trimmed.len()
        ));
    }
    let mut out = [0u8; 16];
    for (idx, chunk) in trimmed.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let hi = (chunk[0] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex character in --model-fp: `{trimmed}`"))?;
        let lo = (chunk[1] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex character in --model-fp: `{trimmed}`"))?;
        out[idx] = ((hi << 4) | lo) as u8;
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub(crate) struct VerifyOptions {
    pub(crate) so_path: PathBuf,
    #[cfg_attr(not(feature = "full"), allow(dead_code))]
    pub(crate) runtime_dir: Option<PathBuf>,
    #[cfg_attr(not(feature = "full"), allow(dead_code))]
    pub(crate) target_tag: Option<String>,
    #[cfg_attr(not(feature = "full"), allow(dead_code))]
    pub(crate) model_fp: [u8; 16],
    pub(crate) execute: bool,
    #[cfg_attr(not(feature = "full"), allow(dead_code))]
    pub(crate) case_timeout_ms: u64,
    #[cfg_attr(not(feature = "full"), allow(dead_code))]
    pub(crate) ref_vel: Option<PathBuf>,
    #[cfg_attr(not(feature = "full"), allow(dead_code))]
    pub(crate) min_cosine: f64,
    #[cfg_attr(not(feature = "full"), allow(dead_code))]
    pub(crate) min_snr_db: f64,
    pub(crate) emit_json: bool,
}

fn parse_verify_args(args: &[String]) -> Result<VerifyOptions, String> {
    if args.is_empty() {
        return Err("missing <plugin.so> path".to_string());
    }
    let mut so_path: Option<PathBuf> = None;
    let mut runtime_dir: Option<PathBuf> = None;
    let mut target_tag: Option<String> = None;
    let mut model_fp = [0xA5u8; 16];
    let mut execute = false;
    let mut case_timeout_ms: u64 = 5_000;
    let mut ref_vel: Option<PathBuf> = None;
    let mut min_cosine: f64 = 0.99;
    let mut min_snr_db: f64 = 20.0;
    let mut emit_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--runtime-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--runtime-dir requires a value")?;
                runtime_dir = Some(PathBuf::from(v));
            }
            "--target-tag" => {
                i += 1;
                let v = args.get(i).ok_or("--target-tag requires a value")?;
                target_tag = Some(v.clone());
            }
            "--model-fp" => {
                i += 1;
                let v = args.get(i).ok_or("--model-fp requires a 32-hex value")?;
                model_fp = parse_hex_fp16(v)?;
            }
            "--execute" => execute = true,
            "--json" => emit_json = true,
            "--case-timeout-ms" => {
                i += 1;
                let v = args.get(i).ok_or("--case-timeout-ms requires a value")?;
                case_timeout_ms = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --case-timeout-ms: {v}"))?
                    .clamp(500, 60_000);
            }
            "--ref-vel" => {
                i += 1;
                let v = args.get(i).ok_or("--ref-vel requires a path")?;
                ref_vel = Some(PathBuf::from(v));
            }
            "--min-cosine" => {
                i += 1;
                let v = args.get(i).ok_or("--min-cosine requires a float")?;
                min_cosine = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --min-cosine: {v}"))?;
                if !min_cosine.is_finite() || !(0.0..=1.0).contains(&min_cosine) {
                    return Err(format!(
                        "--min-cosine must be finite in [0.0, 1.0] (got {v})"
                    ));
                }
            }
            "--min-snr-db" => {
                i += 1;
                let v = args.get(i).ok_or("--min-snr-db requires a float")?;
                min_snr_db = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --min-snr-db: {v}"))?;
                if !min_snr_db.is_finite() {
                    return Err(format!("--min-snr-db must be finite (got {v})"));
                }
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown option `{other}`"));
            }
            pos => {
                if so_path.is_some() {
                    return Err(format!("unexpected extra positional argument `{pos}`"));
                }
                so_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let so_path = so_path.ok_or("missing <plugin.so> path")?;
    Ok(VerifyOptions {
        so_path,
        runtime_dir,
        target_tag,
        model_fp,
        execute,
        case_timeout_ms,
        ref_vel,
        min_cosine,
        min_snr_db,
        emit_json,
    })
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DynamicCaseSpec {
    pub(crate) name: &'static str,
    pub(crate) allow_skip: bool,
}

pub(crate) const DYNAMIC_CASES: &[DynamicCaseSpec] = &[
    DynamicCaseSpec {
        name: "abi_probe_and_open_negatives",
        allow_skip: false,
    },
    DynamicCaseSpec {
        name: "stateless_locdit_run_negatives_and_nan",
        allow_skip: false,
    },
    DynamicCaseSpec {
        name: "rust_diffusion_cancel_and_poison_recovery",
        allow_skip: false,
    },
    DynamicCaseSpec {
        name: "lm_kv_bounds_and_contention",
        allow_skip: true,
    },
    DynamicCaseSpec {
        name: "numerical_repeatability",
        allow_skip: false,
    },
    DynamicCaseSpec {
        name: "numerical_reference_accuracy",
        allow_skip: true,
    },
];

#[cfg(all(unix, feature = "full"))]
#[derive(Debug)]
pub(crate) enum CaseOutcome {
    Pass(String),
    Skip(String),
    Fail(String),
}

pub fn run(args: &[String]) -> i32 {
    let opts = match parse_verify_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("verify-plugin: {e}\nUsage: {USAGE}");
            return 2;
        }
    };

    #[cfg(not(feature = "full"))]
    if opts.execute {
        eprintln!(
            "verify-plugin: --execute requires building voice-cli with default `full` features"
        );
        return 2;
    }

    // Private parent-authorized worker dispatch (strictly requires --execute + inherited pipe fd).
    #[cfg(feature = "full")]
    if let Some(child_res) = sandbox::try_read_authorized_child_job(&opts) {
        return match child_res {
            Ok(job) => cases::run_authorized_case(&job),
            Err(e) => {
                eprintln!("verify-plugin child authorization rejected: {e}");
                2
            }
        };
    }

    let canonical_so = match std::fs::canonicalize(&opts.so_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!(
                "verify-plugin cannot resolve plugin path {}: {e}",
                opts.so_path.display()
            );
            return 1;
        }
    };
    let so_meta = match std::fs::metadata(&canonical_so) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("verify-plugin stat error: {e}");
            return 1;
        }
    };
    if !so_meta.is_file() || so_meta.len() == 0 || so_meta.len() > elf::MAX_ELF_BYTES {
        eprintln!(
            "verify-plugin static ELF audit error: not a regular file or size {} out of bounds (1..={})",
            so_meta.len(),
            elf::MAX_ELF_BYTES
        );
        return 1;
    }
    let so_bytes = match std::fs::read(&canonical_so) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("verify-plugin failed to read {}: {e}", canonical_so.display());
            return 1;
        }
    };
    #[cfg(feature = "full")]
    let so_sha256 = sha256_hex(&so_bytes);

    let static_audit = match elf::audit_elf64_bytes(&so_bytes) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("verify-plugin static ELF audit error: {e}");
            return 1;
        }
    };
    let static_pass = static_audit.passed();

    let mut dyn_results: Vec<Value> = Vec::new();
    #[cfg_attr(not(feature = "full"), allow(unused_mut))]
    let mut dyn_failed = 0usize;
    let mut dyn_skipped = 0usize;
    #[cfg_attr(not(feature = "full"), allow(unused_mut))]
    let mut dyn_passed = 0usize;
    #[cfg_attr(not(feature = "full"), allow(unused_mut))]
    let mut mandatory_passed = 0usize;
    let mandatory_total = DYNAMIC_CASES.iter().filter(|c| !c.allow_skip).count();

    if !opts.execute {
        for case in DYNAMIC_CASES {
            dyn_skipped += 1;
            dyn_results.push(json!({
                "case": case.name,
                "status": "SKIP",
                "detail": "static-only mode (pass --execute in an isolated environment)"
            }));
        }
    } else if !static_pass {
        for case in DYNAMIC_CASES {
            dyn_skipped += 1;
            dyn_results.push(json!({
                "case": case.name,
                "status": "SKIP",
                "detail": "skipped because static ELF/ABI v3 audit failed"
            }));
        }
    } else if !static_audit.host_compatible {
        for case in DYNAMIC_CASES {
            dyn_skipped += 1;
            dyn_results.push(json!({
                "case": case.name,
                "status": "SKIP",
                "detail": format!(
                    "cross-arch binary ({}) cannot execute on this host",
                    static_audit.machine_name
                )
            }));
        }
    } else {
        #[cfg(feature = "full")]
        {
            #[cfg(unix)]
            {
                let effective_runtime_dir = opts
                    .runtime_dir
                    .clone()
                    .or_else(|| canonical_so.parent().map(Path::to_path_buf))
                    .unwrap_or_else(|| PathBuf::from("."));
                match sandbox::ImmutablePluginSnapshot::create(
                    &canonical_so,
                    &so_bytes,
                    so_sha256,
                    static_audit.machine,
                    &static_audit.dt_needed,
                ) {
                    Ok(snapshot) => {
                        for &case in DYNAMIC_CASES {
                            match sandbox::run_isolated_case_subprocess(
                                &opts,
                                &snapshot,
                                &effective_runtime_dir,
                                case,
                            ) {
                                CaseOutcome::Pass(msg) => {
                                    dyn_passed += 1;
                                    if !case.allow_skip {
                                        mandatory_passed += 1;
                                    }
                                    dyn_results
                                        .push(json!({"case": case.name, "status": "PASS", "detail": msg}));
                                }
                                CaseOutcome::Skip(msg) => {
                                    dyn_skipped += 1;
                                    dyn_results
                                        .push(json!({"case": case.name, "status": "SKIP", "detail": msg}));
                                }
                                CaseOutcome::Fail(msg) => {
                                    dyn_failed += 1;
                                    dyn_results
                                        .push(json!({"case": case.name, "status": "FAIL", "detail": msg}));
                                }
                            }
                        }
                    }
                    Err(e) => {
                        dyn_failed += 1;
                        dyn_results.push(json!({
                            "case": "snapshot_isolation",
                            "status": "FAIL",
                            "detail": e
                        }));
                    }
                }
            }
            #[cfg(not(unix))]
            {
                let _ = &so_sha256;
                dyn_failed += 1;
                dyn_results.push(json!({
                    "case": "snapshot_isolation",
                    "status": "FAIL",
                    "detail": "isolated subprocess execution requires Unix"
                }));
            }
        }
        #[cfg(not(feature = "full"))]
        {
            unreachable!("--execute rejected above without `full` feature");
        }
    }

    report::emit_and_exit_code(
        &canonical_so,
        &opts,
        &static_audit,
        static_pass,
        &dyn_results,
        report::DynamicSummary {
            passed: dyn_passed,
            mandatory_passed,
            mandatory_total,
            skipped: dyn_skipped,
            failed: dyn_failed,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arg_parser_rejects_internal_case_nan_thresholds_and_bad_model_fp() {
        assert!(parse_verify_args(&[
            "foo.so".into(),
            "--internal-case".into(),
            "abi_probe_and_open_negatives".into()
        ])
        .is_err());
        assert!(parse_verify_args(&["foo.so".into(), "--min-cosine".into(), "NaN".into()]).is_err());
        assert!(parse_verify_args(&["foo.so".into(), "--min-cosine".into(), "1.5".into()]).is_err());
        assert!(parse_verify_args(&["foo.so".into(), "--min-snr-db".into(), "inf".into()]).is_err());
        assert!(parse_verify_args(&["foo.so".into(), "--model-fp".into(), "xyz".into()]).is_err());
        let ok = parse_verify_args(&[
            "foo.so".into(),
            "--model-fp".into(),
            "0123456789abcdef0123456789abcdef".into(),
            "--min-cosine".into(),
            "0.995".into(),
            "--min-snr-db".into(),
            "30.0".into(),
        ])
        .unwrap();
        assert_eq!(ok.model_fp[0], 0x01);
        assert_eq!(ok.model_fp[15], 0xef);
    }

    #[test]
    fn sha256_hex_matches_known_nist_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
