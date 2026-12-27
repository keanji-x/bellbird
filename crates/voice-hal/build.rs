use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=soc_registry.toml");
    println!("cargo:rerun-if-changed=csrc/kleidiai_bridge.h");
    println!("cargo:rerun-if-changed=csrc/kleidiai_internal.h");
    println!("cargo:rerun-if-changed=csrc/kleidiai_bridge.c");
    println!("cargo:rerun-if-changed=csrc/q8_portable.c");
    println!("cargo:rerun-if-changed=csrc/sgemm_f32_f16.c");
    println!("cargo:rerun-if-changed=csrc/snake_beta.c");
    println!("cargo:rerun-if-changed=csrc/q8_i8mm_kernel.c");
    println!("cargo:rerun-if-changed=csrc/q8_dotprod.c");
    println!("cargo:rerun-if-changed=csrc/sgemm_fp16.c");
    println!("cargo:rerun-if-changed=third_party/kleidiai/VERSION");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_vendor = env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default();
    let is_apple = target_vendor == "apple";
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    emit_rerun_for_kleidiai(&manifest_dir, &manifest_dir.join("third_party/kleidiai/kai"));

    generate_soc_registry(&manifest_dir.join("soc_registry.toml"), &out_dir.join("soc_registry_gen.rs"));

    let kai_root = manifest_dir.join("third_party/kleidiai");
    let csrc_dir = manifest_dir.join("csrc");

    if target_arch == "aarch64" {
        // Dispatch, portable kernels and packers must run on baseline Armv8-A.
        let mut base = cc::Build::new();
        base.include(&kai_root)
            .include(&csrc_dir)
            .define("VOICE_HAL_ENABLE_KLEIDIAI", "1")
            .opt_level(3)
            .flag("-march=armv8-a")
            .file(csrc_dir.join("kleidiai_bridge.c"))
            .file(csrc_dir.join("q8_portable.c"))
            .file(csrc_dir.join("sgemm_f32_f16.c"))
            .file(csrc_dir.join("snake_beta.c"))
            .file(kai_root.join("kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.c"))
            .file(kai_root.join("kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0.c"))
            .file(kai_root.join(
                "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon.c",
            ));
        if is_apple {
            base.define("VOICE_HAL_DISABLE_SME2", "1");
        }
        base.compile("voice_hal_kleidiai_base");

        cc::Build::new()
            .include(&csrc_dir)
            .opt_level(3)
            .flag("-march=armv8-a+fp16")
            .file(csrc_dir.join("sgemm_fp16.c"))
            .compile("voice_hal_fp16");

        let mut dot = cc::Build::new();
        dot.include(&kai_root)
            .include(&csrc_dir)
            .opt_level(3)
            .flag("-march=armv8-a+dotprod")
            .file(csrc_dir.join("q8_dotprod.c"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod.c"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod_asm.S"));
        dot.compile("voice_hal_kleidiai_dotprod");

        // 2. i8mm microkernel for Snapdragon 8 Elite (SM8750) / 8 Gen 3 / Apple Silicon (-march=armv8-a+i8mm+dotprod)
        let mut i8mm = cc::Build::new();
        i8mm.include(&kai_root)
            .include(&csrc_dir)
            .opt_level(3)
            .flag("-march=armv8-a+i8mm+dotprod")
            .file(csrc_dir.join("q8_i8mm_kernel.c"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm.c"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm_asm.S"));
        i8mm.compile("voice_hal_kleidiai_i8mm");

        // 3. SME2 microkernels for Snapdragon 8 Elite Gen 5 (SM8850) (-march=armv8-a+sve2+sme2).
        // Apple Clang / iOS SDK does not support the Linux SVE2+SME2 streaming ABI; skip on Apple targets.
        if !is_apple {
            let mut sme2 = cc::Build::new();
            sme2.include(&kai_root)
                .opt_level(3)
                .flag("-march=armv8-a+sve2+sme2")
                .file(kai_root.join("kai/kai_common_sme_asm.S"))
                .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot.c"))
                .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot_asm.S"))
                .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa.c"))
                .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa_asm.S"));
            sme2.compile("voice_hal_kleidiai_sme2");
        }

        // On Android, Rust passes `-nodefaultlibs`, so link clang_rt builtins for SME ABI (`__arm_tpidr2_save`).
        let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if target_os == "android" {
            let compiler = cc::Build::new().get_compiler();
            if let Ok(output) = compiler
                .to_command()
                .arg("--print-libgcc-file-name")
                .output()
            {
                if output.status.success() {
                    let lib_path = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
                    if let (Some(dir), Some(stem)) = (lib_path.parent(), lib_path.file_stem()) {
                        let stem_str = stem.to_string_lossy();
                        let lib_name = stem_str.strip_prefix("lib").unwrap_or(&stem_str);
                        println!("cargo:rustc-link-search=native={}", dir.display());
                        println!("cargo:rustc-link-lib=static={lib_name}");
                    }
                }
            }
        }
    } else {
        // Portable reference C kernel for x86_64 / non-ARM64 host dev & verification
        let mut portable = cc::Build::new();
        portable
            .include(&csrc_dir)
            .opt_level(3)
            .file(csrc_dir.join("kleidiai_bridge.c"))
            .file(csrc_dir.join("q8_portable.c"))
            .file(csrc_dir.join("sgemm_f32_f16.c"))
            .file(csrc_dir.join("snake_beta.c"))
            .file(csrc_dir.join("q8_i8mm_kernel.c"));
        portable.compile("voice_hal_kleidiai_portable");
    }
}

fn emit_rerun_for_kleidiai(manifest_dir: &Path, kai_dir: &Path) {
    let mut files = Vec::new();
    collect_source_files(kai_dir, &mut files);
    files.sort();
    for path in files {
        let rel = path.strip_prefix(manifest_dir).unwrap_or(&path);
        println!("cargo:rerun-if-changed={}", rel.display());
    }
}

fn collect_source_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()));
    for entry in entries {
        let path = entry
            .unwrap_or_else(|e| panic!("failed to read entry in {}: {e}", dir.display()))
            .path();
        if path.is_dir() {
            collect_source_files(&path, out);
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("c" | "S" | "h")
        ) {
            out.push(path);
        }
    }
}

#[derive(Debug)]
struct RawHexArch {
    arch: u16,
    target_tag: String,
    default_qnn_soc_model: u32,
    native_w4a16: bool,
    preferred_weight_bits: u8,
    vtcm_mb: u8,
    example_socs: String,
}

#[derive(Debug)]
struct RawSoc {
    id: String,
    vendor: String,
    marketing_name: String,
    model_tokens: Vec<String>,
    soc_ids: Vec<u32>,
    qnn_soc_model: u32,
    backend: String,
    target_tag: String,
    hexagon_arch: u16,
    native_fp16: String,
    physical_vtcm_mb: u8,
    status: String,
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_toml_string(val: &str, ctx: &str) -> String {
    let s = val.trim();
    assert!(
        s.len() >= 2 && s.starts_with('"') && s.ends_with('"'),
        "soc_registry.toml: expected quoted string for {ctx}, got `{s}`"
    );
    let inner = &s[1..s.len() - 1];
    assert!(
        !inner.contains('\\') && !inner.contains('"'),
        "soc_registry.toml: unsupported escape/quote in {ctx}: `{s}`"
    );
    inner.to_string()
}

fn parse_toml_bool(val: &str, ctx: &str) -> bool {
    match val.trim() {
        "true" => true,
        "false" => false,
        other => panic!("soc_registry.toml: expected bool for {ctx}, got `{other}`"),
    }
}

fn parse_toml_u32(val: &str, ctx: &str) -> u32 {
    val.trim()
        .parse::<u32>()
        .unwrap_or_else(|e| panic!("soc_registry.toml: expected u32 for {ctx}, got `{val}` ({e})"))
}

fn parse_toml_string_array(val: &str, ctx: &str) -> Vec<String> {
    let s = val.trim();
    assert!(
        s.starts_with('[') && s.ends_with(']'),
        "soc_registry.toml: expected array for {ctx}, got `{s}`"
    );
    let inner = s[1..s.len() - 1].trim();
    if inner.is_empty() {
        return Vec::new();
    }
    inner
        .split(',')
        .map(|item| parse_toml_string(item, ctx))
        .collect()
}

fn parse_toml_u32_array(val: &str, ctx: &str) -> Vec<u32> {
    let s = val.trim();
    assert!(
        s.starts_with('[') && s.ends_with(']'),
        "soc_registry.toml: expected array for {ctx}, got `{s}`"
    );
    let inner = s[1..s.len() - 1].trim();
    if inner.is_empty() {
        return Vec::new();
    }
    inner
        .split(',')
        .map(|item| parse_toml_u32(item, ctx))
        .collect()
}

fn assert_ascii_ident(val: &str, max_len: usize, allow_colon: bool, ctx: &str) {
    assert!(
        !val.is_empty() && val.len() <= max_len,
        "soc_registry.toml: {ctx} length out of bounds (1..={max_len}): `{val}`"
    );
    assert!(
        !val.contains(".."),
        "soc_registry.toml: {ctx} must not contain `..`: `{val}`"
    );
    assert!(
        val.bytes().all(|b| {
            b.is_ascii_lowercase()
                || b.is_ascii_digit()
                || matches!(b, b'_' | b'-' | b'.')
                || (allow_colon && b == b':')
        }),
        "soc_registry.toml: {ctx} contains invalid ASCII character: `{val}`"
    );
}

fn assert_ascii_printable(val: &str, max_len: usize, ctx: &str) {
    assert!(
        !val.is_empty() && val.len() <= max_len,
        "soc_registry.toml: {ctx} length out of bounds (1..={max_len}): `{val}`"
    );
    assert!(
        !val.contains(".."),
        "soc_registry.toml: {ctx} must not contain `..`: `{val}`"
    );
    assert!(
        val.bytes().all(|b| (0x20..=0x7e).contains(&b)),
        "soc_registry.toml: {ctx} must be printable ASCII: `{val}`"
    );
}

fn flush_section(
    kind: &str,
    fields: &BTreeMap<String, String>,
    hex_arches: &mut Vec<RawHexArch>,
    socs: &mut Vec<RawSoc>,
) {
    match kind {
        "" => {}
        "hexagon_arch" => {
            let allowed = [
                "arch",
                "target_tag",
                "default_qnn_soc_model",
                "native_w4a16",
                "preferred_weight_bits",
                "vtcm_mb",
                "example_socs",
            ];
            for k in fields.keys() {
                assert!(
                    allowed.contains(&k.as_str()),
                    "soc_registry.toml: unknown key `{k}` in [[hexagon_arch]]"
                );
            }
            let get = |k: &str| -> &str {
                fields
                    .get(k)
                    .unwrap_or_else(|| panic!("soc_registry.toml: missing `{k}` in [[hexagon_arch]]"))
            };
            let arch_u32 = parse_toml_u32(get("arch"), "hexagon_arch.arch");
            assert!(
                (68..=99).contains(&arch_u32),
                "soc_registry.toml: hexagon_arch.arch out of range 68..=99: {arch_u32}"
            );
            let arch = arch_u32 as u16;
            let target_tag = parse_toml_string(get("target_tag"), "hexagon_arch.target_tag");
            assert_ascii_ident(&target_tag, 31, true, "hexagon_arch.target_tag");
            assert_eq!(
                target_tag,
                format!("qnn:v{arch}"),
                "soc_registry.toml: hexagon_arch.target_tag must equal qnn:v{arch}"
            );
            let default_qnn_soc_model =
                parse_toml_u32(get("default_qnn_soc_model"), "hexagon_arch.default_qnn_soc_model");
            assert!(
                default_qnn_soc_model > 0,
                "soc_registry.toml: hexagon_arch.default_qnn_soc_model must be > 0 for v{arch}"
            );
            let native_w4a16 = parse_toml_bool(get("native_w4a16"), "hexagon_arch.native_w4a16");
            let pref_u32 =
                parse_toml_u32(get("preferred_weight_bits"), "hexagon_arch.preferred_weight_bits");
            let expected_bits = if native_w4a16 { 4 } else { 8 };
            assert_eq!(
                pref_u32, expected_bits,
                "soc_registry.toml: preferred_weight_bits={pref_u32} contradicts native_w4a16={native_w4a16} for v{arch}"
            );
            let vtcm_u32 = fields
                .get("vtcm_mb")
                .map(|v| parse_toml_u32(v, "hexagon_arch.vtcm_mb"))
                .unwrap_or(0);
            assert!(
                vtcm_u32 <= 64,
                "soc_registry.toml: hexagon_arch.vtcm_mb out of range 0..=64 for v{arch}: {vtcm_u32}"
            );
            let example_socs = parse_toml_string(get("example_socs"), "hexagon_arch.example_socs");
            assert_ascii_printable(&example_socs, 63, "hexagon_arch.example_socs");

            hex_arches.push(RawHexArch {
                arch,
                target_tag,
                default_qnn_soc_model,
                native_w4a16,
                preferred_weight_bits: pref_u32 as u8,
                vtcm_mb: vtcm_u32 as u8,
                example_socs,
            });
        }
        "soc" => {
            let allowed = [
                "id",
                "vendor",
                "marketing_name",
                "model_tokens",
                "soc_ids",
                "qnn_soc_model",
                "backend",
                "target_tag",
                "hexagon_arch",
                "native_fp16",
                "physical_vtcm_mb",
                "status",
            ];
            for k in fields.keys() {
                assert!(
                    allowed.contains(&k.as_str()),
                    "soc_registry.toml: unknown key `{k}` in [[soc]]"
                );
            }
            let get = |k: &str| -> &str {
                fields
                    .get(k)
                    .unwrap_or_else(|| panic!("soc_registry.toml: missing `{k}` in [[soc]]"))
            };
            let id = parse_toml_string(get("id"), "soc.id");
            assert_ascii_ident(&id, 23, false, "soc.id");
            let vendor = parse_toml_string(get("vendor"), "soc.vendor");
            assert_ascii_ident(&vendor, 23, false, "soc.vendor");
            let marketing_name = parse_toml_string(get("marketing_name"), "soc.marketing_name");
            assert_ascii_printable(&marketing_name, 63, "soc.marketing_name");
            let model_tokens = parse_toml_string_array(get("model_tokens"), "soc.model_tokens");
            assert!(
                !model_tokens.is_empty(),
                "soc_registry.toml: soc `{id}` must declare at least one model_token"
            );
            for tok in &model_tokens {
                assert!(
                    !tok.is_empty()
                        && tok.len() <= 31
                        && tok
                            .bytes()
                            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-')),
                    "soc_registry.toml: invalid uppercase ASCII model_token `{tok}` for soc `{id}`"
                );
            }
            let soc_ids = parse_toml_u32_array(get("soc_ids"), "soc.soc_ids");
            let qnn_soc_model = parse_toml_u32(get("qnn_soc_model"), "soc.qnn_soc_model");
            let backend = parse_toml_string(get("backend"), "soc.backend");
            assert_ascii_ident(&backend, 23, false, "soc.backend");
            let target_tag = parse_toml_string(get("target_tag"), "soc.target_tag");
            assert_ascii_ident(&target_tag, 31, true, "soc.target_tag");
            let hex_u32 = parse_toml_u32(get("hexagon_arch"), "soc.hexagon_arch");
            assert!(
                hex_u32 <= u16::MAX as u32,
                "soc_registry.toml: hexagon_arch overflow for soc `{id}`"
            );
            let native_fp16 = fields
                .get("native_fp16")
                .map(|v| parse_toml_string(v, "soc.native_fp16"))
                .unwrap_or_else(|| "unknown".to_string());
            assert!(
                matches!(native_fp16.as_str(), "supported" | "unsupported" | "unknown"),
                "soc_registry.toml: invalid native_fp16 `{native_fp16}` for soc `{id}`"
            );
            let phys_vtcm_u32 = fields
                .get("physical_vtcm_mb")
                .map(|v| parse_toml_u32(v, "soc.physical_vtcm_mb"))
                .unwrap_or(0);
            assert!(
                phys_vtcm_u32 <= 64,
                "soc_registry.toml: physical_vtcm_mb out of range 0..=64 for soc `{id}`: {phys_vtcm_u32}"
            );
            let status = parse_toml_string(get("status"), "soc.status");
            assert!(
                matches!(status.as_str(), "verified" | "compat" | "detect_only"),
                "soc_registry.toml: invalid status `{status}` for soc `{id}`"
            );

            socs.push(RawSoc {
                id,
                vendor,
                marketing_name,
                model_tokens,
                soc_ids,
                qnn_soc_model,
                backend,
                target_tag,
                hexagon_arch: hex_u32 as u16,
                native_fp16,
                physical_vtcm_mb: phys_vtcm_u32 as u8,
                status,
            });
        }
        other => panic!("soc_registry.toml: unknown table section `[[{other}]]`"),
    }
}

fn generate_soc_registry(toml_path: &Path, out_path: &Path) {
    let raw = fs::read_to_string(toml_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", toml_path.display()));

    let mut schema_version: Option<u32> = None;
    let mut current_section = String::new();
    let mut current_fields: BTreeMap<String, String> = BTreeMap::new();
    let mut hex_arches: Vec<RawHexArch> = Vec::new();
    let mut socs: Vec<RawSoc> = Vec::new();

    for (line_idx, raw_line) in raw.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("[[") && line.ends_with("]]") {
            flush_section(&current_section, &current_fields, &mut hex_arches, &mut socs);
            current_fields.clear();
            current_section = line[2..line.len() - 2].trim().to_string();
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            panic!("soc_registry.toml:{line_no}: expected `key = value`, got `{line}`");
        };
        let key = k.trim();
        let val = v.trim();
        if current_section.is_empty() {
            assert!(
                key == "schema_version",
                "soc_registry.toml:{line_no}: unknown top-level key `{key}`"
            );
            let sv = parse_toml_u32(val, "schema_version");
            assert!(
                schema_version.replace(sv).is_none(),
                "soc_registry.toml:{line_no}: duplicate schema_version"
            );
        } else {
            assert!(
                current_fields.insert(key.to_string(), val.to_string()).is_none(),
                "soc_registry.toml:{line_no}: duplicate key `{key}` in [[{current_section}]]"
            );
        }
    }
    flush_section(&current_section, &current_fields, &mut hex_arches, &mut socs);

    assert_eq!(
        schema_version,
        Some(1),
        "soc_registry.toml: schema_version must be 1"
    );
    assert!(
        !hex_arches.is_empty(),
        "soc_registry.toml: at least one [[hexagon_arch]] entry is required"
    );
    assert!(
        !socs.is_empty(),
        "soc_registry.toml: at least one [[soc]] entry is required"
    );

    // Cross-entry uniqueness & referential integrity validation.
    let mut arch_map: BTreeMap<u16, &RawHexArch> = BTreeMap::new();
    for h in &hex_arches {
        assert!(
            arch_map.insert(h.arch, h).is_none(),
            "soc_registry.toml: duplicate hexagon_arch `{}`",
            h.arch
        );
    }

    let mut seen_ids: BTreeSet<&str> = BTreeSet::new();
    let mut seen_tokens: BTreeSet<&str> = BTreeSet::new();
    let mut seen_vendor_soc_ids: BTreeSet<(&str, u32)> = BTreeSet::new();
    for s in &socs {
        assert!(
            seen_ids.insert(s.id.as_str()),
            "soc_registry.toml: duplicate soc.id `{}`",
            s.id
        );
        for tok in &s.model_tokens {
            assert!(
                seen_tokens.insert(tok.as_str()),
                "soc_registry.toml: duplicate model_token `{tok}`"
            );
        }
        for &sid in &s.soc_ids {
            assert!(sid > 0, "soc_registry.toml: soc `{}` has invalid soc_id=0", s.id);
            assert!(
                seen_vendor_soc_ids.insert((s.vendor.as_str(), sid)),
                "soc_registry.toml: duplicate (vendor={}, soc_id={sid})",
                s.vendor
            );
        }
        if s.backend == "qnn" {
            assert_eq!(
                s.vendor, "qualcomm",
                "soc_registry.toml: soc `{}` declares backend=qnn but vendor is `{}` (must be qualcomm)",
                s.id, s.vendor
            );
            let arch_spec = arch_map.get(&s.hexagon_arch).unwrap_or_else(|| {
                panic!(
                    "soc_registry.toml: soc `{}` references unknown hexagon_arch `{}`",
                    s.id, s.hexagon_arch
                )
            });
            assert_eq!(
                s.target_tag, arch_spec.target_tag,
                "soc_registry.toml: soc `{}` target_tag `{}` != arch target_tag `{}`",
                s.id, s.target_tag, arch_spec.target_tag
            );
        } else {
            assert_eq!(
                s.hexagon_arch, 0,
                "soc_registry.toml: non-qnn soc `{}` must set hexagon_arch=0",
                s.id
            );
            assert_eq!(
                s.qnn_soc_model, 0,
                "soc_registry.toml: non-qnn soc `{}` must set qnn_soc_model=0",
                s.id
            );
            assert!(
                s.soc_ids.is_empty(),
                "soc_registry.toml: non-qualcomm soc `{}` must not populate numeric soc_ids until a vendor numeric resolver exists",
                s.id
            );
        }
        if s.vendor != "qualcomm" {
            assert_eq!(
                s.physical_vtcm_mb, 0,
                "soc_registry.toml: non-qualcomm soc `{}` must set physical_vtcm_mb=0",
                s.id
            );
            assert_eq!(
                s.native_fp16, "unknown",
                "soc_registry.toml: non-qualcomm soc `{}` must set native_fp16=\"unknown\", got `{}`",
                s.id, s.native_fp16
            );
        }
    }
    // Verify each hexagon_arch.default_qnn_soc_model matches at least one registered Qualcomm SoC of that arch.
    for h in &hex_arches {
        let matched = socs.iter().any(|s| {
            s.vendor == "qualcomm"
                && s.hexagon_arch == h.arch
                && s.qnn_soc_model == h.default_qnn_soc_model
        });
        assert!(
            matched,
            "soc_registry.toml: hexagon_arch v{} default_qnn_soc_model={} does not match any [[soc]] entry",
            h.arch, h.default_qnn_soc_model
        );
    }

    let mut out = String::new();
    writeln!(
        out,
        "// AUTO-GENERATED by crates/voice-hal/build.rs from soc_registry.toml. DO NOT EDIT."
    )
    .unwrap();
    writeln!(out, "pub const SOC_REGISTRY_SCHEMA_VERSION: u32 = 1;").unwrap();
    writeln!(out, "pub const HEXAGON_ARCH_SPECS: &[HexagonArchSpec] = &[").unwrap();
    for h in &hex_arches {
        writeln!(
            out,
            "    HexagonArchSpec {{ arch: {}, target_tag: {:?}, default_qnn_soc_model: {}, native_w4a16: {}, preferred_weight_bits: {}, vtcm_mb: {}, example_socs: {:?} }},",
            h.arch,
            h.target_tag,
            h.default_qnn_soc_model,
            h.native_w4a16,
            h.preferred_weight_bits,
            h.vtcm_mb,
            h.example_socs
        )
        .unwrap();
    }
    writeln!(out, "];").unwrap();

    writeln!(out, "pub const SOC_REGISTRY_ENTRIES: &[SocEntry] = &[").unwrap();
    for s in &socs {
        let status_variant = match s.status.as_str() {
            "verified" => "SocSupportStatus::Verified",
            "compat" => "SocSupportStatus::Compat",
            "detect_only" => "SocSupportStatus::DetectOnly",
            _ => unreachable!(),
        };
        let fp16_variant = match s.native_fp16.as_str() {
            "supported" => "CapabilitySupport::Supported",
            "unsupported" => "CapabilitySupport::Unsupported",
            "unknown" => "CapabilitySupport::Unknown",
            _ => unreachable!(),
        };
        let tokens_str = s
            .model_tokens
            .iter()
            .map(|t| format!("{t:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let ids_str = s
            .soc_ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            out,
            "    SocEntry {{ id: {:?}, vendor: {:?}, marketing_name: {:?}, model_tokens: &[{}], soc_ids: &[{}], qnn_soc_model: {}, backend: {:?}, target_tag: {:?}, hexagon_arch: {}, native_fp16: {}, physical_vtcm_mb: {}, status: {} }},",
            s.id,
            s.vendor,
            s.marketing_name,
            tokens_str,
            ids_str,
            s.qnn_soc_model,
            s.backend,
            s.target_tag,
            s.hexagon_arch,
            fp16_variant,
            s.physical_vtcm_mb,
            status_variant
        )
        .unwrap();
    }
    writeln!(out, "];").unwrap();

    fs::write(out_path, out)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
}
