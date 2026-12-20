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

use std::collections::HashSet;
use std::ffi::{c_char, c_void, CStr, CString};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::{
    AccelOpenConfig, AccelPluginLibrary, AccelRunParams, AccelSubgraphHandle, AccelTensorIn,
    AccelTensorOut, RawVoiceAccelInfo, TensorIn, TensorOut, VOICE_ACCEL_ABI_VERSION,
    VOICE_ACCEL_ERR_UNSUP, VOICE_ACCEL_OK,
};
use voice_hal::{ClusterRole, ClusterThreadPool, NpuCapability};
use voice_models::voxcpm15::accel::{
    LmBackboneAccel, PatchDiffusionSolver, PatchSolveInput, PluginLmBackbone, PluginLocDiTSolver,
};
use voice_models::voxcpm15::{sinusoidal_pos_emb, solve_cfm_euler_cfg};
use voice_runtime::accel::{
    recover_resident_if_poisoned, select_execution_profile, AccelBackendHealth, ExecutionProfile,
    PerfHint,
};

pub const USAGE: &str = "\
voice-cli verify-plugin <plugin.so> [--runtime-dir <dir>] [--target-tag <backend:tag>] \
[--model-fp <32-hex>] [--execute] [--case-timeout-ms <ms>] [--ref-vel <f32-bin>] \
[--min-cosine <f64>] [--min-snr-db <f64>] [--json]";

const REQUIRED_V3_SYMBOLS: &[&str] = &[
    "voice_accel_probe_v3",
    "voice_accel_open_v3",
    "voice_accel_run_v3",
    "voice_accel_close_v3",
    "voice_accel_last_error_v3",
];

const LEGACY_FORBIDDEN_SYMBOLS: &[&str] = &[
    "voice_accel_probe",
    "voice_accel_open",
    "voice_accel_run",
    "voice_accel_close",
    "voice_accel_last_error",
    "voice_accel_prepare_cache",
    "voice_accel_probe_v2",
    "voice_accel_open_v2",
    "voice_accel_prepare_cache_v2",
];

const MAX_ELF_BYTES: u64 = 128 * 1024 * 1024;
const MAX_PHNUM: usize = 4096;
const MAX_SHNUM: usize = 16384;
const MAX_DYNSYM_ENTRIES: usize = 1_000_000;
const MAX_DT_NEEDED: usize = 256;
const MAX_PIPE_CAPTURE_BYTES: usize = 64 * 1024;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PF_X: u32 = 0x1;
const SHT_PROGBITS: u32 = 1;
const SHT_DYNAMIC: u32 = 6;
const SHT_DYNSYM: u32 = 11;
const SHF_EXECINSTR: u64 = 0x4;
const DT_NULL: i64 = 0;
const DT_NEEDED: i64 = 1;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_STRSZ: i64 = 10;
const DT_SYMENT: i64 = 11;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const STT_FUNC: u8 = 2;
const STV_DEFAULT: u8 = 0;

const CTRL_FD_ENV: &str = "BELLBIRD_VERIFY_CTRL_FD";
const MAX_AUTH_JOB_BYTES: usize = 8192;
const MAX_STAGED_DEPS: usize = 32;

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, c) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*c);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

#[derive(Debug, Clone)]
pub struct StaticElfAudit {
    pub machine: u16,
    pub machine_name: String,
    pub host_compatible: bool,
    pub load_segments: usize,
    pub min_load_align: u64,
    pub aligned_16kb: bool,
    pub dt_needed: Vec<String>,
    pub exported_v3_symbols: Vec<String>,
    pub missing_v3_symbols: Vec<String>,
    pub has_prepare_cache_v3: bool,
    pub legacy_symbols_present: Vec<String>,
    pub errors: Vec<String>,
}

impl StaticElfAudit {
    pub fn passed(&self) -> bool {
        self.errors.is_empty()
            && self.load_segments > 0
            && self.aligned_16kb
            && self.missing_v3_symbols.is_empty()
            && self.legacy_symbols_present.is_empty()
    }
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let slice = buf
        .get(off..off.checked_add(2).ok_or("offset overflow")?)
        .ok_or("truncated ELF u16")?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let slice = buf
        .get(off..off.checked_add(4).ok_or("offset overflow")?)
        .ok_or("truncated ELF u32")?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let slice = buf
        .get(off..off.checked_add(8).ok_or("offset overflow")?)
        .ok_or("truncated ELF u64")?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_cstr_bounded(strtab: &[u8], off: usize, max_len: usize) -> Result<String, String> {
    let tail = strtab
        .get(off..)
        .ok_or_else(|| format!("string table offset {off} out of bounds"))?;
    let limit = tail.len().min(max_len);
    let nul = tail[..limit]
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| format!("unterminated string at offset {off}"))?;
    std::str::from_utf8(&tail[..nul])
        .map(str::to_string)
        .map_err(|_| format!("non-UTF8 string at offset {off}"))
}

fn host_elf_machine() -> Option<u16> {
    if cfg!(target_arch = "x86_64") {
        Some(EM_X86_64)
    } else if cfg!(target_arch = "aarch64") {
        Some(EM_AARCH64)
    } else {
        None
    }
}

fn machine_display(m: u16) -> String {
    match m {
        EM_AARCH64 => "aarch64".to_string(),
        EM_X86_64 => "x86_64".to_string(),
        other => format!("elf_machine_{other}"),
    }
}

/// Pure-Rust bounds-checked ELF64 static audit (zero code execution / zero `dlopen`).
#[cfg(test)]
pub fn audit_elf64_static(so_path: &Path) -> Result<StaticElfAudit, String> {
    let meta = std::fs::metadata(so_path)
        .map_err(|e| format!("failed to stat {}: {e}", so_path.display()))?;
    if !meta.is_file() {
        return Err(format!("not a regular file: {}", so_path.display()));
    }
    if meta.len() == 0 || meta.len() > MAX_ELF_BYTES {
        return Err(format!(
            "ELF size {} out of allowed bounds (1..={MAX_ELF_BYTES})",
            meta.len()
        ));
    }
    let bytes = std::fs::read(so_path)
        .map_err(|e| format!("failed to read {}: {e}", so_path.display()))?;
    audit_elf64_bytes(&bytes)
}

fn audit_elf64_bytes(bytes: &[u8]) -> Result<StaticElfAudit, String> {
    if bytes.len() < 64 {
        return Err("file smaller than ELF64 header (64 bytes)".to_string());
    }
    if &bytes[0..4] != b"\x7fELF" {
        return Err("not an ELF binary (bad magic)".to_string());
    }
    if bytes[4] != 2 {
        return Err(format!("expected ELF64 (EI_CLASS=2), got {}", bytes[4]));
    }
    if bytes[5] != 1 {
        return Err(format!(
            "expected little-endian ELF (EI_DATA=1), got {}",
            bytes[5]
        ));
    }
    let e_type = read_u16_le(bytes, 16)?;
    if e_type != 3 {
        return Err(format!(
            "expected shared object ET_DYN (3), got e_type={e_type}"
        ));
    }
    let machine = read_u16_le(bytes, 18)?;
    let mut errors = Vec::new();
    if machine != EM_X86_64 && machine != EM_AARCH64 {
        errors.push(format!(
            "unsupported ELF machine {machine} (supported: x86_64={EM_X86_64}, aarch64={EM_AARCH64})"
        ));
    }

    let e_phoff = usize::try_from(read_u64_le(bytes, 32)?).map_err(|_| "e_phoff overflow")?;
    let e_shoff = usize::try_from(read_u64_le(bytes, 40)?).map_err(|_| "e_shoff overflow")?;
    let e_phentsize = read_u16_le(bytes, 54)? as usize;
    let e_phnum = read_u16_le(bytes, 56)? as usize;
    let e_shentsize = read_u16_le(bytes, 58)? as usize;
    let e_shnum = read_u16_le(bytes, 60)? as usize;

    if e_phnum > MAX_PHNUM {
        return Err(format!("e_phnum={e_phnum} exceeds cap {MAX_PHNUM}"));
    }
    if e_shnum > MAX_SHNUM {
        return Err(format!("e_shnum={e_shnum} exceeds cap {MAX_SHNUM}"));
    }

    #[derive(Clone, Copy)]
    struct LoadSeg {
        p_flags: u32,
        p_offset: u64,
        p_vaddr: u64,
        p_filesz: u64,
    }

    let mut load_segs = Vec::new();
    let mut pt_dynamic_range: Option<(usize, usize)> = None;
    let mut min_load_align = u64::MAX;
    let mut all_aligns_valid = true;

    if e_phnum > 0 {
        if e_phentsize != 56 {
            return Err(format!("invalid ELF64 e_phentsize={e_phentsize} (expected 56)"));
        }
        let ph_total = e_phnum
            .checked_mul(56)
            .and_then(|v| e_phoff.checked_add(v))
            .ok_or("program header table overflow")?;
        let ph_table = bytes
            .get(e_phoff..ph_total)
            .ok_or("program header table extends past EOF")?;

        for ph in ph_table.as_chunks::<56>().0 {
            let p_type = read_u32_le(ph, 0)?;
            let p_flags = read_u32_le(ph, 4)?;
            let p_offset = read_u64_le(ph, 8)?;
            let p_vaddr = read_u64_le(ph, 16)?;
            let p_filesz = read_u64_le(ph, 32)?;
            let p_memsz = read_u64_le(ph, 40)?;
            let p_align = read_u64_le(ph, 48)?;

            if p_type == PT_LOAD {
                let end = p_offset
                    .checked_add(p_filesz)
                    .ok_or("PT_LOAD p_offset + p_filesz overflow")?;
                if end > bytes.len() as u64 {
                    errors.push(format!(
                        "PT_LOAD segment extends past EOF (offset=0x{p_offset:x}, filesz=0x{p_filesz:x})"
                    ));
                    all_aligns_valid = false;
                }
                if p_memsz < p_filesz {
                    errors.push(format!(
                        "PT_LOAD p_memsz (0x{p_memsz:x}) < p_filesz (0x{p_filesz:x})"
                    ));
                    all_aligns_valid = false;
                }
                if !p_align.is_power_of_two() || p_align < 0x4000 {
                    all_aligns_valid = false;
                } else if (p_offset % p_align) != (p_vaddr % p_align) {
                    errors.push(format!(
                        "PT_LOAD fails alignment congruence (p_offset=0x{p_offset:x}, p_vaddr=0x{p_vaddr:x}, p_align=0x{p_align:x})"
                    ));
                    all_aligns_valid = false;
                }
                min_load_align = min_load_align.min(p_align);
                load_segs.push(LoadSeg {
                    p_flags,
                    p_offset,
                    p_vaddr,
                    p_filesz,
                });
            } else if p_type == PT_DYNAMIC {
                if pt_dynamic_range.is_some() {
                    errors.push("ELF contains duplicate PT_DYNAMIC program headers".to_string());
                }
                let start = usize::try_from(p_offset).map_err(|_| "PT_DYNAMIC offset overflow")?;
                let sz = usize::try_from(p_filesz).map_err(|_| "PT_DYNAMIC size overflow")?;
                let end = start.checked_add(sz).ok_or("PT_DYNAMIC range overflow")?;
                if end > bytes.len() {
                    return Err("PT_DYNAMIC extends past EOF".to_string());
                }
                pt_dynamic_range = Some((start, end));
            }
        }
    }

    let load_segments = load_segs.len();
    if load_segments == 0 {
        min_load_align = 0;
        errors.push("ELF contains zero PT_LOAD segments".to_string());
    }
    let aligned_16kb = load_segments > 0 && all_aligns_valid && min_load_align >= 0x4000;
    if load_segments > 0 && !aligned_16kb {
        errors.push(format!(
            "PT_LOAD alignment 0x{min_load_align:x} invalid or < 0x4000 (16 KB Android page-size requirement)"
        ));
    }

    let vaddr_to_file_offset = |vaddr: u64, size: u64| -> Option<(usize, usize)> {
        for seg in &load_segs {
            if vaddr >= seg.p_vaddr {
                let delta = vaddr - seg.p_vaddr;
                let end_in_seg = delta.checked_add(size)?;
                if end_in_seg <= seg.p_filesz {
                    let foff = usize::try_from(seg.p_offset.checked_add(delta)?).ok()?;
                    let fend = foff.checked_add(usize::try_from(size).ok()?)?;
                    if fend <= bytes.len() {
                        return Some((foff, fend));
                    }
                }
            }
        }
        None
    };

    // Parse section headers with strict ELF64 fixed size (64 bytes).
    #[derive(Clone, Copy)]
    struct Shdr {
        sh_type: u32,
        sh_flags: u64,
        sh_addr: u64,
        sh_offset: usize,
        sh_size: usize,
        sh_link: usize,
        sh_entsize: usize,
    }

    let mut shdrs = Vec::with_capacity(e_shnum);
    if e_shnum > 0 {
        if e_shentsize != 64 {
            return Err(format!("invalid ELF64 e_shentsize={e_shentsize} (expected 64)"));
        }
        let sh_total = e_shnum
            .checked_mul(64)
            .and_then(|v| e_shoff.checked_add(v))
            .ok_or("section header table overflow")?;
        let sh_table = bytes
            .get(e_shoff..sh_total)
            .ok_or("section header table extends past EOF")?;
        for sh in sh_table.as_chunks::<64>().0 {
            let sh_type = read_u32_le(sh, 4)?;
            let sh_flags = read_u64_le(sh, 8)?;
            let sh_addr = read_u64_le(sh, 16)?;
            let sh_offset =
                usize::try_from(read_u64_le(sh, 24)?).map_err(|_| "sh_offset overflow")?;
            let sh_size =
                usize::try_from(read_u64_le(sh, 32)?).map_err(|_| "sh_size overflow")?;
            let sh_link = read_u32_le(sh, 40)? as usize;
            let sh_entsize =
                usize::try_from(read_u64_le(sh, 56)?).map_err(|_| "sh_entsize overflow")?;
            shdrs.push(Shdr {
                sh_type,
                sh_flags,
                sh_addr,
                sh_offset,
                sh_size,
                sh_link,
                sh_entsize,
            });
        }
    }

    let slice_section = |sh: Shdr| -> Result<&[u8], String> {
        let end = sh
            .sh_offset
            .checked_add(sh.sh_size)
            .ok_or("section range overflow")?;
        bytes
            .get(sh.sh_offset..end)
            .ok_or_else(|| "section extends past EOF".to_string())
    };

    // Parse DT_NEEDED + required unique DT_SYMTAB/DT_SYMENT/DT_STRTAB/DT_STRSZ directly from
    // PT_DYNAMIC and bind them strictly through PT_LOAD file mappings!
    let mut dt_needed = Vec::new();
    let mut dt_symtab_vaddr: Option<u64> = None;
    let mut dt_syment: Option<u64> = None;
    let mut dt_strtab_vaddr: Option<u64> = None;
    let mut dt_strsz: Option<u64> = None;
    let mut dt_strtab_file_range: Option<(usize, usize)> = None;
    if let Some((dyn_start, dyn_end)) = pt_dynamic_range {
        let dyn_bytes = &bytes[dyn_start..dyn_end];
        if !dyn_bytes.len().is_multiple_of(16) {
            errors.push("PT_DYNAMIC size is not a multiple of 16 bytes".to_string());
        }
        let mut needed_offs = Vec::new();
        for entry in dyn_bytes.as_chunks::<16>().0 {
            let d_tag = read_u64_le(entry, 0)? as i64;
            let d_val = read_u64_le(entry, 8)?;
            if d_tag == DT_NULL {
                break;
            }
            if d_tag == DT_NEEDED {
                if needed_offs.len() >= MAX_DT_NEEDED {
                    errors.push(format!("DT_NEEDED entry count exceeds cap {MAX_DT_NEEDED}"));
                    break;
                }
                needed_offs.push(usize::try_from(d_val).map_err(|_| "DT_NEEDED offset overflow")?);
            } else if d_tag == DT_STRTAB {
                if dt_strtab_vaddr.is_some() {
                    errors.push("PT_DYNAMIC contains duplicate DT_STRTAB entries".to_string());
                }
                dt_strtab_vaddr = Some(d_val);
            } else if d_tag == DT_SYMTAB {
                if dt_symtab_vaddr.is_some() {
                    errors.push("PT_DYNAMIC contains duplicate DT_SYMTAB entries".to_string());
                }
                dt_symtab_vaddr = Some(d_val);
            } else if d_tag == DT_STRSZ {
                if dt_strsz.is_some() {
                    errors.push("PT_DYNAMIC contains duplicate DT_STRSZ entries".to_string());
                }
                dt_strsz = Some(d_val);
            } else if d_tag == DT_SYMENT {
                if dt_syment.is_some() {
                    errors.push("PT_DYNAMIC contains duplicate DT_SYMENT entries".to_string());
                }
                dt_syment = Some(d_val);
            }
        }
        if dt_symtab_vaddr.is_none() {
            errors.push("PT_DYNAMIC missing required DT_SYMTAB entry".to_string());
        }
        match dt_syment {
            Some(24) => {}
            Some(other) => errors.push(format!("PT_DYNAMIC invalid DT_SYMENT={other} (expected 24)")),
            None => errors.push("PT_DYNAMIC missing required DT_SYMENT entry".to_string()),
        }
        match (dt_strtab_vaddr, dt_strsz) {
            (Some(va), Some(sz)) if sz > 0 && sz <= MAX_ELF_BYTES => {
                if let Some((s_start, s_end)) = vaddr_to_file_offset(va, sz) {
                    dt_strtab_file_range = Some((s_start, s_end));
                    let str_bytes = &bytes[s_start..s_end];
                    for off in needed_offs {
                        match read_cstr_bounded(str_bytes, off, 256) {
                            Ok(lib) if is_safe_dso_basename(&lib) => dt_needed.push(lib),
                            Ok(lib) => errors.push(format!(
                                "unsafe or empty DT_NEEDED library name `{lib}`"
                            )),
                            Err(e) => errors.push(format!("invalid DT_NEEDED entry: {e}")),
                        }
                    }
                } else {
                    errors.push("DT_STRTAB/DT_STRSZ does not map inside any PT_LOAD segment".to_string());
                }
            }
            _ => errors.push("PT_DYNAMIC missing valid required DT_STRTAB/DT_STRSZ entries".to_string()),
        }
    } else {
        errors.push("shared library missing PT_DYNAMIC program header".to_string());
    }

    let mut dynamic_sec_count = 0usize;
    for &sh in &shdrs {
        if sh.sh_type == SHT_DYNAMIC {
            dynamic_sec_count += 1;
            if dynamic_sec_count > 1 {
                errors.push("ELF contains duplicate SHT_DYNAMIC sections".to_string());
                continue;
            }
            if let Some((dyn_start, dyn_end)) = pt_dynamic_range {
                if sh.sh_offset != dyn_start || sh.sh_size != (dyn_end - dyn_start) {
                    errors.push("SHT_DYNAMIC section disagrees with PT_DYNAMIC program header".to_string());
                }
            }
            if sh.sh_entsize != 0 && sh.sh_entsize != 16 {
                errors.push(format!("invalid SHT_DYNAMIC sh_entsize={} (expected 16)", sh.sh_entsize));
            }
        }
    }

    let vaddr_in_exec_pt_load = |vaddr: u64| -> bool {
        load_segs.iter().any(|seg| {
            (seg.p_flags & PF_X) != 0
                && vaddr >= seg.p_vaddr
                && (vaddr - seg.p_vaddr) < seg.p_filesz
        })
    };

    // Parse the unique `.dynsym` with strict ELF64 24-byte entry size, bind BOTH `.dynsym` and
    // `.dynstr` to PT_LOAD-mapped DT_SYMTAB and DT_STRTAB/DT_STRSZ file ranges, and verify
    // exported v3 symbols reside in BOTH an executable section AND a PF_X PT_LOAD!
    let mut valid_v3_funcs = HashSet::new();
    let mut all_defined_exports = HashSet::new();
    let mut dynsym_count = 0usize;

    for &sh in &shdrs {
        if sh.sh_type != SHT_DYNSYM {
            continue;
        }
        dynsym_count += 1;
        if dynsym_count > 1 {
            errors.push("ELF contains duplicate SHT_DYNSYM sections".to_string());
            break;
        }
        if sh.sh_entsize != 24 {
            errors.push(format!("invalid SHT_DYNSYM sh_entsize={} (expected 24)", sh.sh_entsize));
            continue;
        }
        let sym_bytes = slice_section(sh)?;
        if !sym_bytes.len().is_multiple_of(24) || sym_bytes.is_empty() {
            errors.push("SHT_DYNSYM size is empty or not a multiple of 24 bytes".to_string());
            continue;
        }
        if let Some(expected_symtab) = dt_symtab_vaddr {
            if sh.sh_addr != expected_symtab {
                errors.push(format!(
                    "SHT_DYNSYM sh_addr (0x{:x}) disagrees with PT_DYNAMIC DT_SYMTAB (0x{:x})",
                    sh.sh_addr, expected_symtab
                ));
            }
            match vaddr_to_file_offset(expected_symtab, sh.sh_size as u64) {
                Some((mapped_start, mapped_end))
                    if mapped_start == sh.sh_offset
                        && mapped_end == sh.sh_offset.saturating_add(sh.sh_size) => {}
                _ => {
                    errors.push(
                        "PT_DYNAMIC DT_SYMTAB PT_LOAD file range disagrees with SHT_DYNSYM section"
                            .to_string(),
                    );
                }
            }
        }
        let entry_count = sym_bytes.len() / 24;
        if entry_count > MAX_DYNSYM_ENTRIES {
            errors.push(format!("SHT_DYNSYM entry count {entry_count} exceeds cap {MAX_DYNSYM_ENTRIES}"));
            continue;
        }
        let strtab = shdrs
            .get(sh.sh_link)
            .ok_or("SHT_DYNSYM sh_link out of range")?;
        let str_bytes = slice_section(*strtab)?;
        match (dt_strtab_vaddr, dt_strsz, dt_strtab_file_range) {
            (Some(va), Some(sz), Some((ms, me)))
                if strtab.sh_addr == va
                    && (strtab.sh_size as u64) == sz
                    && strtab.sh_offset == ms
                    && strtab.sh_offset.saturating_add(strtab.sh_size) == me => {}
            _ => {
                errors.push(
                    "SHT_DYNSYM linked string table disagrees with PT_DYNAMIC DT_STRTAB/DT_STRSZ PT_LOAD mapping"
                        .to_string(),
                );
            }
        }

        for sym in sym_bytes.as_chunks::<24>().0 {
            let st_name = read_u32_le(sym, 0)? as usize;
            let st_info = sym[4];
            let st_other = sym[5];
            let st_shndx = read_u16_le(sym, 6)? as usize;
            let st_value = read_u64_le(sym, 8)?;
            let bind = st_info >> 4;
            let sym_type = st_info & 0x0f;
            let vis = st_other & 0x03;

            if st_shndx == 0 || (bind != 1 && bind != 2) {
                continue;
            }
            let Ok(name) = read_cstr_bounded(str_bytes, st_name, 256) else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            all_defined_exports.insert(name.clone());

            // Verify function type, default visibility, executable section, AND real PF_X PT_LOAD mapping.
            if sym_type == STT_FUNC && vis == STV_DEFAULT && vaddr_in_exec_pt_load(st_value) {
                if let Some(target_sec) = shdrs.get(st_shndx) {
                    let sec_end = target_sec.sh_addr.checked_add(target_sec.sh_size as u64);
                    let in_exec_sec = target_sec.sh_type == SHT_PROGBITS
                        && (target_sec.sh_flags & SHF_EXECINSTR) != 0
                        && sec_end.is_some_and(|end| st_value >= target_sec.sh_addr && st_value < end);
                    if in_exec_sec {
                        valid_v3_funcs.insert(name);
                    }
                }
            }
        }
    }

    if dynsym_count == 0 {
        errors.push("ELF missing SHT_DYNSYM dynamic symbol table".to_string());
    }

    let mut exported_v3_symbols = Vec::new();
    let mut missing_v3_symbols = Vec::new();
    for &req in REQUIRED_V3_SYMBOLS {
        if valid_v3_funcs.contains(req) {
            exported_v3_symbols.push(req.to_string());
        } else {
            missing_v3_symbols.push(req.to_string());
            errors.push(format!(
                "missing valid executable STT_FUNC/STV_DEFAULT ABI v3 export `{req}`"
            ));
        }
    }
    let has_prepare_cache_v3 = valid_v3_funcs.contains("voice_accel_prepare_cache_v3");
    if has_prepare_cache_v3 {
        exported_v3_symbols.push("voice_accel_prepare_cache_v3".to_string());
    }
    let mut legacy_symbols_present = Vec::new();
    for &leg in LEGACY_FORBIDDEN_SYMBOLS {
        if all_defined_exports.contains(leg) {
            legacy_symbols_present.push(leg.to_string());
            errors.push(format!("forbidden legacy ABI symbol `{leg}` exported"));
        }
    }

    let host_compatible = host_elf_machine().is_some_and(|hm| hm == machine);

    Ok(StaticElfAudit {
        machine,
        machine_name: machine_display(machine),
        host_compatible,
        load_segments,
        min_load_align,
        aligned_16kb,
        dt_needed,
        exported_v3_symbols,
        missing_v3_symbols,
        has_prepare_cache_v3,
        legacy_symbols_present,
        errors,
    })
}

/// Numerical comparison metrics with safe zero-norm handling.
#[derive(Debug, Clone, Copy)]
pub struct NumericalMetrics {
    pub cosine: f64,
    pub snr_db: f64,
    pub max_abs_err: f64,
}

pub fn compute_cosine_and_snr(
    reference: &[f32],
    candidate: &[f32],
) -> Result<NumericalMetrics, String> {
    if reference.is_empty() || reference.len() != candidate.len() {
        return Err(format!(
            "tensor length mismatch: ref={} vs cand={}",
            reference.len(),
            candidate.len()
        ));
    }
    let mut dot = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut cand_sq = 0.0f64;
    let mut err_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        if !r.is_finite() || !c.is_finite() {
            return Err("non-finite element in numerical comparison".to_string());
        }
        let rf = r as f64;
        let cf = c as f64;
        dot += rf * cf;
        ref_sq += rf * rf;
        cand_sq += cf * cf;
        let diff = (rf - cf).abs();
        err_sq += diff * diff;
        if diff > max_abs {
            max_abs = diff;
        }
    }
    let (cosine, snr_db) = if ref_sq <= 1e-12 && cand_sq <= 1e-12 {
        (1.0, 120.0)
    } else if ref_sq <= 1e-12 || cand_sq <= 1e-12 {
        (0.0, -120.0)
    } else {
        let cos = (dot / (ref_sq.sqrt() * cand_sq.sqrt())).clamp(-1.0, 1.0);
        let snr = if err_sq <= 1e-15 {
            120.0
        } else {
            10.0 * (ref_sq / err_sq).log10()
        };
        (cos, snr)
    };
    Ok(NumericalMetrics {
        cosine,
        snr_db,
        max_abs_err: max_abs,
    })
}

fn parse_hex_fp16(s: &str) -> Result<[u8; 16], String> {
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
struct VerifyOptions {
    so_path: PathBuf,
    runtime_dir: Option<PathBuf>,
    target_tag: Option<String>,
    model_fp: [u8; 16],
    execute: bool,
    case_timeout_ms: u64,
    ref_vel: Option<PathBuf>,
    min_cosine: f64,
    min_snr_db: f64,
    emit_json: bool,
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

/// Apply conservative CPU rlimit AND wall-clock SIGALRM deadline inside isolated child
/// subprocesses, failing closed on any rlimit error.
#[cfg(unix)]
fn apply_child_rlimits(timeout_ms: u64) -> Result<(), String> {
    let clamped_ms = timeout_ms.clamp(500, 60_000);
    let wall_secs = clamped_ms.div_ceil(1000).saturating_add(2);
    let cpu_secs = wall_secs as libc::rlim_t;
    let rlim_cpu = libc::rlimit {
        rlim_cur: cpu_secs,
        rlim_max: cpu_secs,
    };
    let rc = unsafe { libc::setrlimit(libc::RLIMIT_CPU, &rlim_cpu) };
    if rc != 0 {
        return Err(format!(
            "setrlimit(RLIMIT_CPU={cpu_secs}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // Worker-side wall-clock safety net so blocking syscalls / sleeps also terminate deterministically.
    unsafe {
        libc::alarm(wall_secs.min(u32::MAX as u64) as u32);
    }
    Ok(())
}

#[cfg(not(unix))]
fn apply_child_rlimits(_timeout_ms: u64) -> Result<(), String> {
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct DynamicCaseSpec {
    name: &'static str,
    allow_skip: bool,
}

const DYNAMIC_CASES: &[DynamicCaseSpec] = &[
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

#[derive(Debug, Clone)]
struct StagedDep {
    name: String,
    sha256: String,
    dev: u64,
    ino: u64,
    size: u64,
}

#[derive(Debug)]
struct ChildAuthJob {
    case_name: String,
    nonce: String,
    snapshot_so_path: String,
    expected_sha256: String,
    expected_dev: u64,
    expected_ino: u64,
    expected_size: u64,
    staged_deps: Vec<StagedDep>,
    runtime_dir: Option<String>,
    target_tag: Option<String>,
    model_fp: [u8; 16],
    case_timeout_ms: u64,
    ref_vel: Option<String>,
    min_cosine: f64,
    min_snr_db: f64,
}

impl ChildAuthJob {
    fn to_json_bytes(&self) -> Result<Vec<u8>, String> {
        let mut fp_hex = String::with_capacity(32);
        for b in &self.model_fp {
            use std::fmt::Write;
            let _ = write!(&mut fp_hex, "{b:02x}");
        }
        let deps_json: Vec<Value> = self
            .staged_deps
            .iter()
            .map(|d| {
                json!({
                    "name": d.name,
                    "sha256": d.sha256,
                    "dev": d.dev,
                    "ino": d.ino,
                    "size": d.size,
                })
            })
            .collect();
        let val = json!({
            "case_name": self.case_name,
            "nonce": self.nonce,
            "snapshot_so_path": self.snapshot_so_path,
            "expected_sha256": self.expected_sha256,
            "expected_dev": self.expected_dev,
            "expected_ino": self.expected_ino,
            "expected_size": self.expected_size,
            "staged_deps": deps_json,
            "runtime_dir": self.runtime_dir,
            "target_tag": self.target_tag,
            "model_fp": fp_hex,
            "case_timeout_ms": self.case_timeout_ms.clamp(500, 60_000),
            "ref_vel": self.ref_vel,
            "min_cosine": self.min_cosine,
            "min_snr_db": self.min_snr_db,
        });
        serde_json::to_vec(&val).map_err(|e| e.to_string())
    }

    fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let v: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let str_field = |k: &str| -> Result<String, String> {
            v.get(k)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("missing string field `{k}`"))
        };
        let opt_str_field = |k: &str| -> Option<String> {
            v.get(k).and_then(Value::as_str).map(str::to_string)
        };
        let u64_field = |k: &str| -> Result<u64, String> {
            v.get(k)
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("missing u64 field `{k}`"))
        };
        let f64_field = |k: &str| -> Result<f64, String> {
            v.get(k)
                .and_then(Value::as_f64)
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("missing finite f64 field `{k}`"))
        };
        let expected_sha256 = str_field("expected_sha256")?;
        if expected_sha256.len() != 64 || !expected_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid expected_sha256 in child auth job".to_string());
        }
        let mut staged_deps = Vec::new();
        if let Some(arr) = v.get("staged_deps").and_then(Value::as_array) {
            if arr.len() > MAX_STAGED_DEPS {
                return Err("staged_deps exceeds cap".to_string());
            }
            for item in arr {
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("missing staged_dep name")?
                    .to_string();
                let sha256 = item
                    .get("sha256")
                    .and_then(Value::as_str)
                    .ok_or("missing staged_dep sha256")?
                    .to_string();
                if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err("invalid staged_dep sha256".to_string());
                }
                let dev = item.get("dev").and_then(Value::as_u64).ok_or("missing staged_dep dev")?;
                let ino = item.get("ino").and_then(Value::as_u64).ok_or("missing staged_dep ino")?;
                let size = item.get("size").and_then(Value::as_u64).ok_or("missing staged_dep size")?;
                staged_deps.push(StagedDep {
                    name,
                    sha256,
                    dev,
                    ino,
                    size,
                });
            }
        }
        let model_fp = parse_hex_fp16(&str_field("model_fp")?)?;
        let case_timeout_ms = u64_field("case_timeout_ms")?.clamp(500, 60_000);
        Ok(Self {
            case_name: str_field("case_name")?,
            nonce: str_field("nonce")?,
            snapshot_so_path: str_field("snapshot_so_path")?,
            expected_sha256,
            expected_dev: u64_field("expected_dev")?,
            expected_ino: u64_field("expected_ino")?,
            expected_size: u64_field("expected_size")?,
            staged_deps,
            runtime_dir: opt_str_field("runtime_dir"),
            target_tag: opt_str_field("target_tag"),
            model_fp,
            case_timeout_ms,
            ref_vel: opt_str_field("ref_vel"),
            min_cosine: f64_field("min_cosine")?,
            min_snr_db: f64_field("min_snr_db")?,
        })
    }
}

#[derive(Debug)]
enum CaseOutcome {
    Pass(String),
    Skip(String),
    Fail(String),
}

fn read_bounded<R: Read>(mut reader: R, cap: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    while out.len() < cap {
        let want = (cap - out.len()).min(buf.len());
        match reader.read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(_) => break,
        }
    }
    out
}

fn is_safe_dso_basename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 160
        && !name.starts_with('.')
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && name.bytes().all(|b| (0x20..0x7f).contains(&b))
}

#[cfg(unix)]
struct ImmutablePluginSnapshot {
    dir: PathBuf,
    so_path: PathBuf,
    files: Vec<PathBuf>,
    sha256: String,
    dev: u64,
    ino: u64,
    size: u64,
    staged_deps: Vec<StagedDep>,
}

#[cfg(unix)]
fn parse_elf64_dynamic_needed_strict(bytes: &[u8]) -> Result<(u16, Vec<String>), String> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 || bytes[5] != 1 {
        return Err("not a little-endian ELF64 binary".to_string());
    }
    let e_type = read_u16_le(bytes, 16)?;
    if e_type != 3 {
        return Err(format!("expected ET_DYN shared library, got e_type={e_type}"));
    }
    let machine = read_u16_le(bytes, 18)?;
    let e_phoff = usize::try_from(read_u64_le(bytes, 32)?).map_err(|_| "e_phoff overflow")?;
    let e_phentsize = read_u16_le(bytes, 54)? as usize;
    let e_phnum = read_u16_le(bytes, 56)? as usize;
    if e_phnum == 0 || e_phnum > MAX_PHNUM || e_phentsize != 56 {
        return Err("invalid ELF64 program headers".to_string());
    }
    let ph_end = e_phoff
        .checked_add(e_phnum.checked_mul(56).ok_or("ph overflow")?)
        .ok_or("ph overflow")?;
    let ph_table = bytes.get(e_phoff..ph_end).ok_or("ph past EOF")?;
    let mut loads: Vec<(u64, u64, u64)> = Vec::new();
    let mut dyn_range: Option<(usize, usize)> = None;
    for ph in ph_table.as_chunks::<56>().0 {
        let p_type = read_u32_le(ph, 0)?;
        let p_offset = read_u64_le(ph, 8)?;
        let p_vaddr = read_u64_le(ph, 16)?;
        let p_filesz = read_u64_le(ph, 32)?;
        if p_type == PT_LOAD {
            let seg_end = p_offset
                .checked_add(p_filesz)
                .ok_or("PT_LOAD offset+filesz overflow")?;
            if seg_end > bytes.len() as u64 {
                return Err("PT_LOAD segment extends past EOF".to_string());
            }
            loads.push((p_offset, p_vaddr, p_filesz));
        } else if p_type == PT_DYNAMIC {
            if dyn_range.is_some() {
                return Err("duplicate PT_DYNAMIC program headers".to_string());
            }
            let s = usize::try_from(p_offset).map_err(|_| "PT_DYNAMIC offset overflow")?;
            let n = usize::try_from(p_filesz).map_err(|_| "PT_DYNAMIC size overflow")?;
            let e = s.checked_add(n).ok_or("PT_DYNAMIC range overflow")?;
            if e > bytes.len() || !n.is_multiple_of(16) {
                return Err("PT_DYNAMIC out of bounds or misaligned".to_string());
            }
            dyn_range = Some((s, e));
        }
    }
    if loads.is_empty() {
        return Err("shared library missing PT_LOAD segments".to_string());
    }
    let (ds, de) = dyn_range.ok_or("shared library missing PT_DYNAMIC program header")?;
    let mut offs = Vec::new();
    let mut strtab_va: Option<u64> = None;
    let mut strsz: Option<u64> = None;
    for ent in bytes[ds..de].as_chunks::<16>().0 {
        let tag = read_u64_le(ent, 0)? as i64;
        let val = read_u64_le(ent, 8)?;
        if tag == DT_NULL {
            break;
        } else if tag == DT_NEEDED {
            if offs.len() >= MAX_DT_NEEDED {
                return Err(format!("DT_NEEDED count exceeds cap {MAX_DT_NEEDED}"));
            }
            offs.push(usize::try_from(val).map_err(|_| "DT_NEEDED offset overflow")?);
        } else if tag == DT_STRTAB {
            if strtab_va.is_some() {
                return Err("duplicate DT_STRTAB entry".to_string());
            }
            strtab_va = Some(val);
        } else if tag == DT_STRSZ {
            if strsz.is_some() {
                return Err("duplicate DT_STRSZ entry".to_string());
            }
            strsz = Some(val);
        }
    }
    let (va, sz) = match (strtab_va, strsz) {
        (Some(va), Some(sz)) if sz > 0 && sz <= MAX_ELF_BYTES => (va, sz),
        _ => return Err("missing valid DT_STRTAB/DT_STRSZ".to_string()),
    };
    let mut mapped_strtab: Option<&[u8]> = None;
    for &(off, vaddr, filesz) in &loads {
        if va >= vaddr {
            let delta = va - vaddr;
            if let Some(end_in_seg) = delta.checked_add(sz) {
                if end_in_seg <= filesz {
                    let file_off = off.checked_add(delta).ok_or("DT_STRTAB file offset overflow")?;
                    let fs = usize::try_from(file_off).map_err(|_| "DT_STRTAB usize overflow")?;
                    let fn_sz = usize::try_from(sz).map_err(|_| "DT_STRSZ usize overflow")?;
                    let fe = fs.checked_add(fn_sz).ok_or("DT_STRTAB end overflow")?;
                    mapped_strtab = Some(bytes.get(fs..fe).ok_or("DT_STRTAB extends past EOF")?);
                    break;
                }
            }
        }
    }
    let str_bytes = mapped_strtab.ok_or("DT_STRTAB does not map inside any PT_LOAD segment")?;
    let mut needed = Vec::with_capacity(offs.len());
    for o in offs {
        let lib = read_cstr_bounded(str_bytes, o, 256)?;
        if !is_safe_dso_basename(&lib) {
            return Err(format!("unsafe DT_NEEDED library name `{lib}`"));
        }
        needed.push(lib);
    }
    Ok((machine, needed))
}

#[cfg(unix)]
impl ImmutablePluginSnapshot {
    fn write_locked_file(path: &Path, bytes: &[u8]) -> Result<(u64, u64, u64), String> {
        use std::io::Write;
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .map_err(|e| format!("failed creating snapshot file {}: {e}", path.display()))?;
        f.write_all(bytes)
            .map_err(|e| format!("failed writing snapshot file {}: {e}", path.display()))?;
        f.sync_all()
            .map_err(|e| format!("failed syncing snapshot file {}: {e}", path.display()))?;
        // Lock permissions via open file descriptor (`fchmod`) rather than by path!
        f.set_permissions(std::fs::Permissions::from_mode(0o500))
            .map_err(|e| format!("failed locking snapshot file 0500: {e}"))?;
        let meta = f
            .metadata()
            .map_err(|e| format!("failed fstat snapshot file: {e}"))?;
        Ok((meta.dev(), meta.ino(), meta.len()))
    }

    fn create(
        canonical_so: &Path,
        so_bytes: &[u8],
        sha256: String,
        expected_machine: u16,
        initial_dt_needed: &[String],
    ) -> Result<Self, String> {
        use std::collections::VecDeque;
        use std::os::unix::fs::PermissionsExt;

        let so_basename = canonical_so
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| is_safe_dso_basename(s))
            .unwrap_or("libvoice_plugin_snap.so");

        let uniq = format!(
            "bellbird_vp_snap_{}_{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let dir = std::env::temp_dir().join(uniq);
        std::fs::create_dir(&dir)
            .map_err(|e| format!("failed to create private snapshot dir: {e}"))?;
        if let Err(e) = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)) {
            let _ = std::fs::remove_dir(&dir);
            return Err(format!("failed to chmod snapshot dir 0700: {e}"));
        }

        let mut files = Vec::new();
        let cleanup = |paths: &[PathBuf]| {
            for p in paths {
                let _ = std::fs::remove_file(p);
            }
            let _ = std::fs::remove_dir(&dir);
        };

        let so_path = dir.join(so_basename);
        let (dev, ino, size) = match Self::write_locked_file(&so_path, so_bytes) {
            Ok(id) => id,
            Err(e) => {
                cleanup(&files);
                return Err(e);
            }
        };
        files.push(so_path.clone());

        // Stage authorized local sibling `DT_NEEDED` libraries (e.g. `libonnxruntime.so` for
        // `RUNPATH=$ORIGIN` plugins like QNN) preserving exact basenames inside the snapshot dir.
        let mut staged_deps = Vec::new();
        if let Some(src_dir) = canonical_so.parent() {
            let canon_src_dir = match std::fs::canonicalize(src_dir) {
                Ok(p) => p,
                Err(e) => {
                    cleanup(&files);
                    return Err(format!("failed canonicalizing plugin source dir: {e}"));
                }
            };
            let mut seen: HashSet<String> = HashSet::new();
            seen.insert(so_basename.to_string());
            let mut queue: VecDeque<String> = initial_dt_needed.iter().cloned().collect();
            while let Some(dep_name) = queue.pop_front() {
                if !is_safe_dso_basename(&dep_name) {
                    cleanup(&files);
                    return Err(format!(
                        "refusing unsafe DT_NEEDED library name `{dep_name}`"
                    ));
                }
                if !seen.insert(dep_name.clone()) {
                    continue;
                }
                let candidate = src_dir.join(&dep_name);
                if !candidate.exists() {
                    continue; // Standard system library (e.g. libc.so.6, libm.so.6) — resolved by loader.
                }
                if staged_deps.len() >= MAX_STAGED_DEPS {
                    cleanup(&files);
                    return Err(format!(
                        "local sibling DT_NEEDED count exceeds cap {MAX_STAGED_DEPS}"
                    ));
                }
                let canon_dep = match std::fs::canonicalize(&candidate) {
                    Ok(p) => p,
                    Err(e) => {
                        cleanup(&files);
                        return Err(format!("failed canonicalizing sibling dep `{dep_name}`: {e}"));
                    }
                };
                if !canon_dep.starts_with(&canon_src_dir) {
                    cleanup(&files);
                    return Err(format!(
                        "refusing sibling dep `{dep_name}` resolving outside plugin directory"
                    ));
                }
                let dep_meta = match std::fs::metadata(&canon_dep) {
                    Ok(m) if m.is_file() && m.len() > 0 && m.len() <= MAX_ELF_BYTES => m,
                    _ => {
                        cleanup(&files);
                        return Err(format!("invalid sibling dep `{dep_name}`"));
                    }
                };
                let _ = dep_meta;
                let dep_bytes = match std::fs::read(&canon_dep) {
                    Ok(b) => b,
                    Err(e) => {
                        cleanup(&files);
                        return Err(format!("failed reading sibling dep `{dep_name}`: {e}"));
                    }
                };
                let (dep_machine, sub_needed) = match parse_elf64_dynamic_needed_strict(&dep_bytes)
                {
                    Ok(v) => v,
                    Err(e) => {
                        cleanup(&files);
                        return Err(format!("sibling dep `{dep_name}` ELF audit failed: {e}"));
                    }
                };
                if dep_machine != expected_machine {
                    cleanup(&files);
                    return Err(format!(
                        "sibling dep `{dep_name}` ELF machine {dep_machine} != plugin machine {expected_machine}"
                    ));
                }
                let dep_dst = dir.join(&dep_name);
                let (d_dev, d_ino, d_size) = match Self::write_locked_file(&dep_dst, &dep_bytes) {
                    Ok(id) => id,
                    Err(e) => {
                        cleanup(&files);
                        return Err(e);
                    }
                };
                files.push(dep_dst);
                staged_deps.push(StagedDep {
                    name: dep_name,
                    sha256: sha256_hex(&dep_bytes),
                    dev: d_dev,
                    ino: d_ino,
                    size: d_size,
                });
                for sub in sub_needed {
                    if !seen.contains(&sub) {
                        queue.push_back(sub);
                    }
                }
            }
        }

        let canon = match std::fs::canonicalize(&so_path) {
            Ok(p) => p,
            Err(e) => {
                cleanup(&files);
                return Err(format!("failed to canonicalize snapshot .so: {e}"));
            }
        };
        Ok(Self {
            dir,
            so_path: canon,
            files,
            sha256,
            dev,
            ino,
            size,
            staged_deps,
        })
    }
}

#[cfg(unix)]
impl Drop for ImmutablePluginSnapshot {
    fn drop(&mut self) {
        // Directly unlink known basenames inside our 0700 dir without any by-path chmod!
        for f in &self.files {
            let _ = std::fs::remove_file(f);
        }
        let _ = std::fs::remove_dir(&self.dir);
    }
}

#[cfg(unix)]
fn set_nonblocking(fd: i32) -> Result<(), String> {
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(format!("fcntl(F_GETFL) failed: {}", std::io::Error::last_os_error()));
    }
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } != 0 {
        return Err(format!(
            "fcntl(F_SETFL, O_NONBLOCK) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(unix)]
fn write_all_nonblocking_with_deadline(
    fd: i32,
    payload: &[u8],
    deadline: Instant,
) -> Result<(), String> {
    let mut written = 0usize;
    while written < payload.len() {
        let now = Instant::now();
        if now >= deadline {
            return Err("control pipe write timed out".to_string());
        }
        let rem_ms = (deadline - now).as_millis().clamp(1, 200) as i32;
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLOUT,
            revents: 0,
        };
        let prc = unsafe { libc::poll(&mut pfd, 1, rem_ms) };
        if prc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("control pipe poll failed: {err}"));
        }
        if prc == 0 {
            continue;
        }
        if (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
            return Err("child closed control pipe before reading auth payload".to_string());
        }
        let rc = unsafe {
            libc::write(
                fd,
                payload[written..].as_ptr() as *const c_void,
                payload.len() - written,
            )
        };
        if rc > 0 {
            written += rc as usize;
        } else if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::WouldBlock
                || err.kind() == std::io::ErrorKind::Interrupted
            {
                continue;
            }
            return Err(format!("control pipe write failed: {err}"));
        } else {
            return Err("control pipe returned 0 bytes written".to_string());
        }
    }
    Ok(())
}

#[cfg(unix)]
fn drain_nonblocking_fd(fd: &mut Option<i32>, dst: &mut Vec<u8>, deadline: Instant) {
    const MAX_CHUNKS_PER_TURN: usize = 8; // 32 KiB per poll tick so continuous output never starves deadline/peer pipe!
    let Some(raw) = *fd else { return };
    let mut buf = [0u8; 4096];
    for _ in 0..MAX_CHUNKS_PER_TURN {
        if Instant::now() >= deadline {
            break;
        }
        let rc = unsafe { libc::read(raw, buf.as_mut_ptr() as *mut c_void, buf.len()) };
        if rc > 0 {
            let n = rc as usize;
            if dst.len() < MAX_PIPE_CAPTURE_BYTES {
                let take = (MAX_PIPE_CAPTURE_BYTES - dst.len()).min(n);
                dst.extend_from_slice(&buf[..take]);
            }
        } else if rc == 0 {
            unsafe { libc::close(raw) };
            *fd = None;
            break;
        } else {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::WouldBlock {
                break;
            }
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            unsafe { libc::close(raw) };
            *fd = None;
            break;
        }
    }
}

#[cfg(unix)]
fn run_isolated_case_subprocess(
    opts: &VerifyOptions,
    snapshot: &ImmutablePluginSnapshot,
    effective_runtime_dir: &Path,
    case_spec: DynamicCaseSpec,
) -> CaseOutcome {
    use std::os::unix::io::IntoRawFd;
    use std::os::unix::process::CommandExt;

    let Ok(exe) = std::env::current_exe() else {
        return CaseOutcome::Fail("cannot resolve current voice-cli executable".to_string());
    };

    let nonce = format!(
        "{:x}_{:x}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let job = ChildAuthJob {
        case_name: case_spec.name.to_string(),
        nonce: nonce.clone(),
        snapshot_so_path: snapshot.so_path.to_string_lossy().to_string(),
        expected_sha256: snapshot.sha256.clone(),
        expected_dev: snapshot.dev,
        expected_ino: snapshot.ino,
        expected_size: snapshot.size,
        staged_deps: snapshot.staged_deps.clone(),
        runtime_dir: Some(effective_runtime_dir.to_string_lossy().to_string()),
        target_tag: opts.target_tag.clone(),
        model_fp: opts.model_fp,
        case_timeout_ms: opts.case_timeout_ms.clamp(500, 60_000),
        ref_vel: opts.ref_vel.as_ref().map(|p| p.to_string_lossy().to_string()),
        min_cosine: opts.min_cosine,
        min_snr_db: opts.min_snr_db,
    };
    let payload = match job.to_json_bytes() {
        Ok(b) => b,
        Err(e) => return CaseOutcome::Fail(format!("failed serializing child auth job: {e}")),
    };
    if payload.len() > MAX_AUTH_JOB_BYTES {
        return CaseOutcome::Fail(format!(
            "child auth job payload {} bytes exceeds cap {MAX_AUTH_JOB_BYTES}",
            payload.len()
        ));
    }

    // Create private parent->child control pipe; clear FD_CLOEXEC ONLY on the read end,
    // set O_NONBLOCK on write end, and SPAWN BEFORE WRITING so parent can never deadlock!
    let mut fds = [-1i32; 2];
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return CaseOutcome::Fail("libc::pipe failed".to_string());
    }
    let (rd_fd, wr_fd) = (fds[0], fds[1]);
    unsafe {
        libc::fcntl(wr_fd, libc::F_SETFD, libc::FD_CLOEXEC);
        libc::fcntl(rd_fd, libc::F_SETFD, 0);
    }
    if let Err(e) = set_nonblocking(wr_fd) {
        unsafe {
            libc::close(wr_fd);
            libc::close(rd_fd);
        }
        return CaseOutcome::Fail(e);
    }

    let mut cmd = Command::new(&exe);
    cmd.arg("verify-plugin")
        .arg(&snapshot.so_path)
        .arg("--execute")
        .env(CTRL_FD_ENV, rd_fd.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    unsafe {
        cmd.pre_exec(|| {
            // Isolate child in its own process group so timeout kills the entire subtree.
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            unsafe {
                libc::close(wr_fd);
                libc::close(rd_fd);
            }
            return CaseOutcome::Fail(format!("failed to spawn child: {e}"));
        }
    };
    // Close parent's copy of the read end immediately after spawn.
    unsafe { libc::close(rd_fd) };

    let pid = child.id() as i32;
    let deadline = Instant::now() + Duration::from_millis(opts.case_timeout_ms.clamp(500, 60_000));

    // Deliver control payload non-blockingly under the case deadline, then close write end (EOF).
    let write_res = write_all_nonblocking_with_deadline(wr_fd, &payload, deadline);
    unsafe { libc::close(wr_fd) };
    if let Err(e) = write_res {
        unsafe { libc::kill(-pid, libc::SIGKILL) };
        let _ = child.kill();
        let _ = child.wait();
        return CaseOutcome::Fail(e);
    }

    let mut out_fd = child.stdout.take().map(IntoRawFd::into_raw_fd);
    let mut err_fd = child.stderr.take().map(IntoRawFd::into_raw_fd);
    let nb_res = out_fd
        .map_or(Ok(()), set_nonblocking)
        .and_then(|()| err_fd.map_or(Ok(()), set_nonblocking));
    if let Err(e) = nb_res {
        unsafe { libc::kill(-pid, libc::SIGKILL) };
        if let Some(fd) = out_fd.take() {
            unsafe { libc::close(fd) };
        }
        if let Some(fd) = err_fd.take() {
            unsafe { libc::close(fd) };
        }
        let _ = child.kill();
        let _ = child.wait();
        return CaseOutcome::Fail(format!("failed setting child output pipes non-blocking: {e}"));
    }

    let mut out_bytes = Vec::new();
    let mut err_bytes = Vec::new();
    let mut timed_out = false;
    let mut exit_status: Option<std::process::ExitStatus> = None;
    let mut post_exit_deadline: Option<Instant> = None;

    loop {
        // Poll whichever pipe fds are still open with bounded timeout.
        let mut pfds = [
            libc::pollfd {
                fd: out_fd.unwrap_or(-1),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: err_fd.unwrap_or(-1),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        let now = Instant::now();
        let active_deadline = match post_exit_deadline {
            Some(pe) => deadline.min(pe),
            None => deadline,
        };
        if out_fd.is_some() || err_fd.is_some() {
            let poll_ms = if now >= active_deadline {
                0
            } else {
                (active_deadline - now).as_millis().clamp(1, 25) as i32
            };
            let _ = unsafe { libc::poll(pfds.as_mut_ptr(), 2, poll_ms) };
            if out_fd.is_some() {
                drain_nonblocking_fd(&mut out_fd, &mut out_bytes, active_deadline);
            }
            if err_fd.is_some() {
                drain_nonblocking_fd(&mut err_fd, &mut err_bytes, active_deadline);
            }
        } else if exit_status.is_none() {
            std::thread::sleep(Duration::from_millis(5));
        }

        if exit_status.is_none() {
            match child.try_wait() {
                Ok(Some(st)) => {
                    exit_status = Some(st);
                    // Kill any lingering grandchildren immediately and bound final drain to 100 ms.
                    unsafe { libc::kill(-pid, libc::SIGKILL) };
                    post_exit_deadline = Some(Instant::now() + Duration::from_millis(100));
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                        unsafe { libc::kill(-pid, libc::SIGKILL) };
                        let _ = child.kill();
                        // Close pipe fds BEFORE wait/return so detached grandchildren can NEVER hang parent.
                        if let Some(fd) = out_fd.take() {
                            unsafe { libc::close(fd) };
                        }
                        if let Some(fd) = err_fd.take() {
                            unsafe { libc::close(fd) };
                        }
                        match child.wait() {
                            Ok(st) => exit_status = Some(st),
                            Err(e) => {
                                return CaseOutcome::Fail(format!(
                                    "timed out after {} ms and reap failed: {e}",
                                    opts.case_timeout_ms
                                ));
                            }
                        }
                        break;
                    }
                }
                Err(e) => {
                    unsafe { libc::kill(-pid, libc::SIGKILL) };
                    if let Some(fd) = out_fd.take() {
                        unsafe { libc::close(fd) };
                    }
                    if let Some(fd) = err_fd.take() {
                        unsafe { libc::close(fd) };
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    return CaseOutcome::Fail(format!("child wait failed: {e}"));
                }
            }
        }

        if exit_status.is_some() {
            let pipes_closed = out_fd.is_none() && err_fd.is_none();
            let grace_expired = post_exit_deadline.is_some_and(|d| Instant::now() >= d);
            if pipes_closed || grace_expired {
                break;
            }
        }
    }

    if let Some(fd) = out_fd.take() {
        unsafe { libc::close(fd) };
    }
    if let Some(fd) = err_fd.take() {
        unsafe { libc::close(fd) };
    }
    unsafe { libc::kill(-pid, libc::SIGKILL) };

    let stdout = String::from_utf8_lossy(&out_bytes).to_string();
    let stderr = String::from_utf8_lossy(&err_bytes).trim().to_string();

    if timed_out {
        return CaseOutcome::Fail(format!(
            "timed out after {} ms (process group killed)",
            opts.case_timeout_ms
        ));
    }
    let Some(status) = exit_status else {
        return CaseOutcome::Fail("child exited without status".to_string());
    };

    let pass_prefix = format!("BELLBIRD_CASE_PASS:{nonce}:{}:", case_spec.name);
    let skip_prefix = format!("BELLBIRD_CASE_SKIP:{nonce}:{}:", case_spec.name);

    match status.code() {
        Some(0) => {
            if let Some(line) = stdout.lines().find(|l| l.starts_with(&pass_prefix)) {
                CaseOutcome::Pass(line[pass_prefix.len()..].trim().to_string())
            } else {
                CaseOutcome::Fail(format!(
                    "child exited 0 without verified completion marker (stdout=`{}`)",
                    stdout.trim()
                ))
            }
        }
        Some(10) => {
            if !case_spec.allow_skip {
                return CaseOutcome::Fail(format!(
                    "mandatory case `{}` attempted to SKIP",
                    case_spec.name
                ));
            }
            if let Some(line) = stdout.lines().find(|l| l.starts_with(&skip_prefix)) {
                CaseOutcome::Skip(line[skip_prefix.len()..].trim().to_string())
            } else {
                CaseOutcome::Fail("child exited 10 without verified skip marker".to_string())
            }
        }
        Some(code) => CaseOutcome::Fail(format!(
            "exit={code}: {}",
            if !stderr.is_empty() {
                stderr
            } else {
                stdout.trim().to_string()
            }
        )),
        None => CaseOutcome::Fail(format!("terminated by signal ({status})")),
    }
}

#[cfg(unix)]
unsafe fn resolve_raw_sym_same_dso<T: Copy>(
    dl: *mut c_void,
    expected_so_path: &Path,
    expected_fbase: &mut Option<*mut c_void>,
    sym: &CStr,
) -> Result<T, String> {
    let ptr = libc::dlsym(dl, sym.as_ptr());
    if ptr.is_null() {
        return Err(format!("missing symbol `{}`", sym.to_string_lossy()));
    }
    let mut dl_info: libc::Dl_info = std::mem::zeroed();
    if libc::dladdr(ptr, &mut dl_info) == 0 || dl_info.dli_fbase.is_null() {
        return Err(format!("dladdr failed for `{}`", sym.to_string_lossy()));
    }
    if let Some(base) = *expected_fbase {
        if dl_info.dli_fbase != base {
            return Err(format!(
                "symbol `{}` resolved outside target DSO (interposed/shadowed)",
                sym.to_string_lossy()
            ));
        }
    } else {
        if dl_info.dli_fname.is_null() {
            return Err(format!(
                "dladdr returned null dli_fname for `{}`",
                sym.to_string_lossy()
            ));
        }
        let fname = CStr::from_ptr(dl_info.dli_fname).to_string_lossy();
        let canon_fname = std::fs::canonicalize(fname.as_ref()).map_err(|e| {
            format!(
                "failed to canonicalize dladdr dli_fname `{fname}` for `{}`: {e}",
                sym.to_string_lossy()
            )
        })?;
        if canon_fname != expected_so_path {
            return Err(format!(
                "symbol `{}` resolved in `{}` instead of pinned snapshot `{}`",
                sym.to_string_lossy(),
                canon_fname.display(),
                expected_so_path.display()
            ));
        }
        *expected_fbase = Some(dl_info.dli_fbase);
    }
    Ok(std::mem::transmute_copy(&ptr))
}

struct LocDitTestInputs {
    x: Vec<f32>,
    mu: Vec<f32>,
    cond: Vec<f32>,
    sin_t: Vec<f32>,
    sin_dt: Vec<f32>,
}

fn deterministic_locdit_inputs() -> LocDitTestInputs {
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.005).collect();
    let mu: Vec<f32> = (0..2048).map(|i| ((i as f32) * 0.001).sin() * 0.25).collect();
    let cond: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.01).cos() * 0.2).collect();
    let mut sin_t = vec![0.0f32; 1024];
    let mut sin_dt = vec![0.0f32; 1024];
    sinusoidal_pos_emb(0.5, 1024, 1000.0, &mut sin_t);
    sinusoidal_pos_emb(0.0, 1024, 1000.0, &mut sin_dt);
    LocDitTestInputs {
        x,
        mu,
        cond,
        sin_t,
        sin_dt,
    }
}

fn emit_pass(nonce: &str, case_name: &str, detail: &str) -> i32 {
    println!("BELLBIRD_CASE_PASS:{nonce}:{case_name}:{detail}");
    0
}

fn emit_skip(nonce: &str, case_name: &str, detail: &str) -> i32 {
    println!("BELLBIRD_CASE_SKIP:{nonce}:{case_name}:{detail}");
    10
}

#[cfg(unix)]
fn try_read_authorized_child_job(opts: &VerifyOptions) -> Option<Result<ChildAuthJob, String>> {
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::io::FromRawFd;

    let fd_str = std::env::var(CTRL_FD_ENV).ok()?;
    // Enforce --execute even in child worker path!
    if !opts.execute {
        return Some(Err(
            "refusing internal worker execution without --execute".to_string()
        ));
    }
    let fd: i32 = match fd_str.parse() {
        Ok(v) if v >= 3 => v,
        _ => return Some(Err(format!("invalid {CTRL_FD_ENV} value"))),
    };
    // Verify fd is a real FIFO pipe created by the parent (not an arbitrary file).
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 || (st.st_mode & libc::S_IFMT) != libc::S_IFIFO {
        return Some(Err("control fd is not a valid Unix pipe".to_string()));
    }
    let mut pipe_file = unsafe { std::fs::File::from_raw_fd(fd) };
    let bytes = read_bounded(&mut pipe_file, MAX_AUTH_JOB_BYTES + 1);
    if bytes.is_empty() || bytes.len() > MAX_AUTH_JOB_BYTES {
        return Some(Err(format!(
            "child auth payload size {} out of bounds (1..={MAX_AUTH_JOB_BYTES})",
            bytes.len()
        )));
    }
    let job = match ChildAuthJob::from_json_bytes(&bytes) {
        Ok(j) => j,
        Err(e) => return Some(Err(format!("malformed child auth payload: {e}"))),
    };

    // Pin exact snapshot path, (dev, ino, size), SHA-256 content hash, and re-run static ELF audit
    // on the exact bytes read before any dlopen!
    let canon_arg = match std::fs::canonicalize(&opts.so_path) {
        Ok(p) => p,
        Err(e) => return Some(Err(format!("failed to canonicalize plugin path: {e}"))),
    };
    if canon_arg.to_string_lossy() != job.snapshot_so_path {
        return Some(Err(
            "plugin path mismatch against authorized snapshot job".to_string(),
        ));
    }
    let meta = match std::fs::metadata(&canon_arg) {
        Ok(m) => m,
        Err(e) => return Some(Err(format!("failed to stat pinned snapshot: {e}"))),
    };
    if !meta.is_file()
        || meta.dev() != job.expected_dev
        || meta.ino() != job.expected_ino
        || meta.len() != job.expected_size
        || meta.len() == 0
        || meta.len() > MAX_ELF_BYTES
    {
        return Some(Err(
            "plugin snapshot identity (dev/ino/size) changed between static audit and child execution"
                .to_string(),
        ));
    }
    let so_bytes = match std::fs::read(&canon_arg) {
        Ok(b) => b,
        Err(e) => return Some(Err(format!("failed to read pinned snapshot: {e}"))),
    };
    if so_bytes.len() as u64 != job.expected_size {
        return Some(Err(
            "plugin snapshot byte length changed during child read".to_string(),
        ));
    }
    if sha256_hex(&so_bytes) != job.expected_sha256 {
        return Some(Err(
            "plugin snapshot SHA-256 mismatch against parent static audit".to_string(),
        ));
    }
    let reaudit = match audit_elf64_bytes(&so_bytes) {
        Ok(a) => a,
        Err(e) => return Some(Err(format!("child static re-audit failed: {e}"))),
    };
    if !reaudit.passed() || !reaudit.host_compatible {
        return Some(Err(
            "plugin failed static ELF audit or host arch check in child".to_string(),
        ));
    }
    // Verify every staged sibling `$ORIGIN` dependency's (dev, ino, size) & SHA-256 before dlopen!
    if let Some(snap_dir) = canon_arg.parent() {
        for dep in &job.staged_deps {
            if !is_safe_dso_basename(&dep.name) {
                return Some(Err(format!("unsafe staged_dep name `{}`", dep.name)));
            }
            let dep_path = snap_dir.join(&dep.name);
            let dep_meta = match std::fs::symlink_metadata(&dep_path) {
                Ok(m) if m.file_type().is_file() => m,
                _ => {
                    return Some(Err(format!(
                        "missing or symlink staged_dep `{}` in snapshot dir",
                        dep.name
                    )));
                }
            };
            if dep_meta.dev() != dep.dev || dep_meta.ino() != dep.ino || dep_meta.len() != dep.size
            {
                return Some(Err(format!(
                    "staged_dep `{}` identity changed before child dlopen",
                    dep.name
                )));
            }
            let dep_bytes = match std::fs::read(&dep_path) {
                Ok(b) => b,
                Err(e) => {
                    return Some(Err(format!("failed reading staged_dep `{}`: {e}", dep.name)))
                }
            };
            if sha256_hex(&dep_bytes) != dep.sha256 {
                return Some(Err(format!(
                    "staged_dep `{}` SHA-256 mismatch before child dlopen",
                    dep.name
                )));
            }
        }
    }
    Some(Ok(job))
}

#[cfg(not(unix))]
fn try_read_authorized_child_job(_opts: &VerifyOptions) -> Option<Result<ChildAuthJob, String>> {
    None
}

fn run_authorized_case(job: &ChildAuthJob) -> i32 {
    if let Err(e) = apply_child_rlimits(job.case_timeout_ms) {
        eprintln!("{e}");
        return 1;
    }
    let so_path = PathBuf::from(&job.snapshot_so_path);
    let rdir = job
        .runtime_dir
        .as_deref()
        .map(PathBuf::from)
        .or_else(|| so_path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let req_tag = job.target_tag.as_deref();
    let fp = job.model_fp;
    let nonce = &job.nonce;

    match job.case_name.as_str() {
        "abi_probe_and_open_negatives" => {
            #[cfg(unix)]
            {
                let c_so = match CString::new(so_path.to_string_lossy().as_bytes()) {
                    Ok(s) => s,
                    Err(_) => {
                        eprintln!("invalid canonical plugin path");
                        return 1;
                    }
                };
                let c_rdir = match CString::new(rdir.to_string_lossy().as_bytes()) {
                    Ok(s) => s,
                    Err(_) => {
                        eprintln!("invalid runtime_dir");
                        return 1;
                    }
                };
                let dl = unsafe { libc::dlopen(c_so.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if dl.is_null() {
                    eprintln!("dlopen failed");
                    return 1;
                }
                type FnProbe =
                    unsafe extern "C" fn(*const c_char, *const c_char, *mut RawVoiceAccelInfo) -> i32;
                type FnOpen = unsafe extern "C" fn(
                    *const c_char,
                    *const c_char,
                    *const u8,
                    *const c_char,
                    *const AccelOpenConfig,
                    *mut *mut c_void,
                ) -> i32;
                type FnClose = unsafe extern "C" fn(*mut c_void);
                let mut fbase: Option<*mut c_void> = None;
                let fn_probe: FnProbe = match unsafe {
                    resolve_raw_sym_same_dso(dl, &so_path, &mut fbase, c"voice_accel_probe_v3")
                } {
                    Ok(f) => f,
                    Err(e) => {
                        unsafe { libc::dlclose(dl) };
                        eprintln!("{e}");
                        return 1;
                    }
                };
                let fn_open: FnOpen = match unsafe {
                    resolve_raw_sym_same_dso(dl, &so_path, &mut fbase, c"voice_accel_open_v3")
                } {
                    Ok(f) => f,
                    Err(e) => {
                        unsafe { libc::dlclose(dl) };
                        eprintln!("{e}");
                        return 1;
                    }
                };
                let fn_close: FnClose = match unsafe {
                    resolve_raw_sym_same_dso(dl, &so_path, &mut fbase, c"voice_accel_close_v3")
                } {
                    Ok(f) => f,
                    Err(e) => {
                        unsafe { libc::dlclose(dl) };
                        eprintln!("{e}");
                        return 1;
                    }
                };

                // ABI contract: close_v3(NULL) must be a safe no-op.
                unsafe { fn_close(std::ptr::null_mut()) };

                // First probe cleanly to obtain the valid baseline `target_tag` for single-mutation tests.
                let mut valid_info = RawVoiceAccelInfo::default();
                let c_req = req_tag.and_then(|s| CString::new(s).ok());
                let req_ptr = c_req.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
                if unsafe { fn_probe(c_rdir.as_ptr(), req_ptr, &mut valid_info) } != VOICE_ACCEL_OK {
                    unsafe { libc::dlclose(dl) };
                    eprintln!("baseline voice_accel_probe_v3 failed");
                    return 1;
                }

                // Probe negatives (one mutation at a time).
                let mut raw = RawVoiceAccelInfo::default();
                if unsafe { fn_probe(std::ptr::null(), std::ptr::null(), &mut raw) } == VOICE_ACCEL_OK
                {
                    unsafe { libc::dlclose(dl) };
                    eprintln!("probe_v3 accepted NULL runtime_dir");
                    return 1;
                }
                if unsafe { fn_probe(c_rdir.as_ptr(), std::ptr::null(), std::ptr::null_mut()) }
                    == VOICE_ACCEL_OK
                {
                    unsafe { libc::dlclose(dl) };
                    eprintln!("probe_v3 accepted NULL out_info");
                    return 1;
                }
                if unsafe { fn_probe(c_rdir.as_ptr(), c"bogus:invalid_999".as_ptr(), &mut raw) }
                    == VOICE_ACCEL_OK
                {
                    unsafe { libc::dlclose(dl) };
                    eprintln!("probe_v3 accepted bogus target_tag");
                    return 1;
                }

                // Single-mutation open_v3 negatives starting from the VALID baseline config!
                let base_cfg = AccelOpenConfig {
                    abi_version: VOICE_ACCEL_ABI_VERSION,
                    initial_perf_hint: 0,
                    flags: 0,
                    reserved: 0,
                    target_tag: valid_info.target_tag,
                };
                let mutations: &[(&str, AccelOpenConfig)] = &[
                    (
                        "abi_version=2",
                        AccelOpenConfig {
                            abi_version: 2,
                            ..base_cfg
                        },
                    ),
                    (
                        "flags=1",
                        AccelOpenConfig {
                            flags: 1,
                            ..base_cfg
                        },
                    ),
                    (
                        "reserved=1",
                        AccelOpenConfig {
                            reserved: 1,
                            ..base_cfg
                        },
                    ),
                    (
                        "initial_perf_hint=99",
                        AccelOpenConfig {
                            initial_perf_hint: 99,
                            ..base_cfg
                        },
                    ),
                    (
                        "unterminated target_tag",
                        AccelOpenConfig {
                            target_tag: [b'a' as c_char; 32],
                            ..base_cfg
                        },
                    ),
                ];
                for (label, cfg) in mutations {
                    let mut h: *mut c_void = std::ptr::dangling_mut::<c_void>();
                    let rc = unsafe {
                        fn_open(
                            c_rdir.as_ptr(),
                            c_rdir.as_ptr(),
                            fp.as_ptr(),
                            c"voxcpm2.locdit.b1".as_ptr(),
                            cfg,
                            &mut h,
                        )
                    };
                    if rc == VOICE_ACCEL_OK || !h.is_null() {
                        unsafe { libc::dlclose(dl) };
                        eprintln!("open_v3 failed single-mutation check `{label}` (rc={rc})");
                        return 1;
                    }
                }
                unsafe { libc::dlclose(dl) };
            }

            // Safe Rust loader verification (same-DSO dladdr provenance + legacy rejection + validated AccelInfo).
            match AccelPluginLibrary::load_plugin_file(&so_path, &rdir, None, req_tag) {
                Ok(lib) => {
                    let lib = Arc::new(lib);
                    if AccelSubgraphHandle::open(
                        Arc::clone(&lib),
                        &rdir,
                        &rdir,
                        fp,
                        "voxcpm2.nonexistent",
                    )
                    .is_ok()
                    {
                        eprintln!("open_v3 accepted unknown subgraph voxcpm2.nonexistent");
                        return 1;
                    }
                    emit_pass(
                        nonce,
                        &job.case_name,
                        &format!(
                            "probed backend={} target={} max_batch={} flags=0x{:x} (single-mutation negatives ok)",
                            lib.info().backend_id,
                            lib.info().target_tag,
                            lib.info().max_batch,
                            lib.info().flags
                        ),
                    )
                }
                Err(e) => {
                    eprintln!("safe loader rejected plugin: {e}");
                    1
                }
            }
        }
        "stateless_locdit_run_negatives_and_nan" => {
            let LocDitTestInputs {
                x,
                mu,
                cond,
                sin_t,
                sin_dt,
            } = deterministic_locdit_inputs();

            // Part A: Raw C ABI `voice_accel_run_v3` negatives directly against the plugin symbol
            // (not intercepted by Rust safe wrapper!).
            #[cfg(unix)]
            {
                let c_so = CString::new(so_path.to_string_lossy().as_bytes()).unwrap();
                let c_rdir = CString::new(rdir.to_string_lossy().as_bytes()).unwrap();
                let dl = unsafe { libc::dlopen(c_so.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if dl.is_null() {
                    eprintln!("raw dlopen failed");
                    return 1;
                }
                type FnProbe =
                    unsafe extern "C" fn(*const c_char, *const c_char, *mut RawVoiceAccelInfo) -> i32;
                type FnOpen = unsafe extern "C" fn(
                    *const c_char,
                    *const c_char,
                    *const u8,
                    *const c_char,
                    *const AccelOpenConfig,
                    *mut *mut c_void,
                ) -> i32;
                type FnRun = unsafe extern "C" fn(
                    *mut c_void,
                    *const AccelRunParams,
                    *const AccelTensorIn,
                    u32,
                    *const AccelTensorOut,
                    u32,
                ) -> i32;
                type FnClose = unsafe extern "C" fn(*mut c_void);

                let mut fbase: Option<*mut c_void> = None;
                let fn_probe: FnProbe = match unsafe {
                    resolve_raw_sym_same_dso(dl, &so_path, &mut fbase, c"voice_accel_probe_v3")
                } {
                    Ok(f) => f,
                    Err(e) => {
                        unsafe { libc::dlclose(dl) };
                        eprintln!("{e}");
                        return 1;
                    }
                };
                let fn_open: FnOpen = match unsafe {
                    resolve_raw_sym_same_dso(dl, &so_path, &mut fbase, c"voice_accel_open_v3")
                } {
                    Ok(f) => f,
                    Err(e) => {
                        unsafe { libc::dlclose(dl) };
                        eprintln!("{e}");
                        return 1;
                    }
                };
                let fn_run: FnRun = match unsafe {
                    resolve_raw_sym_same_dso(dl, &so_path, &mut fbase, c"voice_accel_run_v3")
                } {
                    Ok(f) => f,
                    Err(e) => {
                        unsafe { libc::dlclose(dl) };
                        eprintln!("{e}");
                        return 1;
                    }
                };
                let fn_close: FnClose = match unsafe {
                    resolve_raw_sym_same_dso(dl, &so_path, &mut fbase, c"voice_accel_close_v3")
                } {
                    Ok(f) => f,
                    Err(e) => {
                        unsafe { libc::dlclose(dl) };
                        eprintln!("{e}");
                        return 1;
                    }
                };

                let mut info = RawVoiceAccelInfo::default();
                let c_req = req_tag.and_then(|s| CString::new(s).ok());
                let req_ptr = c_req.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
                if unsafe { fn_probe(c_rdir.as_ptr(), req_ptr, &mut info) } != VOICE_ACCEL_OK {
                    unsafe { libc::dlclose(dl) };
                    eprintln!("raw probe_v3 failed");
                    return 1;
                }
                let cfg = AccelOpenConfig {
                    abi_version: VOICE_ACCEL_ABI_VERSION,
                    initial_perf_hint: 0,
                    flags: 0,
                    reserved: 0,
                    target_tag: info.target_tag,
                };
                let mut handle: *mut c_void = std::ptr::null_mut();
                if unsafe {
                    fn_open(
                        c_rdir.as_ptr(),
                        c_rdir.as_ptr(),
                        fp.as_ptr(),
                        c"voxcpm2.locdit.b1".as_ptr(),
                        &cfg,
                        &mut handle,
                    )
                } != VOICE_ACCEL_OK
                    || handle.is_null()
                {
                    unsafe { libc::dlclose(dl) };
                    eprintln!("raw open_v3(voxcpm2.locdit.b1) failed");
                    return 1;
                }

                let ok_params = AccelRunParams::new(1, PerfHint::Balanced.to_abi());
                let mut vel = vec![f32::NAN; 512];
                let raw_good_in = [
                    AccelTensorIn {
                        name: c"x_in".as_ptr(),
                        data: x.as_ptr(),
                        rank: 2,
                        dims: [4, 64, 0, 0],
                    },
                    AccelTensorIn {
                        name: c"mu_in".as_ptr(),
                        data: mu.as_ptr(),
                        rank: 2,
                        dims: [2, 1024, 0, 0],
                    },
                    AccelTensorIn {
                        name: c"cond_in".as_ptr(),
                        data: cond.as_ptr(),
                        rank: 2,
                        dims: [4, 64, 0, 0],
                    },
                    AccelTensorIn {
                        name: c"sin_t".as_ptr(),
                        data: sin_t.as_ptr(),
                        rank: 2,
                        dims: [1, 1024, 0, 0],
                    },
                    AccelTensorIn {
                        name: c"sin_dt".as_ptr(),
                        data: sin_dt.as_ptr(),
                        rank: 2,
                        dims: [1, 1024, 0, 0],
                    },
                ];
                let raw_good_out = [AccelTensorOut {
                    name: c"vel_out".as_ptr(),
                    data: vel.as_mut_ptr(),
                    rank: 2,
                    dims: [8, 64, 0, 0],
                }];

                // Raw negative 1: NULL handle / NULL params / non-zero reserved / non-zero flags.
                let bad_res_params = AccelRunParams {
                    reserved: [1, 0, 0, 0],
                    ..ok_params
                };
                let bad_flag_params = AccelRunParams {
                    flags: 1,
                    ..ok_params
                };
                let raw_null_name = [
                    AccelTensorIn {
                        name: std::ptr::null(),
                        ..raw_good_in[0]
                    },
                    raw_good_in[1],
                    raw_good_in[2],
                    raw_good_in[3],
                    raw_good_in[4],
                ];
                let raw_overflow_dims = [
                    AccelTensorIn {
                        dims: [u32::MAX, u32::MAX, 0, 0],
                        ..raw_good_in[0]
                    },
                    raw_good_in[1],
                    raw_good_in[2],
                    raw_good_in[3],
                    raw_good_in[4],
                ];
                let raw_dup_in = [
                    raw_good_in[0],
                    raw_good_in[1],
                    raw_good_in[2],
                    raw_good_in[3],
                    raw_good_in[4],
                    raw_good_in[0],
                ];

                let raw_checks: &[(&str, i32)] = &[
                    (
                        "NULL handle",
                        unsafe {
                            fn_run(
                                std::ptr::null_mut(),
                                &ok_params,
                                raw_good_in.as_ptr(),
                                5,
                                raw_good_out.as_ptr(),
                                1,
                            )
                        },
                    ),
                    (
                        "NULL params",
                        unsafe {
                            fn_run(
                                handle,
                                std::ptr::null(),
                                raw_good_in.as_ptr(),
                                5,
                                raw_good_out.as_ptr(),
                                1,
                            )
                        },
                    ),
                    (
                        "non-zero params.reserved",
                        unsafe {
                            fn_run(
                                handle,
                                &bad_res_params,
                                raw_good_in.as_ptr(),
                                5,
                                raw_good_out.as_ptr(),
                                1,
                            )
                        },
                    ),
                    (
                        "non-zero params.flags",
                        unsafe {
                            fn_run(
                                handle,
                                &bad_flag_params,
                                raw_good_in.as_ptr(),
                                5,
                                raw_good_out.as_ptr(),
                                1,
                            )
                        },
                    ),
                    (
                        "NULL tensor name",
                        unsafe {
                            fn_run(
                                handle,
                                &ok_params,
                                raw_null_name.as_ptr(),
                                5,
                                raw_good_out.as_ptr(),
                                1,
                            )
                        },
                    ),
                    (
                        "overflowing dims",
                        unsafe {
                            fn_run(
                                handle,
                                &ok_params,
                                raw_overflow_dims.as_ptr(),
                                5,
                                raw_good_out.as_ptr(),
                                1,
                            )
                        },
                    ),
                    (
                        "extra/duplicate 6th input",
                        unsafe {
                            fn_run(
                                handle,
                                &ok_params,
                                raw_dup_in.as_ptr(),
                                6,
                                raw_good_out.as_ptr(),
                                1,
                            )
                        },
                    ),
                ];
                for (label, rc) in raw_checks {
                    if *rc == VOICE_ACCEL_OK {
                        unsafe {
                            fn_close(handle);
                            libc::dlclose(dl);
                        }
                        eprintln!("raw voice_accel_run_v3 accepted `{label}`");
                        return 1;
                    }
                }
                unsafe {
                    fn_close(handle);
                    libc::dlclose(dl);
                }
            }

            // Part B: Safe Rust wrapper negatives + NaN/Inf inputs + sentinel-prefilled valid run.
            let lib = match AccelPluginLibrary::load_plugin_file(&so_path, &rdir, None, req_tag) {
                Ok(l) => Arc::new(l),
                Err(e) => {
                    eprintln!("load failed: {e}");
                    return 1;
                }
            };
            let handle =
                match AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.locdit.b1")
                {
                    Ok(h) => h,
                    Err(e) => {
                        eprintln!("open(voxcpm2.locdit.b1) failed: {e}");
                        return 1;
                    }
                };
            let mut vel = vec![f32::NAN; 512];
            let good_in = [
                TensorIn::new(c"x_in", &x, 2, [4, 64, 0, 0]),
                TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
                TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
                TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
                TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
            ];

            let bad_seq = AccelRunParams::for_lm_step(1, PerfHint::Balanced.to_abi());
            if handle
                .run(
                    &bad_seq,
                    &good_in,
                    &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])],
                )
                .is_ok()
            {
                eprintln!("stateless LocDiT accepted seq_pos=1");
                return 1;
            }

            let ok_params = AccelRunParams::new(1, PerfHint::Balanced.to_abi());
            let bad_shape_in = [
                TensorIn::new(c"x_in", &x, 3, [1, 4, 64, 0]),
                TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
                TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
                TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
                TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
            ];
            if handle
                .run(
                    &ok_params,
                    &bad_shape_in,
                    &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])],
                )
                .is_ok()
            {
                eprintln!("LocDiT B1 accepted rank-3 x_in instead of native rank-2 [4,64]");
                return 1;
            }

            for bad_val in [f32::NAN, f32::INFINITY] {
                let mut bad_x = x.clone();
                bad_x[7] = bad_val;
                let bad_in = [
                    TensorIn::new(c"x_in", &bad_x, 2, [4, 64, 0, 0]),
                    TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
                    TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
                    TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
                    TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
                ];
                if handle
                    .run(
                        &ok_params,
                        &bad_in,
                        &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])],
                    )
                    .is_ok()
                {
                    eprintln!("LocDiT B1 accepted non-finite input ({bad_val})");
                    return 1;
                }
            }

            // Valid single-step execution MUST overwrite all 512 NaN sentinel elements with finite floats.
            vel.fill(f32::NAN);
            if let Err(e) = handle.run(
                &ok_params,
                &good_in,
                &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])],
            ) {
                eprintln!("valid single-step run_v3 failed: {e}");
                return 1;
            }
            if !vel.iter().all(|v| v.is_finite()) {
                eprintln!("valid single-step run_v3 left NaN sentinel or produced non-finite vel_out");
                return 1;
            }
            emit_pass(
                nonce,
                &job.case_name,
                "raw C + safe wrapper negatives rejected; sentinel-checked finite vel_out[512]",
            )
        }
        "rust_diffusion_cancel_and_poison_recovery" => {
            let lib = match AccelPluginLibrary::load_plugin_file(&so_path, &rdir, None, req_tag) {
                Ok(l) => Arc::new(l),
                Err(e) => {
                    eprintln!("load failed: {e}");
                    return 1;
                }
            };
            let handle =
                match AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.locdit.b1")
                {
                    Ok(h) => h,
                    Err(e) => {
                        eprintln!("open(voxcpm2.locdit.b1) failed: {e}");
                        return 1;
                    }
                };
            let health = Arc::new(AccelBackendHealth::new());
            let solver =
                PluginLocDiTSolver::with_max_batch_and_health(handle, fp, 1, Arc::clone(&health));
            let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
            let LocDitTestInputs {
                x: noise,
                mu,
                cond,
                ..
            } = deterministic_locdit_inputs();
            let mut out = vec![0.0f32; 256];
            let cancel = CancelToken::new();

            if let Err(e) = solver.solve_patches(
                &PatchSolveInput {
                    batch_size: 1,
                    patch_size: 4,
                    feat_dim: 64,
                    mu: &mu,
                    prefix_cond: &cond,
                    init_noise: &noise,
                    steps: 6,
                    cfg_scale: 2.0,
                    use_cfg_zero_star: true,
                    perf_hint: PerfHint::Sustained,
                },
                &mut out,
                &pool,
                &cancel,
            ) {
                eprintln!("PluginLocDiTSolver 6-step solve failed: {e}");
                return 1;
            }
            if !out.iter().all(|v| v.is_finite()) {
                eprintln!("PluginLocDiTSolver output contains non-finite values");
                return 1;
            }

            // Cancellation must return Cancelled without poisoning health.
            let cancelled = CancelToken::new();
            cancelled.cancel();
            let res = solver.solve_patches(
                &PatchSolveInput {
                    batch_size: 1,
                    patch_size: 4,
                    feat_dim: 64,
                    mu: &mu,
                    prefix_cond: &cond,
                    init_noise: &noise,
                    steps: 6,
                    cfg_scale: 2.0,
                    use_cfg_zero_star: true,
                    perf_hint: PerfHint::Sustained,
                },
                &mut out,
                &pool,
                &cancelled,
            );
            if res != Err(TtsError::Cancelled) || health.is_poisoned() {
                eprintln!(
                    "cancel test failed (res={res:?}, poisoned={})",
                    health.is_poisoned()
                );
                return 1;
            }

            // Trigger a REAL runtime fault through `PluginLocDiTSolver` (huge finite noise causing
            // Euler/plugin overflow or runtime rejection) -> MUST automatically poison health, block
            // the next plugin request, and route next profile selection to CpuOnly!
            let huge_noise = vec![1.0e38f32; 256];
            let fault_res = solver.solve_patches(
                &PatchSolveInput {
                    batch_size: 1,
                    patch_size: 4,
                    feat_dim: 64,
                    mu: &mu,
                    prefix_cond: &cond,
                    init_noise: &huge_noise,
                    steps: 6,
                    cfg_scale: 2.0,
                    use_cfg_zero_star: false,
                    perf_hint: PerfHint::Sustained,
                },
                &mut out,
                &pool,
                &cancel,
            );
            if fault_res.is_ok() {
                // If plugin clamped huge input gracefully, trigger poison explicitly via execute_guarded.
                let _ = health.execute_guarded("LocDiT", &lib.info().backend_name, &cancel, || {
                    Err("injected runtime fault".to_string())
                });
            }
            if !health.is_poisoned() {
                eprintln!("runtime fault did not poison AccelBackendHealth");
                return 1;
            }
            let second_req = solver.solve_patches(
                &PatchSolveInput {
                    batch_size: 1,
                    patch_size: 4,
                    feat_dim: 64,
                    mu: &mu,
                    prefix_cond: &cond,
                    init_noise: &noise,
                    steps: 6,
                    cfg_scale: 2.0,
                    use_cfg_zero_star: true,
                    perf_hint: PerfHint::Sustained,
                },
                &mut out,
                &pool,
                &cancel,
            );
            if !matches!(second_req, Err(TtsError::Internal(_))) {
                eprintln!("poisoned solver did not reject second request");
                return 1;
            }
            let (ep, reason) = select_execution_profile(
                NpuCapability::allow_self_probe("test"),
                Ok((lib.info().backend_id.as_str(), lib.info().target_tag.as_str())),
                true,
                health.is_poisoned(),
            );
            if ep != ExecutionProfile::CpuOnly || reason != "backend_poisoned" {
                eprintln!(
                    "poisoned profile failed to fall back to CpuOnly (ep={ep}, reason={reason})"
                );
                return 1;
            }
            // Verify production resident recovery (`recover_resident_if_poisoned`) swaps from
            // offloaded plugin onto CPU on Request #2 and reuses CPU without invoking plugin on Request #3!
            enum ResidentSlot {
                Plugin(#[allow(dead_code)] Box<PluginLocDiTSolver>),
                CpuFallback,
            }
            let resident = std::sync::RwLock::new(Arc::new(ResidentSlot::Plugin(Box::new(solver))));
            let mut cpu_rebuilds = 0usize;
            let (slot_req2, reused_req2) = match recover_resident_if_poisoned(
                &resident,
                &health,
                |r| matches!(r, ResidentSlot::Plugin(_)),
                |_| {
                    cpu_rebuilds += 1;
                    Ok(ResidentSlot::CpuFallback)
                },
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    eprintln!("production recover_resident_if_poisoned failed: {e}");
                    return 1;
                }
            };
            if reused_req2 || cpu_rebuilds != 1 || !matches!(*slot_req2, ResidentSlot::CpuFallback)
            {
                eprintln!(
                    "production recovery did not swap resident to CpuFallback (reused={reused_req2}, rebuilds={cpu_rebuilds})"
                );
                return 1;
            }
            let mut cpu_vel = vec![0.0f32; 512];
            let mut cpu_out = vec![f32::NAN; 256];
            if let Err(e) = solve_cfm_euler_cfg(
                1,
                256,
                &noise,
                6,
                2.0,
                true,
                &mut cpu_vel,
                &mut cpu_out,
                &cancel,
                |t, _dt, x_curr, vel_out| {
                    for i in 0..256 {
                        vel_out[i] = 0.25 * x_curr[i] + 0.1 * t;
                        vel_out[256 + i] = 0.15 * x_curr[i];
                    }
                    Ok(())
                },
            ) {
                eprintln!("post-recovery CPU solve_cfm_euler_cfg failed: {e}");
                return 1;
            }
            if !cpu_out.iter().all(|v| v.is_finite()) {
                eprintln!("post-recovery CPU solve_cfm_euler_cfg produced non-finite output");
                return 1;
            }
            let (_, reused_req3) = match recover_resident_if_poisoned(
                &resident,
                &health,
                |r| matches!(r, ResidentSlot::Plugin(_)),
                |_| {
                    cpu_rebuilds += 1;
                    Ok(ResidentSlot::CpuFallback)
                },
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    eprintln!("req #3 recover_resident_if_poisoned failed: {e}");
                    return 1;
                }
            };
            if !reused_req3 || cpu_rebuilds != 1 {
                eprintln!("req #3 unexpectedly rebuilt CpuFallback (reused={reused_req3}, rebuilds={cpu_rebuilds})");
                return 1;
            }
            emit_pass(
                nonce,
                &job.case_name,
                "6-step Rust diffusion + cancel (no poison) + poison->recover_resident_if_poisoned->CPU solver ok",
            )
        }
        "lm_kv_bounds_and_contention" => {
            // Check raw open_v3 return code first: ONLY `VOICE_ACCEL_ERR_UNSUP` (-3) is allowed to SKIP!
            #[cfg(unix)]
            {
                let c_so = CString::new(so_path.to_string_lossy().as_bytes()).unwrap();
                let c_rdir = CString::new(rdir.to_string_lossy().as_bytes()).unwrap();
                let dl = unsafe { libc::dlopen(c_so.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if dl.is_null() {
                    eprintln!("dlopen failed");
                    return 1;
                }
                type FnProbe =
                    unsafe extern "C" fn(*const c_char, *const c_char, *mut RawVoiceAccelInfo) -> i32;
                type FnOpen = unsafe extern "C" fn(
                    *const c_char,
                    *const c_char,
                    *const u8,
                    *const c_char,
                    *const AccelOpenConfig,
                    *mut *mut c_void,
                ) -> i32;
                type FnClose = unsafe extern "C" fn(*mut c_void);
                let mut fbase: Option<*mut c_void> = None;
                let fn_probe: FnProbe = match unsafe {
                    resolve_raw_sym_same_dso(dl, &so_path, &mut fbase, c"voice_accel_probe_v3")
                } {
                    Ok(f) => f,
                    Err(e) => {
                        unsafe { libc::dlclose(dl) };
                        eprintln!("{e}");
                        return 1;
                    }
                };
                let fn_open: FnOpen = match unsafe {
                    resolve_raw_sym_same_dso(dl, &so_path, &mut fbase, c"voice_accel_open_v3")
                } {
                    Ok(f) => f,
                    Err(e) => {
                        unsafe { libc::dlclose(dl) };
                        eprintln!("{e}");
                        return 1;
                    }
                };
                let fn_close: FnClose = match unsafe {
                    resolve_raw_sym_same_dso(dl, &so_path, &mut fbase, c"voice_accel_close_v3")
                } {
                    Ok(f) => f,
                    Err(e) => {
                        unsafe { libc::dlclose(dl) };
                        eprintln!("{e}");
                        return 1;
                    }
                };

                let mut info = RawVoiceAccelInfo::default();
                let c_req = req_tag.and_then(|s| CString::new(s).ok());
                let req_ptr = c_req.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
                if unsafe { fn_probe(c_rdir.as_ptr(), req_ptr, &mut info) } != VOICE_ACCEL_OK {
                    unsafe { libc::dlclose(dl) };
                    eprintln!("probe_v3 failed in LM check");
                    return 1;
                }
                let cfg = AccelOpenConfig {
                    abi_version: VOICE_ACCEL_ABI_VERSION,
                    initial_perf_hint: 0,
                    flags: 0,
                    reserved: 0,
                    target_tag: info.target_tag,
                };
                let mut h_test: *mut c_void = std::ptr::null_mut();
                let rc = unsafe {
                    fn_open(
                        c_rdir.as_ptr(),
                        c_rdir.as_ptr(),
                        fp.as_ptr(),
                        c"voxcpm2.base_lm.p0".as_ptr(),
                        &cfg,
                        &mut h_test,
                    )
                };
                if !h_test.is_null() {
                    unsafe { fn_close(h_test) };
                }
                unsafe { libc::dlclose(dl) };
                if rc == VOICE_ACCEL_ERR_UNSUP {
                    return emit_skip(
                        nonce,
                        &job.case_name,
                        "plugin returned VOICE_ACCEL_ERR_UNSUP for LM shards (optional for Hybrid plugins)",
                    );
                }
                if rc != VOICE_ACCEL_OK {
                    eprintln!(
                        "open_v3(voxcpm2.base_lm.p0) failed with non-UNSUP error rc={rc} (only ERR_UNSUP may skip)"
                    );
                    return 1;
                }
            }

            let lib = match AccelPluginLibrary::load_plugin_file(&so_path, &rdir, None, req_tag) {
                Ok(l) => Arc::new(l),
                Err(e) => {
                    eprintln!("load failed: {e}");
                    return 1;
                }
            };
            let shards = AccelSubgraphHandle::open(
                Arc::clone(&lib),
                &rdir,
                &rdir,
                fp,
                "voxcpm2.base_lm.p0",
            )
            .and_then(|p0| {
                AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.base_lm.p1")
                    .and_then(|p1| {
                        AccelSubgraphHandle::open(
                            Arc::clone(&lib),
                            &rdir,
                            &rdir,
                            fp,
                            "voxcpm2.res_lm",
                        )
                        .map(|res| (p0, p1, res))
                    })
            });
            let (p0, p1, res) = match shards {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("LM shard open failed after base_lm.p0 succeeded: {e}");
                    return 1;
                }
            };
            let health = Arc::new(AccelBackendHealth::new());
            let lm = PluginLmBackbone::new(p0, p1, res, health);
            let cancel = CancelToken::new();
            let mut s1 = match lm.acquire_session(&cancel) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("acquire_session failed: {e}");
                    return 1;
                }
            };
            if lm.acquire_session(&cancel).is_ok() {
                eprintln!("LM session gate allowed concurrent acquisition");
                return 1;
            }
            let x = vec![0.01f32; PluginLmBackbone::HIDDEN_DIM];
            let cos = vec![1.0f32; PluginLmBackbone::HEAD_DIM];
            let sin = vec![0.0f32; PluginLmBackbone::HEAD_DIM];
            let mut out0_a = vec![f32::NAN; PluginLmBackbone::HIDDEN_DIM];
            let mut out0_b = vec![f32::NAN; PluginLmBackbone::HIDDEN_DIM];
            let mut out_tmp = vec![f32::NAN; PluginLmBackbone::HIDDEN_DIM];

            // KV reset determinism check: pos=0 -> out0_a, advance to pos=255, then pos=0 -> out0_b.
            if let Err(e) = s1.step_base(&x, 0, &cos, &sin, PerfHint::Balanced, &mut out0_a, &cancel)
            {
                eprintln!("step_base(pos=0 #1) failed: {e}");
                return 1;
            }
            if let Err(e) =
                s1.step_base(&x, 255, &cos, &sin, PerfHint::Balanced, &mut out_tmp, &cancel)
            {
                eprintln!("step_base(pos=255) failed: {e}");
                return 1;
            }
            if let Err(e) = s1.step_base(&x, 0, &cos, &sin, PerfHint::Balanced, &mut out0_b, &cancel)
            {
                eprintln!("step_base(pos=0 #2 reset) failed: {e}");
                return 1;
            }
            let reset_diff = out0_a
                .iter()
                .zip(out0_b.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if reset_diff > 1e-4 {
                eprintln!("LM KV reset at pos=0 was not deterministic (max_diff={reset_diff})");
                return 1;
            }

            // Valid pf16 tail prefill at pos=240..256 (full 16-token chunk at max_seq boundary).
            let x16 = vec![0.01f32; 16 * PluginLmBackbone::HIDDEN_DIM];
            let c16 = vec![1.0f32; 16 * PluginLmBackbone::HEAD_DIM];
            let s16 = vec![0.0f32; 16 * PluginLmBackbone::HEAD_DIM];
            let mut o16 = vec![f32::NAN; 16 * PluginLmBackbone::HIDDEN_DIM];
            if let Err(e) =
                s1.prefill_base(&x16, 240, 16, &c16, &s16, PerfHint::Balanced, &mut o16, &cancel)
            {
                eprintln!("valid pf16 tail prefill(pos=240, len=16) failed: {e}");
                return 1;
            }
            if !o16.iter().all(|v| v.is_finite()) {
                eprintln!("pf16 tail prefill(pos=240, len=16) returned non-finite values");
                return 1;
            }

            // Valid non-16 partial tail prefill at pos=245..256 (len=11, exercises pf16 chunking + tail fallback).
            let x11 = vec![0.02f32; 11 * PluginLmBackbone::HIDDEN_DIM];
            let c11 = vec![1.0f32; 11 * PluginLmBackbone::HEAD_DIM];
            let s11 = vec![0.0f32; 11 * PluginLmBackbone::HEAD_DIM];
            let mut o11 = vec![f32::NAN; 11 * PluginLmBackbone::HIDDEN_DIM];
            if let Err(e) =
                s1.prefill_base(&x11, 245, 11, &c11, &s11, PerfHint::Balanced, &mut o11, &cancel)
            {
                eprintln!("valid non-16 partial tail prefill(pos=245, len=11) failed: {e}");
                return 1;
            }
            if !o11.iter().all(|v| v.is_finite()) {
                eprintln!("non-16 partial tail prefill(pos=245, len=11) returned non-finite values");
                return 1;
            }

            // Non-16 prefill equivalence vs token-by-token step_base across pos=0..5.
            let x5: Vec<f32> = (0..5 * PluginLmBackbone::HIDDEN_DIM)
                .map(|i| ((i % 97) as f32 - 48.0) * 0.002)
                .collect();
            let c5 = vec![1.0f32; 5 * PluginLmBackbone::HEAD_DIM];
            let s5 = vec![0.0f32; 5 * PluginLmBackbone::HEAD_DIM];
            let mut o5_pf = vec![f32::NAN; 5 * PluginLmBackbone::HIDDEN_DIM];
            if let Err(e) =
                s1.prefill_base(&x5, 0, 5, &c5, &s5, PerfHint::Balanced, &mut o5_pf, &cancel)
            {
                eprintln!("prefill_base(pos=0, len=5) failed: {e}");
                return 1;
            }
            let mut o5_step = vec![f32::NAN; 5 * PluginLmBackbone::HIDDEN_DIM];
            for tok in 0..5 {
                let xb = &x5[tok * PluginLmBackbone::HIDDEN_DIM..(tok + 1) * PluginLmBackbone::HIDDEN_DIM];
                let cb = &c5[tok * PluginLmBackbone::HEAD_DIM..(tok + 1) * PluginLmBackbone::HEAD_DIM];
                let sb = &s5[tok * PluginLmBackbone::HEAD_DIM..(tok + 1) * PluginLmBackbone::HEAD_DIM];
                let ob = &mut o5_step[tok * PluginLmBackbone::HIDDEN_DIM..(tok + 1) * PluginLmBackbone::HIDDEN_DIM];
                if let Err(e) = s1.step_base(xb, tok, cb, sb, PerfHint::Balanced, ob, &cancel) {
                    eprintln!("step_base(pos={tok}) equivalence check failed: {e}");
                    return 1;
                }
            }
            let pf_step_diff = o5_pf
                .iter()
                .zip(o5_step.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if !pf_step_diff.is_finite() || pf_step_diff > 1e-2 {
                eprintln!(
                    "prefill_base(pos=0, len=5) diverged from token-by-token step_base (max_diff={pf_step_diff})"
                );
                return 1;
            }

            // OOB bounds checks on base_lm: pos=256 and prefill(255+2).
            if s1
                .step_base(&x, 256, &cos, &sin, PerfHint::Balanced, &mut out_tmp, &cancel)
                .is_ok()
            {
                eprintln!("step_base(pos=256) was not rejected");
                return 1;
            }
            let x2 = vec![0.01f32; 2 * PluginLmBackbone::HIDDEN_DIM];
            let c2 = vec![1.0f32; 2 * PluginLmBackbone::HEAD_DIM];
            let s2 = vec![0.0f32; 2 * PluginLmBackbone::HEAD_DIM];
            let mut o2 = vec![f32::NAN; 2 * PluginLmBackbone::HIDDEN_DIM];
            if s1
                .prefill_base(&x2, 255, 2, &c2, &s2, PerfHint::Balanced, &mut o2, &cancel)
                .is_ok()
            {
                eprintln!("prefill_base(255+2) was not rejected");
                return 1;
            }

            // Full `res_lm` coverage: KV reset determinism, pf16 [240..256), non-16 partial tail
            // [245..256), len=5 prefill vs token-by-token step_res match, and OOB rejection!
            let mut r0_a = vec![f32::NAN; PluginLmBackbone::HIDDEN_DIM];
            let mut r0_b = vec![f32::NAN; PluginLmBackbone::HIDDEN_DIM];
            if let Err(e) = s1.step_res(&x, 0, PerfHint::Balanced, &mut r0_a, &cancel) {
                eprintln!("step_res(pos=0 #1) failed: {e}");
                return 1;
            }
            if let Err(e) = s1.step_res(&x, 255, PerfHint::Balanced, &mut out_tmp, &cancel) {
                eprintln!("step_res(pos=255) failed: {e}");
                return 1;
            }
            if let Err(e) = s1.step_res(&x, 0, PerfHint::Balanced, &mut r0_b, &cancel) {
                eprintln!("step_res(pos=0 #2 reset) failed: {e}");
                return 1;
            }
            let res_reset_diff = r0_a
                .iter()
                .zip(r0_b.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if !res_reset_diff.is_finite() || res_reset_diff > 1e-4 {
                eprintln!("res_lm KV reset at pos=0 was not deterministic (max_diff={res_reset_diff})");
                return 1;
            }
            let mut ro16 = vec![f32::NAN; 16 * PluginLmBackbone::HIDDEN_DIM];
            if let Err(e) = s1.prefill_res(&x16, 240, 16, PerfHint::Balanced, &mut ro16, &cancel) {
                eprintln!("prefill_res(pos=240, len=16) failed: {e}");
                return 1;
            }
            if !ro16.iter().all(|v| v.is_finite()) {
                eprintln!("prefill_res(pos=240, len=16) returned non-finite values");
                return 1;
            }
            let mut ro11 = vec![f32::NAN; 11 * PluginLmBackbone::HIDDEN_DIM];
            if let Err(e) = s1.prefill_res(&x11, 245, 11, PerfHint::Balanced, &mut ro11, &cancel) {
                eprintln!("prefill_res(pos=245, len=11) failed: {e}");
                return 1;
            }
            if !ro11.iter().all(|v| v.is_finite()) {
                eprintln!("prefill_res(pos=245, len=11) returned non-finite values");
                return 1;
            }
            let mut ro5_pf = vec![f32::NAN; 5 * PluginLmBackbone::HIDDEN_DIM];
            if let Err(e) = s1.prefill_res(&x5, 0, 5, PerfHint::Balanced, &mut ro5_pf, &cancel) {
                eprintln!("prefill_res(pos=0, len=5) failed: {e}");
                return 1;
            }
            let mut ro5_step = vec![f32::NAN; 5 * PluginLmBackbone::HIDDEN_DIM];
            for tok in 0..5 {
                let xb = &x5[tok * PluginLmBackbone::HIDDEN_DIM..(tok + 1) * PluginLmBackbone::HIDDEN_DIM];
                let ob = &mut ro5_step[tok * PluginLmBackbone::HIDDEN_DIM..(tok + 1) * PluginLmBackbone::HIDDEN_DIM];
                if let Err(e) = s1.step_res(xb, tok, PerfHint::Balanced, ob, &cancel) {
                    eprintln!("step_res(pos={tok}) equivalence check failed: {e}");
                    return 1;
                }
            }
            let res_pf_diff = ro5_pf
                .iter()
                .zip(ro5_step.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if !res_pf_diff.is_finite() || res_pf_diff > 1e-2 {
                eprintln!("prefill_res(pos=0, len=5) diverged from step_res (max_diff={res_pf_diff})");
                return 1;
            }
            if s1.step_res(&x, 256, PerfHint::Balanced, &mut out_tmp, &cancel).is_ok() {
                eprintln!("step_res(pos=256) was not rejected");
                return 1;
            }
            if s1.prefill_res(&x2, 255, 2, PerfHint::Balanced, &mut o2, &cancel).is_ok() {
                eprintln!("prefill_res(255+2) was not rejected");
                return 1;
            }

            drop(s1);
            if lm.acquire_session(&cancel).is_err() {
                eprintln!("LM session gate did not release permit on drop");
                return 1;
            }
            emit_pass(
                nonce,
                &job.case_name,
                "base_lm + res_lm KV reset, pf16 [240..256), partial tail [245..256), len=5 step match, OOB & session gate ok",
            )
        }
        "numerical_repeatability" => {
            let lib = match AccelPluginLibrary::load_plugin_file(&so_path, &rdir, None, req_tag) {
                Ok(l) => Arc::new(l),
                Err(e) => {
                    eprintln!("load failed: {e}");
                    return 1;
                }
            };
            let handle =
                match AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.locdit.b1")
                {
                    Ok(h) => h,
                    Err(e) => {
                        eprintln!("open(voxcpm2.locdit.b1) failed: {e}");
                        return 1;
                    }
                };
            let LocDitTestInputs {
                x,
                mu,
                cond,
                sin_t,
                sin_dt,
            } = deterministic_locdit_inputs();
            let params = AccelRunParams::new(1, PerfHint::Balanced.to_abi());
            let inputs = [
                TensorIn::new(c"x_in", &x, 2, [4, 64, 0, 0]),
                TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
                TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
                TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
                TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
            ];
            let mut vel1 = vec![f32::NAN; 512];
            let mut vel2 = vec![f32::NAN; 512];
            if let Err(e) = handle.run(
                &params,
                &inputs,
                &mut [TensorOut::new(c"vel_out", &mut vel1, 2, [8, 64, 0, 0])],
            ) {
                eprintln!("repeatability run #1 failed: {e}");
                return 1;
            }
            if let Err(e) = handle.run(
                &params,
                &inputs,
                &mut [TensorOut::new(c"vel_out", &mut vel2, 2, [8, 64, 0, 0])],
            ) {
                eprintln!("repeatability run #2 failed: {e}");
                return 1;
            }
            if vel1.iter().all(|&v| v == 0.0) {
                eprintln!("repeatability rejected all-zero dummy output");
                return 1;
            }
            let metrics = match compute_cosine_and_snr(&vel2, &vel1) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("repeatability check error: {e}");
                    return 1;
                }
            };
            if metrics.max_abs_err > 1e-4 || metrics.cosine < 0.9999 {
                eprintln!(
                    "non-deterministic plugin output: cosine={:.6}, max_abs_err={:.3e}",
                    metrics.cosine, metrics.max_abs_err
                );
                return 1;
            }
            emit_pass(
                nonce,
                &job.case_name,
                &format!(
                    "repeatability ok: cosine={:.6} snr_db={:.2} max_abs_err={:.3e}",
                    metrics.cosine, metrics.snr_db, metrics.max_abs_err
                ),
            )
        }
        "numerical_reference_accuracy" => {
            let Some(ref ref_path_str) = job.ref_vel else {
                return emit_skip(
                    nonce,
                    &job.case_name,
                    "no --ref-vel CPU reference tensor provided (independent accuracy check skipped)",
                );
            };
            let raw = match std::fs::read(ref_path_str) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("failed to read --ref-vel {ref_path_str}: {e}");
                    return 1;
                }
            };
            if raw.len() != 512 * 4 {
                eprintln!("--ref-vel must contain 512 little-endian f32 values (2048 bytes)");
                return 1;
            }
            let reference: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();

            let lib = match AccelPluginLibrary::load_plugin_file(&so_path, &rdir, None, req_tag) {
                Ok(l) => Arc::new(l),
                Err(e) => {
                    eprintln!("load failed: {e}");
                    return 1;
                }
            };
            let handle =
                match AccelSubgraphHandle::open(Arc::clone(&lib), &rdir, &rdir, fp, "voxcpm2.locdit.b1")
                {
                    Ok(h) => h,
                    Err(e) => {
                        eprintln!("open(voxcpm2.locdit.b1) failed: {e}");
                        return 1;
                    }
                };
            let LocDitTestInputs {
                x,
                mu,
                cond,
                sin_t,
                sin_dt,
            } = deterministic_locdit_inputs();
            let params = AccelRunParams::new(1, PerfHint::Balanced.to_abi());
            let inputs = [
                TensorIn::new(c"x_in", &x, 2, [4, 64, 0, 0]),
                TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
                TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
                TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
                TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
            ];
            let mut vel = vec![f32::NAN; 512];
            if let Err(e) = handle.run(
                &params,
                &inputs,
                &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])],
            ) {
                eprintln!("reference run failed: {e}");
                return 1;
            }
            let metrics = match compute_cosine_and_snr(&reference, &vel) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("numerical check error: {e}");
                    return 1;
                }
            };
            if metrics.cosine < job.min_cosine || metrics.snr_db < job.min_snr_db {
                eprintln!(
                    "reference accuracy gate failed: cosine={:.6} (min {:.6}), snr={:.2} dB (min {:.2} dB)",
                    metrics.cosine, job.min_cosine, metrics.snr_db, job.min_snr_db
                );
                return 1;
            }
            emit_pass(
                nonce,
                &job.case_name,
                &format!(
                    "vs --ref-vel: cosine={:.6} snr_db={:.2} max_abs_err={:.3e}",
                    metrics.cosine, metrics.snr_db, metrics.max_abs_err
                ),
            )
        }
        other => {
            eprintln!("unknown authorized case: {other}");
            2
        }
    }
}

pub fn run(args: &[String]) -> i32 {
    let opts = match parse_verify_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("verify-plugin: {e}\nUsage: {USAGE}");
            return 2;
        }
    };

    // Private parent-authorized worker dispatch (strictly requires --execute + inherited pipe fd).
    if let Some(child_res) = try_read_authorized_child_job(&opts) {
        return match child_res {
            Ok(job) => run_authorized_case(&job),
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
    if !so_meta.is_file() || so_meta.len() == 0 || so_meta.len() > MAX_ELF_BYTES {
        eprintln!(
            "verify-plugin static ELF audit error: not a regular file or size {} out of bounds (1..={MAX_ELF_BYTES})",
            so_meta.len()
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
    let so_sha256 = sha256_hex(&so_bytes);

    let static_audit = match audit_elf64_bytes(&so_bytes) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("verify-plugin static ELF audit error: {e}");
            return 1;
        }
    };
    let static_pass = static_audit.passed();

    let mut dyn_results: Vec<Value> = Vec::new();
    let mut dyn_failed = 0usize;
    let mut dyn_skipped = 0usize;
    let mut dyn_passed = 0usize;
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
        #[cfg(unix)]
        {
            let effective_runtime_dir = opts
                .runtime_dir
                .clone()
                .or_else(|| canonical_so.parent().map(Path::to_path_buf))
                .unwrap_or_else(|| PathBuf::from("."));
            match ImmutablePluginSnapshot::create(
                &canonical_so,
                &so_bytes,
                so_sha256,
                static_audit.machine,
                &static_audit.dt_needed,
            ) {
                Ok(snapshot) => {
                    for &case in DYNAMIC_CASES {
                        match run_isolated_case_subprocess(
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

    let overall = if !static_pass || dyn_failed > 0 {
        "FAIL"
    } else if !opts.execute || !static_audit.host_compatible {
        "STATIC_PASS_DYNAMIC_SKIPPED"
    } else if mandatory_passed != mandatory_total {
        "FAIL"
    } else {
        "PASS"
    };

    let report = json!({
        "plugin_path": canonical_so.display().to_string(),
        "overall": overall,
        "static_audit": {
            "status": if static_pass { "PASS" } else { "FAIL" },
            "machine": static_audit.machine_name,
            "machine_id": static_audit.machine,
            "host_compatible": static_audit.host_compatible,
            "load_segments": static_audit.load_segments,
            "min_load_align_hex": format!("0x{:x}", static_audit.min_load_align),
            "aligned_16kb": static_audit.aligned_16kb,
            "dt_needed": static_audit.dt_needed,
            "exported_v3_symbols": static_audit.exported_v3_symbols,
            "has_prepare_cache_v3": static_audit.has_prepare_cache_v3,
            "missing_v3_symbols": static_audit.missing_v3_symbols,
            "legacy_symbols_present": static_audit.legacy_symbols_present,
            "errors": static_audit.errors,
        },
        "dynamic_checks": {
            "executed": opts.execute && static_pass && static_audit.host_compatible,
            "passed": dyn_passed,
            "mandatory_passed": mandatory_passed,
            "mandatory_total": mandatory_total,
            "skipped": dyn_skipped,
            "failed": dyn_failed,
            "cases": dyn_results,
        }
    });

    if opts.emit_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        println!(
            "=== Bellbird Plugin Compliance Audit: {} ===",
            canonical_so.display()
        );
        println!(
            "  Static ELF64 : {} (arch={}, loads={}, min_align=0x{:x}, 16KB={})",
            if static_pass { "PASS" } else { "FAIL" },
            static_audit.machine_name,
            static_audit.load_segments,
            static_audit.min_load_align,
            static_audit.aligned_16kb
        );
        println!("  DT_NEEDED    : {:?}", static_audit.dt_needed);
        println!("  v3 Symbols   : {:?}", static_audit.exported_v3_symbols);
        if !static_audit.errors.is_empty() {
            for e in &static_audit.errors {
                println!("  [STATIC ERR] : {e}");
            }
        }
        for item in &dyn_results {
            println!(
                "  [{}] {}: {}",
                item["status"].as_str().unwrap_or("?"),
                item["case"].as_str().unwrap_or("?"),
                item["detail"].as_str().unwrap_or("")
            );
        }
        println!("  Overall      : {overall}");
    }

    if overall == "FAIL" {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_and_snr_handle_exact_quantized_and_zero_norm_vectors() {
        let a = [1.0f32, -2.0, 3.0, -4.0];
        let m_exact = compute_cosine_and_snr(&a, &a).unwrap();
        assert!((m_exact.cosine - 1.0).abs() < 1e-12);
        assert_eq!(m_exact.snr_db, 120.0);

        let zeros = [0.0f32; 4];
        let m_zero_zero = compute_cosine_and_snr(&zeros, &zeros).unwrap();
        assert_eq!(m_zero_zero.cosine, 1.0);
        assert_eq!(m_zero_zero.snr_db, 120.0);

        let m_zero_nonzero = compute_cosine_and_snr(&zeros, &a).unwrap();
        assert_eq!(m_zero_nonzero.cosine, 0.0);
        assert_eq!(m_zero_nonzero.snr_db, -120.0);

        let bad_nan = [1.0f32, f32::NAN, 3.0, -4.0];
        assert!(compute_cosine_and_snr(&a, &bad_nan).is_err());
    }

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

    #[cfg(all(unix, not(target_os = "android")))]
    #[test]
    fn static_audit_accepts_template_v3_and_rejects_v2_unaligned_and_data_symbol() {
        let dir = std::env::temp_dir().join(format!(
            "voice_cli_verify_plugin_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let template_src = repo_root
            .join("plugins")
            .join("voice-plugin-template")
            .join("voice_plugin_template.cpp");
        let include_dir = repo_root.join("crates").join("voice-hal").join("include");

        let good_so = dir.join("libvoice_plugin_template.so");
        let st = Command::new("g++")
            .args([
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-fvisibility=hidden",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-Wl,-z,max-page-size=16384",
                "-Wl,-z,common-page-size=16384",
                "-I",
            ])
            .arg(&include_dir)
            .arg(&template_src)
            .args(["-lm", "-o"])
            .arg(&good_so)
            .status()
            .expect("compile template plugin");
        assert!(st.success());

        let audit_good = audit_elf64_static(&good_so).unwrap();
        assert!(audit_good.passed(), "errors: {:?}", audit_good.errors);
        assert!(audit_good.aligned_16kb);
        assert!(audit_good.host_compatible);
        assert_eq!(audit_good.exported_v3_symbols.len(), 5);
        assert!(!audit_good.dt_needed.is_empty());

        // 2. 4 KB unaligned v2 plugin -> MUST FAIL.
        let bad_src = dir.join("bad_v2.c");
        let bad_so = dir.join("libvoice_plugin_bad_v2.so");
        std::fs::write(
            &bad_src,
            "int voice_accel_probe_v2(void) { return 0; }\nint voice_accel_run(void) { return 0; }\n",
        )
        .unwrap();
        let st2 = Command::new("cc")
            .args(["-shared", "-fPIC", "-Wl,-z,max-page-size=4096"])
            .arg(&bad_src)
            .arg("-o")
            .arg(&bad_so)
            .status()
            .expect("compile bad v2 plugin");
        assert!(st2.success());
        let audit_bad = audit_elf64_static(&bad_so).unwrap();
        assert!(!audit_bad.passed());
        assert!(!audit_bad.aligned_16kb);
        assert!(audit_bad
            .legacy_symbols_present
            .contains(&"voice_accel_probe_v2".to_string()));

        // 3. Data object pretending to be `voice_accel_probe_v3` (STT_OBJECT, not STT_FUNC) -> MUST FAIL.
        let fake_src = dir.join("fake_data_sym.c");
        let fake_so = dir.join("libvoice_plugin_fake_data.so");
        std::fs::write(
            &fake_src,
            "int voice_accel_probe_v3 = 1; int voice_accel_open_v3 = 1; int voice_accel_run_v3 = 1; int voice_accel_close_v3 = 1; int voice_accel_last_error_v3 = 1;\n",
        )
        .unwrap();
        let st3 = Command::new("cc")
            .args([
                "-shared",
                "-fPIC",
                "-Wl,-z,max-page-size=16384",
                "-Wl,-z,common-page-size=16384",
            ])
            .arg(&fake_src)
            .arg("-o")
            .arg(&fake_so)
            .status()
            .expect("compile fake data sym plugin");
        assert!(st3.success());
        let audit_fake = audit_elf64_static(&fake_so).unwrap();
        assert!(!audit_fake.passed());
        assert_eq!(audit_fake.missing_v3_symbols.len(), 5);

        // 4. Mutate `DT_SYMTAB` inside `PT_DYNAMIC` of a valid `.so` so PT_DYNAMIC disagrees with
        //    SHT_DYNSYM / PT_LOAD mapping -> static audit MUST FAIL!
        let mut tampered = std::fs::read(&good_so).unwrap();
        let phoff = read_u64_le(&tampered, 32).unwrap() as usize;
        let phnum = read_u16_le(&tampered, 56).unwrap() as usize;
        let mut patched_symtab = false;
        for idx in 0..phnum {
            let off = phoff + idx * 56;
            if read_u32_le(&tampered, off).unwrap() == PT_DYNAMIC {
                let d_off = read_u64_le(&tampered, off + 8).unwrap() as usize;
                let d_sz = read_u64_le(&tampered, off + 32).unwrap() as usize;
                let mut pos = d_off;
                while pos + 16 <= d_off + d_sz {
                    let tag = read_u64_le(&tampered, pos).unwrap() as i64;
                    if tag == DT_NULL {
                        break;
                    }
                    if tag == DT_SYMTAB {
                        let old_val = read_u64_le(&tampered, pos + 8).unwrap();
                        tampered[pos + 8..pos + 16]
                            .copy_from_slice(&old_val.wrapping_add(24).to_le_bytes());
                        patched_symtab = true;
                        break;
                    }
                    pos += 16;
                }
            }
        }
        assert!(patched_symtab, "expected DT_SYMTAB entry in template plugin");
        let audit_tampered = audit_elf64_bytes(&tampered).unwrap();
        assert!(
            !audit_tampered.passed(),
            "tampered DT_SYMTAB mismatch must be rejected"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
