//! Unified bounds-checked pure-Rust ELF64 parser and static ABI v3 audit.

use std::collections::HashSet;
#[cfg(test)]
use std::path::Path;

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

pub(crate) const MAX_ELF_BYTES: u64 = 128 * 1024 * 1024;
const MAX_PHNUM: usize = 4096;
const MAX_SHNUM: usize = 16384;
const MAX_DYNSYM_ENTRIES: usize = 1_000_000;
const MAX_DT_NEEDED: usize = 256;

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
    pub has_diag_sink_v3: bool,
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

pub(crate) fn is_safe_dso_basename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 160
        && !name.starts_with('.')
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && name.bytes().all(|b| (0x20..0x7f).contains(&b))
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

fn fail_or_record(strict: bool, errors: &mut Vec<String>, msg: String) -> Result<(), String> {
    if strict {
        Err(msg)
    } else {
        errors.push(msg);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct LoadSeg {
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

impl LoadSeg {
    fn map_vaddr(load_segs: &[Self], total_len: usize, vaddr: u64, size: u64) -> Option<(usize, usize)> {
        for seg in load_segs {
            if vaddr >= seg.p_vaddr {
                let delta = vaddr - seg.p_vaddr;
                let end_in_seg = delta.checked_add(size)?;
                if end_in_seg <= seg.p_filesz {
                    let foff = usize::try_from(seg.p_offset.checked_add(delta)?).ok()?;
                    let fend = foff.checked_add(usize::try_from(size).ok()?)?;
                    if fend <= total_len {
                        return Some((foff, fend));
                    }
                }
            }
        }
        None
    }
}

struct ParsedHeaderAndPhdrs {
    machine: u16,
    e_shoff: usize,
    e_shentsize: usize,
    e_shnum: usize,
    load_segs: Vec<LoadSeg>,
    pt_dynamic_range: Option<(usize, usize)>,
}

struct ParsedPtDynamic {
    dt_needed: Vec<String>,
    dt_symtab_vaddr: Option<u64>,
    dt_syment: Option<u64>,
    dt_strtab_vaddr: Option<u64>,
    dt_strsz: Option<u64>,
    dt_strtab_file_range: Option<(usize, usize)>,
}

fn parse_elf64_header_and_phdrs(
    bytes: &[u8],
    strict: bool,
    errors: &mut Vec<String>,
) -> Result<ParsedHeaderAndPhdrs, String> {
    if strict {
        if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 || bytes[5] != 1 {
            return Err("not a little-endian ELF64 binary".to_string());
        }
    } else {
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
    }
    let e_type = read_u16_le(bytes, 16)?;
    if e_type != 3 {
        return Err(if strict {
            format!("expected ET_DYN shared library, got e_type={e_type}")
        } else {
            format!("expected shared object ET_DYN (3), got e_type={e_type}")
        });
    }
    let machine = read_u16_le(bytes, 18)?;
    let e_phoff = usize::try_from(read_u64_le(bytes, 32)?).map_err(|_| "e_phoff overflow")?;
    let e_shoff = usize::try_from(read_u64_le(bytes, 40)?).map_err(|_| "e_shoff overflow")?;
    let e_phentsize = read_u16_le(bytes, 54)? as usize;
    let e_phnum = read_u16_le(bytes, 56)? as usize;
    let e_shentsize = read_u16_le(bytes, 58)? as usize;
    let e_shnum = read_u16_le(bytes, 60)? as usize;

    if strict {
        if e_phnum == 0 || e_phnum > MAX_PHNUM || e_phentsize != 56 {
            return Err("invalid ELF64 program headers".to_string());
        }
    } else {
        if e_phnum > MAX_PHNUM {
            return Err(format!("e_phnum={e_phnum} exceeds cap {MAX_PHNUM}"));
        }
        if e_shnum > MAX_SHNUM {
            return Err(format!("e_shnum={e_shnum} exceeds cap {MAX_SHNUM}"));
        }
    }

    let mut load_segs = Vec::new();
    let mut pt_dynamic_range: Option<(usize, usize)> = None;

    if e_phnum > 0 {
        if !strict && e_phentsize != 56 {
            return Err(format!(
                "invalid ELF64 e_phentsize={e_phentsize} (expected 56)"
            ));
        }
        let ph_total = e_phnum
            .checked_mul(56)
            .and_then(|v| e_phoff.checked_add(v))
            .ok_or(if strict {
                "ph overflow"
            } else {
                "program header table overflow"
            })?;
        let ph_table = bytes.get(e_phoff..ph_total).ok_or(if strict {
            "ph past EOF"
        } else {
            "program header table extends past EOF"
        })?;

        for ph in ph_table.as_chunks::<56>().0 {
            let p_type = read_u32_le(ph, 0)?;
            let p_flags = read_u32_le(ph, 4)?;
            let p_offset = read_u64_le(ph, 8)?;
            let p_vaddr = read_u64_le(ph, 16)?;
            let p_filesz = read_u64_le(ph, 32)?;
            let p_memsz = read_u64_le(ph, 40)?;
            let p_align = read_u64_le(ph, 48)?;

            if p_type == PT_LOAD {
                let end = p_offset.checked_add(p_filesz).ok_or(if strict {
                    "PT_LOAD offset+filesz overflow"
                } else {
                    "PT_LOAD p_offset + p_filesz overflow"
                })?;
                if end > bytes.len() as u64 {
                    fail_or_record(
                        strict,
                        errors,
                        if strict {
                            "PT_LOAD segment extends past EOF".to_string()
                        } else {
                            format!(
                                "PT_LOAD segment extends past EOF (offset=0x{p_offset:x}, filesz=0x{p_filesz:x})"
                            )
                        },
                    )?;
                }
                load_segs.push(LoadSeg {
                    p_flags,
                    p_offset,
                    p_vaddr,
                    p_filesz,
                    p_memsz,
                    p_align,
                });
            } else if p_type == PT_DYNAMIC {
                if pt_dynamic_range.is_some() {
                    fail_or_record(
                        strict,
                        errors,
                        if strict {
                            "duplicate PT_DYNAMIC program headers".to_string()
                        } else {
                            "ELF contains duplicate PT_DYNAMIC program headers".to_string()
                        },
                    )?;
                }
                let start = usize::try_from(p_offset).map_err(|_| "PT_DYNAMIC offset overflow")?;
                let sz = usize::try_from(p_filesz).map_err(|_| "PT_DYNAMIC size overflow")?;
                let end = start.checked_add(sz).ok_or("PT_DYNAMIC range overflow")?;
                if strict {
                    if end > bytes.len() || !sz.is_multiple_of(16) {
                        return Err("PT_DYNAMIC out of bounds or misaligned".to_string());
                    }
                } else if end > bytes.len() {
                    return Err("PT_DYNAMIC extends past EOF".to_string());
                }
                pt_dynamic_range = Some((start, end));
            }
        }
    }

    Ok(ParsedHeaderAndPhdrs {
        machine,
        e_shoff,
        e_shentsize,
        e_shnum,
        load_segs,
        pt_dynamic_range,
    })
}

fn validate_load_segments(
    load_segs: &[LoadSeg],
    total_len: usize,
    strict: bool,
    errors: &mut Vec<String>,
) -> Result<(u64, bool), String> {
    if load_segs.is_empty() {
        fail_or_record(
            strict,
            errors,
            if strict {
                "shared library missing PT_LOAD segments".to_string()
            } else {
                "ELF contains zero PT_LOAD segments".to_string()
            },
        )?;
        return Ok((0, false));
    }

    let mut min_load_align = u64::MAX;
    let mut all_aligns_valid = true;
    for seg in load_segs {
        if seg.p_offset.saturating_add(seg.p_filesz) > total_len as u64 {
            all_aligns_valid = false;
        }
        if seg.p_memsz < seg.p_filesz {
            fail_or_record(
                strict,
                errors,
                format!(
                    "PT_LOAD p_memsz (0x{:x}) < p_filesz (0x{:x})",
                    seg.p_memsz, seg.p_filesz
                ),
            )?;
            all_aligns_valid = false;
        }
        if !seg.p_align.is_power_of_two() || seg.p_align < 0x4000 {
            all_aligns_valid = false;
        } else if (seg.p_offset % seg.p_align) != (seg.p_vaddr % seg.p_align) {
            fail_or_record(
                strict,
                errors,
                format!(
                    "PT_LOAD fails alignment congruence (p_offset=0x{:x}, p_vaddr=0x{:x}, p_align=0x{:x})",
                    seg.p_offset, seg.p_vaddr, seg.p_align
                ),
            )?;
            all_aligns_valid = false;
        }
        min_load_align = min_load_align.min(seg.p_align);
    }

    let aligned_16kb = all_aligns_valid && min_load_align >= 0x4000;
    if !aligned_16kb {
        fail_or_record(
            strict,
            errors,
            format!(
                "PT_LOAD alignment 0x{min_load_align:x} invalid or < 0x4000 (16 KB Android page-size requirement)"
            ),
        )?;
    }

    Ok((min_load_align, aligned_16kb))
}

fn parse_pt_dynamic(
    bytes: &[u8],
    load_segs: &[LoadSeg],
    dyn_range: (usize, usize),
    strict: bool,
    errors: &mut Vec<String>,
) -> Result<ParsedPtDynamic, String> {
    let dyn_bytes = &bytes[dyn_range.0..dyn_range.1];
    if !dyn_bytes.len().is_multiple_of(16) {
        fail_or_record(
            strict,
            errors,
            if strict {
                "PT_DYNAMIC out of bounds or misaligned".to_string()
            } else {
                "PT_DYNAMIC size is not a multiple of 16 bytes".to_string()
            },
        )?;
    }

    let mut needed_offs = Vec::new();
    let mut dt_symtab_vaddr: Option<u64> = None;
    let mut dt_syment: Option<u64> = None;
    let mut dt_strtab_vaddr: Option<u64> = None;
    let mut dt_strsz: Option<u64> = None;

    for entry in dyn_bytes.as_chunks::<16>().0 {
        let d_tag = read_u64_le(entry, 0)? as i64;
        let d_val = read_u64_le(entry, 8)?;
        if d_tag == DT_NULL {
            break;
        }
        if d_tag == DT_NEEDED {
            if needed_offs.len() >= MAX_DT_NEEDED {
                fail_or_record(
                    strict,
                    errors,
                    if strict {
                        format!("DT_NEEDED count exceeds cap {MAX_DT_NEEDED}")
                    } else {
                        format!("DT_NEEDED entry count exceeds cap {MAX_DT_NEEDED}")
                    },
                )?;
                break;
            }
            needed_offs.push(usize::try_from(d_val).map_err(|_| "DT_NEEDED offset overflow")?);
        } else if d_tag == DT_STRTAB {
            if dt_strtab_vaddr.is_some() {
                fail_or_record(
                    strict,
                    errors,
                    if strict {
                        "duplicate DT_STRTAB entry".to_string()
                    } else {
                        "PT_DYNAMIC contains duplicate DT_STRTAB entries".to_string()
                    },
                )?;
            }
            dt_strtab_vaddr = Some(d_val);
        } else if d_tag == DT_STRSZ {
            if dt_strsz.is_some() {
                fail_or_record(
                    strict,
                    errors,
                    if strict {
                        "duplicate DT_STRSZ entry".to_string()
                    } else {
                        "PT_DYNAMIC contains duplicate DT_STRSZ entries".to_string()
                    },
                )?;
            }
            dt_strsz = Some(d_val);
        } else if !strict && d_tag == DT_SYMTAB {
            if dt_symtab_vaddr.is_some() {
                errors.push("PT_DYNAMIC contains duplicate DT_SYMTAB entries".to_string());
            }
            dt_symtab_vaddr = Some(d_val);
        } else if !strict && d_tag == DT_SYMENT {
            if dt_syment.is_some() {
                errors.push("PT_DYNAMIC contains duplicate DT_SYMENT entries".to_string());
            }
            dt_syment = Some(d_val);
        }
    }

    if !strict {
        if dt_symtab_vaddr.is_none() {
            errors.push("PT_DYNAMIC missing required DT_SYMTAB entry".to_string());
        }
        match dt_syment {
            Some(24) => {}
            Some(other) => {
                errors.push(format!("PT_DYNAMIC invalid DT_SYMENT={other} (expected 24)"));
            }
            None => errors.push("PT_DYNAMIC missing required DT_SYMENT entry".to_string()),
        }
    }

    let mut dt_needed = Vec::new();
    let mut dt_strtab_file_range = None;
    match (dt_strtab_vaddr, dt_strsz) {
        (Some(va), Some(sz)) if sz > 0 && sz <= MAX_ELF_BYTES => {
            if let Some((s_start, s_end)) = LoadSeg::map_vaddr(load_segs, bytes.len(), va, sz) {
                dt_strtab_file_range = Some((s_start, s_end));
                let str_bytes = &bytes[s_start..s_end];
                for off in needed_offs {
                    match read_cstr_bounded(str_bytes, off, 256) {
                        Ok(lib) if is_safe_dso_basename(&lib) => dt_needed.push(lib),
                        Ok(lib) => fail_or_record(
                            strict,
                            errors,
                            if strict {
                                format!("unsafe DT_NEEDED library name `{lib}`")
                            } else {
                                format!("unsafe or empty DT_NEEDED library name `{lib}`")
                            },
                        )?,
                        Err(e) => fail_or_record(
                            strict,
                            errors,
                            if strict {
                                e
                            } else {
                                format!("invalid DT_NEEDED entry: {e}")
                            },
                        )?,
                    }
                }
            } else {
                fail_or_record(
                    strict,
                    errors,
                    if strict {
                        "DT_STRTAB does not map inside any PT_LOAD segment".to_string()
                    } else {
                        "DT_STRTAB/DT_STRSZ does not map inside any PT_LOAD segment".to_string()
                    },
                )?;
            }
        }
        _ => fail_or_record(
            strict,
            errors,
            if strict {
                "missing valid DT_STRTAB/DT_STRSZ".to_string()
            } else {
                "PT_DYNAMIC missing valid required DT_STRTAB/DT_STRSZ entries".to_string()
            },
        )?,
    }

    Ok(ParsedPtDynamic {
        dt_needed,
        dt_symtab_vaddr,
        dt_syment,
        dt_strtab_vaddr,
        dt_strsz,
        dt_strtab_file_range,
    })
}

/// Strict ELF64 `PT_DYNAMIC`/`DT_NEEDED` parser used when staging local sibling dependencies.
#[cfg(unix)]
pub(crate) fn parse_elf64_dynamic_needed_strict(bytes: &[u8]) -> Result<(u16, Vec<String>), String> {
    let mut errors = Vec::new();
    let hdr = parse_elf64_header_and_phdrs(bytes, true, &mut errors)?;
    validate_load_segments(&hdr.load_segs, bytes.len(), true, &mut errors)?;
    let dyn_range = hdr
        .pt_dynamic_range
        .ok_or("shared library missing PT_DYNAMIC program header")?;
    let dyn_info = parse_pt_dynamic(bytes, &hdr.load_segs, dyn_range, true, &mut errors)?;
    Ok((hdr.machine, dyn_info.dt_needed))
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

pub(crate) fn audit_elf64_bytes(bytes: &[u8]) -> Result<StaticElfAudit, String> {
    let mut errors = Vec::new();
    let hdr = parse_elf64_header_and_phdrs(bytes, false, &mut errors)?;
    let machine = hdr.machine;
    if machine != EM_X86_64 && machine != EM_AARCH64 {
        errors.push(format!(
            "unsupported ELF machine {machine} (supported: x86_64={EM_X86_64}, aarch64={EM_AARCH64})"
        ));
    }

    let load_segments = hdr.load_segs.len();
    let (min_load_align, aligned_16kb) =
        validate_load_segments(&hdr.load_segs, bytes.len(), false, &mut errors)?;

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

    let mut shdrs = Vec::with_capacity(hdr.e_shnum);
    if hdr.e_shnum > 0 {
        if hdr.e_shentsize != 64 {
            return Err(format!(
                "invalid ELF64 e_shentsize={} (expected 64)",
                hdr.e_shentsize
            ));
        }
        let sh_total = hdr
            .e_shnum
            .checked_mul(64)
            .and_then(|v| hdr.e_shoff.checked_add(v))
            .ok_or("section header table overflow")?;
        let sh_table = bytes
            .get(hdr.e_shoff..sh_total)
            .ok_or("section header table extends past EOF")?;
        for sh in sh_table.as_chunks::<64>().0 {
            shdrs.push(Shdr {
                sh_type: read_u32_le(sh, 4)?,
                sh_flags: read_u64_le(sh, 8)?,
                sh_addr: read_u64_le(sh, 16)?,
                sh_offset: usize::try_from(read_u64_le(sh, 24)?).map_err(|_| "sh_offset overflow")?,
                sh_size: usize::try_from(read_u64_le(sh, 32)?).map_err(|_| "sh_size overflow")?,
                sh_link: read_u32_le(sh, 40)? as usize,
                sh_entsize: usize::try_from(read_u64_le(sh, 56)?)
                    .map_err(|_| "sh_entsize overflow")?,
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

    let (dt_needed, dt_symtab_vaddr, dt_strtab_vaddr, dt_strsz, dt_strtab_file_range) =
        if let Some(dyn_range) = hdr.pt_dynamic_range {
            let d = parse_pt_dynamic(bytes, &hdr.load_segs, dyn_range, false, &mut errors)?;
            let _ = d.dt_syment;
            (
                d.dt_needed,
                d.dt_symtab_vaddr,
                d.dt_strtab_vaddr,
                d.dt_strsz,
                d.dt_strtab_file_range,
            )
        } else {
            errors.push("shared library missing PT_DYNAMIC program header".to_string());
            (Vec::new(), None, None, None, None)
        };

    let mut dynamic_sec_count = 0usize;
    for &sh in &shdrs {
        if sh.sh_type == SHT_DYNAMIC {
            dynamic_sec_count += 1;
            if dynamic_sec_count > 1 {
                errors.push("ELF contains duplicate SHT_DYNAMIC sections".to_string());
                continue;
            }
            if let Some((dyn_start, dyn_end)) = hdr.pt_dynamic_range {
                if sh.sh_offset != dyn_start || sh.sh_size != (dyn_end - dyn_start) {
                    errors.push(
                        "SHT_DYNAMIC section disagrees with PT_DYNAMIC program header".to_string(),
                    );
                }
            }
            if sh.sh_entsize != 0 && sh.sh_entsize != 16 {
                errors.push(format!(
                    "invalid SHT_DYNAMIC sh_entsize={} (expected 16)",
                    sh.sh_entsize
                ));
            }
        }
    }

    let vaddr_in_exec_pt_load = |vaddr: u64| -> bool {
        hdr.load_segs.iter().any(|seg| {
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
            errors.push(format!(
                "invalid SHT_DYNSYM sh_entsize={} (expected 24)",
                sh.sh_entsize
            ));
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
            match LoadSeg::map_vaddr(&hdr.load_segs, bytes.len(), expected_symtab, sh.sh_size as u64)
            {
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
            errors.push(format!(
                "SHT_DYNSYM entry count {entry_count} exceeds cap {MAX_DYNSYM_ENTRIES}"
            ));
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
    let has_diag_sink_v3 = if all_defined_exports.contains("voice_accel_set_diag_sink_v3") {
        if valid_v3_funcs.contains("voice_accel_set_diag_sink_v3") {
            exported_v3_symbols.push("voice_accel_set_diag_sink_v3".to_string());
            true
        } else {
            errors.push(
                "optional export `voice_accel_set_diag_sink_v3` is present but not a valid executable STT_FUNC/STV_DEFAULT symbol"
                    .to_string(),
            );
            false
        }
    } else {
        false
    };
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
        has_diag_sink_v3,
        legacy_symbols_present,
        errors,
    })
}

#[cfg(all(unix, not(target_os = "android")))]
#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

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
        assert!(!audit_good.has_diag_sink_v3);
        assert!(!audit_good.dt_needed.is_empty());

        // 1b. Optional `voice_accel_set_diag_sink_v3` extension export -> MUST PASS and report true.
        let ext_src = dir.join("diag_ext.c");
        let ext_so = dir.join("libvoice_plugin_diag_ext.so");
        std::fs::write(
            &ext_src,
            "int voice_accel_probe_v3(void){return 0;} int voice_accel_open_v3(void){return 0;} int voice_accel_run_v3(void){return 0;} int voice_accel_close_v3(void){return 0;} const char* voice_accel_last_error_v3(void){return \"\";} int voice_accel_set_diag_sink_v3(void* s){(void)s;return 0;}\n",
        )
        .unwrap();
        let st_ext = Command::new("cc")
            .args([
                "-shared",
                "-fPIC",
                "-Wl,-z,max-page-size=16384",
                "-Wl,-z,common-page-size=16384",
            ])
            .arg(&ext_src)
            .arg("-o")
            .arg(&ext_so)
            .status()
            .expect("compile diag ext plugin");
        assert!(st_ext.success());
        let audit_ext = audit_elf64_static(&ext_so).unwrap();
        assert!(audit_ext.passed(), "errors: {:?}", audit_ext.errors);
        assert!(audit_ext.has_diag_sink_v3);
        assert!(audit_ext
            .exported_v3_symbols
            .contains(&"voice_accel_set_diag_sink_v3".to_string()));

        // 1c. Invalid optional `voice_accel_set_diag_sink_v3` (STT_OBJECT data symbol) -> MUST FAIL.
        let bad_ext_src = dir.join("bad_diag_ext.c");
        let bad_ext_so = dir.join("libvoice_plugin_bad_diag_ext.so");
        std::fs::write(
            &bad_ext_src,
            "int voice_accel_probe_v3(void){return 0;} int voice_accel_open_v3(void){return 0;} int voice_accel_run_v3(void){return 0;} int voice_accel_close_v3(void){return 0;} const char* voice_accel_last_error_v3(void){return \"\";} int voice_accel_set_diag_sink_v3 = 7;\n",
        )
        .unwrap();
        let st_bad_ext = Command::new("cc")
            .args([
                "-shared",
                "-fPIC",
                "-Wl,-z,max-page-size=16384",
                "-Wl,-z,common-page-size=16384",
            ])
            .arg(&bad_ext_src)
            .arg("-o")
            .arg(&bad_ext_so)
            .status()
            .expect("compile bad diag ext plugin");
        assert!(st_bad_ext.success());
        let audit_bad_ext = audit_elf64_static(&bad_ext_so).unwrap();
        assert!(
            !audit_bad_ext.passed(),
            "STT_OBJECT voice_accel_set_diag_sink_v3 must fail static audit"
        );
        assert!(audit_bad_ext
            .errors
            .iter()
            .any(|e| e.contains("voice_accel_set_diag_sink_v3")));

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

    #[test]
    fn parse_dynamic_needed_strict_enforces_load_segment_invariants() {
        let dir = std::env::temp_dir().join(format!(
            "voice_cli_elf_strict_load_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let src = dir.join("dep.c");
        let ok_so = dir.join("libdep_16k.so");
        let unaligned_so = dir.join("libdep_4k.so");
        std::fs::write(&src, "int dep_fn(void) { return 42; }\n").unwrap();

        let st_ok = Command::new("cc")
            .args([
                "-shared",
                "-fPIC",
                "-Wl,-z,max-page-size=16384",
                "-Wl,-z,common-page-size=16384",
            ])
            .arg(&src)
            .arg("-o")
            .arg(&ok_so)
            .status()
            .expect("compile 16KB dep");
        assert!(st_ok.success());

        let ok_bytes = std::fs::read(&ok_so).unwrap();
        assert!(parse_elf64_dynamic_needed_strict(&ok_bytes).is_ok());

        // 1. 4 KB PT_LOAD alignment -> MUST FAIL.
        let st_4k = Command::new("cc")
            .args(["-shared", "-fPIC", "-Wl,-z,max-page-size=4096"])
            .arg(&src)
            .arg("-o")
            .arg(&unaligned_so)
            .status()
            .expect("compile 4KB dep");
        assert!(st_4k.success());
        let bad_4k = std::fs::read(&unaligned_so).unwrap();
        let err_4k = parse_elf64_dynamic_needed_strict(&bad_4k).unwrap_err();
        assert!(err_4k.contains("0x4000"), "unexpected 4KB err: {err_4k}");

        // Find first non-empty PT_LOAD program header to mutate in-place.
        let phoff = read_u64_le(&ok_bytes, 32).unwrap() as usize;
        let phnum = read_u16_le(&ok_bytes, 56).unwrap() as usize;
        let load_off = (0..phnum)
            .map(|i| phoff + i * 56)
            .find(|&off| {
                read_u32_le(&ok_bytes, off).unwrap() == PT_LOAD
                    && read_u64_le(&ok_bytes, off + 32).unwrap() > 0
            })
            .expect("expected non-empty PT_LOAD segment");

        // 2. p_memsz < p_filesz -> MUST FAIL.
        let mut bad_memsz = ok_bytes.clone();
        let p_filesz = read_u64_le(&bad_memsz, load_off + 32).unwrap();
        bad_memsz[load_off + 40..load_off + 48].copy_from_slice(&(p_filesz - 1).to_le_bytes());
        let err_memsz = parse_elf64_dynamic_needed_strict(&bad_memsz).unwrap_err();
        assert!(
            err_memsz.contains("p_memsz"),
            "unexpected p_memsz err: {err_memsz}"
        );

        // 3. Failed alignment congruence ((p_offset % p_align) != (p_vaddr % p_align)) -> MUST FAIL.
        let mut bad_congr = ok_bytes.clone();
        let p_vaddr = read_u64_le(&bad_congr, load_off + 16).unwrap();
        bad_congr[load_off + 16..load_off + 24]
            .copy_from_slice(&p_vaddr.wrapping_add(0x1000).to_le_bytes());
        let err_congr = parse_elf64_dynamic_needed_strict(&bad_congr).unwrap_err();
        assert!(
            err_congr.contains("alignment congruence"),
            "unexpected congruence err: {err_congr}"
        );

        // Verify original strict diagnostic wording is preserved on malformed header.
        let err_hdr = parse_elf64_dynamic_needed_strict(b"not-elf").unwrap_err();
        assert_eq!(err_hdr, "not a little-endian ELF64 binary");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
