//! On-device ISA-specific `.repack` cache for device-independent `.qtts` weights.
//!
//! Architecture:
//! - `.qtts` ships ONE canonical device-independent weight layout (`Q4_0_G32`).
//! - On first launch on a device (e.g. Xiaomi 15 SM8750 `arm_i8mm` or SM8850 `arm_sme2`),
//!   `RepackCache::open_or_build` checks `<cache_dir>/<fingerprint>_<isa>_v3.repack`.
//! - Cache hit: checks the source content, runtime layout and portable headers before reuse.
//! - Cache miss: repacks all `Q4_0_G32` tensors using the device's optimal KleidiAI packer
//!   into a unique temporary file, syncs, validates and atomically renames it.

use std::collections::HashMap;
use std::fs::{self, File};
#[cfg(not(unix))]
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(unix)]
use std::sync::Mutex;

use memmap2::Mmap;

use crate::kleidiai::{
    query_q4_layout, repack_q4_g32_into, KaiLayoutInfo, RepackedQ4View,
};
use crate::quant::CanonicalQ4G32;
use crate::topology::IsaTier;

pub const REPACK_MAGIC: &[u8; 8] = b"QRPK0003";
pub const REPACK_SCHEMA_VERSION: u32 = 3;
const REPACK_HEADER_BYTES: usize = 64;

/// Descriptor of a canonical `Q4_0_G32` tensor to be repacked into `.repack`.
pub struct CanonicalQ4Source<'a> {
    pub name: &'a str,
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
    /// Raw `.qtts` canonical payload (`[scales_bf16 | pad64 | quants_qsu4]`).
    pub canonical_payload: &'a [u8],
    pub bias_opt: Option<&'a [f32]>,
}

#[derive(Debug, Clone)]
struct RepackTensorEntry {
    n: usize,
    k: usize,
    bl: usize,
    layout: KaiLayoutInfo,
    data_offset: usize,
    data_len: usize,
}

/// Zero-copy `mmap`-backed `.repack` cache ready for inference.
pub struct RepackCache {
    path: PathBuf,
    isa: IsaTier,
    model_fingerprint: [u8; 16],
    was_cache_hit: bool,
    mmap: Mmap,
    entries: HashMap<String, RepackTensorEntry>,
}

impl RepackCache {
    pub fn cache_file_path(
        cache_dir: &Path,
        model_fingerprint: &[u8; 16],
        isa: IsaTier,
    ) -> PathBuf {
        let hex = hex_16(model_fingerprint);
        cache_dir.join(format!(
            "{hex}_{}_v{REPACK_SCHEMA_VERSION}.repack",
            isa.cache_tag()
        ))
    }

    /// Open an existing validated `.repack` cache or build it atomically from canonical `.qtts` tensors.
    pub fn open_or_build<'a>(
        cache_dir: &Path,
        model_fingerprint: [u8; 16],
        isa: IsaTier,
        sources: &[CanonicalQ4Source<'a>],
    ) -> Result<Self, String> {
        fs::create_dir_all(cache_dir).map_err(|e| {
            format!(
                "failed to create repack cache_dir {}: {e}",
                cache_dir.display()
            )
        })?;
        let final_path = Self::cache_file_path(cache_dir, &model_fingerprint, isa);

        Self::build_and_open(&final_path, model_fingerprint, isa, sources)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn isa(&self) -> IsaTier {
        self.isa
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model_fingerprint
    }

    pub fn was_cache_hit(&self) -> bool {
        self.was_cache_hit
    }

    pub fn tensor_count(&self) -> usize {
        self.entries.len()
    }

    /// Zero-copy borrow of a repacked tensor directly from the `mmap`'d `.repack` file.
    pub fn get(&self, name: &str) -> Option<RepackedQ4View<'_>> {
        let e = self.entries.get(name)?;
        let slice = self.mmap.get(e.data_offset..e.data_offset + e.data_len)?;
        // Safety invariant: every entry's layout, offset, alignment, and portable header were
        // validated when `self.mmap` was opened.
        Some(RepackedQ4View::from_validated_parts(
            self.isa, e.n, e.k, e.bl, e.layout, slice,
        ))
    }

    fn build_and_open<'a>(
        final_path: &Path,
        model_fingerprint: [u8; 16],
        isa: IsaTier,
        sources: &[CanonicalQ4Source<'a>],
    ) -> Result<Self, String> {
        let count = u32::try_from(sources.len()).map_err(|_| "too many Q4 sources")?;
        let mut index_buf = Vec::new();
        let mut entries_meta = Vec::with_capacity(sources.len());

        // Compute deterministic 64-byte aligned offsets for all repacked tensors
        let mut entries = HashMap::with_capacity(sources.len());
        let mut cursor = REPACK_HEADER_BYTES;
        for src in sources {
            let layout = query_q4_layout(isa, src.n, src.k, src.group_size)?;
            let data_offset = cursor;
            let data_len = layout.packed_bytes;
            if src.name.is_empty()
                || src.bias_opt.is_some_and(|b| b.len() != src.n)
                || CanonicalQ4G32::split_payload(
                    src.canonical_payload,
                    src.n,
                    src.k,
                    src.group_size,
                )
                .is_none()
            {
                return Err(format!("invalid Q4 source {}", src.name));
            }
            cursor = data_offset
                .checked_add(data_len)
                .and_then(|v| v.checked_add(63))
                .ok_or("repack offset overflow")?
                & !63;
            let entry = RepackTensorEntry {
                n: src.n,
                k: src.k,
                bl: src.group_size,
                layout,
                data_offset,
                data_len,
            };
            if entries.insert(src.name.to_owned(), entry).is_some() {
                return Err("duplicate Q4 source".into());
            }
            entries_meta.push((src, layout, data_offset, data_len));
        }
        let index_offset = cursor;

        for (src, layout, data_offset, data_len) in &entries_meta {
            let name_bytes = src.name.as_bytes();
            index_buf.extend_from_slice(
                &u32::try_from(name_bytes.len())
                    .map_err(|_| "name too long")?
                    .to_le_bytes(),
            );
            index_buf.extend_from_slice(name_bytes);
            index_buf.extend_from_slice(&(src.n as u64).to_le_bytes());
            index_buf.extend_from_slice(&(src.k as u64).to_le_bytes());
            index_buf.extend_from_slice(&(src.group_size as u64).to_le_bytes());
            index_buf.extend_from_slice(&(layout.nr as u64).to_le_bytes());
            index_buf.extend_from_slice(&(layout.kr as u64).to_le_bytes());
            index_buf.extend_from_slice(&(layout.sr as u64).to_le_bytes());
            index_buf.extend_from_slice(&(layout.n_step as u64).to_le_bytes());
            index_buf.extend_from_slice(&(layout.rhs_packed_stride as u64).to_le_bytes());
            index_buf.extend_from_slice(&(*data_offset as u64).to_le_bytes());
            index_buf.extend_from_slice(&(*data_len as u64).to_le_bytes());
            // Legacy QTTS fingerprints covered only metadata. Include a bounded O(1)-per-tensor
            // content sample (full payload when <= 12 KiB; head+mid+tail 4 KiB windows otherwise)
            // plus optional bias using deterministic FNV-1a-64 so warm cache hits stay < 2ms on
            // 610 MB models across rustc upgrades while rejecting swapped legacy weights.
            let mut digest = Fnv1a64::new();
            let payload = src.canonical_payload;
            digest.write_u64_le(payload.len() as u64);
            const SAMPLE_WIN: usize = 4096;
            if payload.len() <= SAMPLE_WIN * 3 {
                digest.write(payload);
            } else {
                let mid = (payload.len() - SAMPLE_WIN) / 2;
                digest.write(&payload[..SAMPLE_WIN]);
                digest.write(&payload[mid..mid + SAMPLE_WIN]);
                digest.write(&payload[payload.len() - SAMPLE_WIN..]);
            }
            digest.write_u8(src.bias_opt.is_some() as u8);
            if let Some(bias) = src.bias_opt {
                for b in bias {
                    digest.write_u32_le(b.to_bits());
                }
            }
            index_buf.extend_from_slice(&digest.finish().to_le_bytes());
        }

        let index_hash = fnv1a_64(&index_buf);
        let total_file_len = index_offset
            .checked_add(index_buf.len())
            .filter(|&len| len <= isize::MAX as usize)
            .ok_or("repack file length overflow")?;

        // Build 64-byte header
        let mut hdr = [0u8; REPACK_HEADER_BYTES];
        hdr[0..8].copy_from_slice(REPACK_MAGIC);
        hdr[8..12].copy_from_slice(&REPACK_SCHEMA_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&(isa as u32).to_le_bytes());
        hdr[16..20].copy_from_slice(&count.to_le_bytes());
        hdr[24..32].copy_from_slice(&(index_offset as u64).to_le_bytes());
        hdr[32..40].copy_from_slice(&(index_buf.len() as u64).to_le_bytes());
        hdr[40..48].copy_from_slice(&index_hash.to_le_bytes());
        hdr[48..64].copy_from_slice(&model_fingerprint);

        // Compare the entire deterministic index, including its hash, offsets,
        // padding boundaries and VL-dependent strides. Never slice using disk offsets.
        let open = |file: &File| -> Result<Mmap, String> {
            if file.metadata().map_err(|e| e.to_string())?.len() != total_file_len as u64 {
                return Err("repack length mismatch".into());
            }
            // SAFETY: published files are immutable. Writers replace the inode.
            let mmap = unsafe { Mmap::map(file).map_err(|e| e.to_string())? };
            if mmap.len() != total_file_len
                || mmap[..REPACK_HEADER_BYTES] != hdr
                || mmap[index_offset..] != index_buf
            {
                return Err("repack header or index mismatch".into());
            }
            for &(src, layout, offset, len) in &entries_meta {
                RepackedQ4View::try_from_layout(
                    isa,
                    src.n,
                    src.k,
                    src.group_size,
                    layout,
                    &mmap[offset..offset + len],
                    Some(src.bias_opt.is_some()),
                )?;
            }
            Ok(mmap)
        };
        let hit = || {
            File::open(final_path)
                .ok()
                .and_then(|file| open(&file).ok())
        };
        let (mmap, was_cache_hit) = if let Some(map) = hit() {
            (map, true)
        } else {
            // Serialize only cold builds. Keep the lock inode stable across renames.
            let lock = File::options()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(final_path.with_extension("repack.lock"))
                .map_err(|e| e.to_string())?;
            lock.lock().map_err(|e| e.to_string())?;
            if let Some(map) = hit() {
                (map, true)
            } else {
                let (tmp, file) = create_temp(final_path)?;
                Self::write_repack_file(
                    &file,
                    total_file_len,
                    &hdr,
                    isa,
                    &entries_meta,
                    index_offset,
                    &index_buf,
                )?;
                let map = open(&file)?;
                // Atomically replace an invalid cache without unlinking a concurrent winner.
                fs::rename(&tmp.0, final_path).map_err(|e| e.to_string())?;
                #[cfg(unix)]
                File::open(final_path.parent().unwrap())
                    .and_then(|dir| dir.sync_all())
                    .map_err(|e| e.to_string())?;
                (map, false)
            }
        };
        Ok(Self {
            path: final_path.to_owned(),
            isa,
            model_fingerprint,
            was_cache_hit,
            mmap,
            entries,
        })
    }

    #[cfg(unix)]
    fn write_repack_file<'a>(
        file: &File,
        total_file_len: usize,
        hdr: &[u8; REPACK_HEADER_BYTES],
        isa: IsaTier,
        entries_meta: &[(&CanonicalQ4Source<'a>, KaiLayoutInfo, usize, usize)],
        index_offset: usize,
        index_buf: &[u8],
    ) -> Result<(), String> {
        // Pre-allocate exact file length so all 64-byte alignment padding gaps are zero-filled
        // and concurrent `pwrite` calls land at strictly disjoint deterministic offsets.
        file.set_len(total_file_len as u64)
            .map_err(|e| format!("failed to pre-allocate repack file: {e}"))?;
        file.write_all_at(hdr, 0).map_err(|e| e.to_string())?;

        if !entries_meta.is_empty() {
            // Schedule largest tensors first (LPT) across available cores while writing each
            // tensor to its precomputed deterministic `data_offset`.
            let mut work_order: Vec<usize> = (0..entries_meta.len()).collect();
            work_order.sort_unstable_by(|&a, &b| entries_meta[b].3.cmp(&entries_meta[a].3));

            let num_workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 8)
                .min(entries_meta.len());

            let next_slot = AtomicUsize::new(0);
            let failed = AtomicBool::new(false);
            let first_err: Mutex<Option<String>> = Mutex::new(None);

            let run_worker = || {
                let mut scratch: Vec<u8> = Vec::new();
                let mut scales_tmp: Vec<u16> = Vec::new();
                loop {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    let slot = next_slot.fetch_add(1, Ordering::Relaxed);
                    if slot >= work_order.len() {
                        break;
                    }
                    let (src, layout, data_offset, data_len) = entries_meta[work_order[slot]];
                    let res: Result<(), String> = (|| {
                        let (sc_bytes, q_bytes) = CanonicalQ4G32::split_payload(
                            src.canonical_payload,
                            src.n,
                            src.k,
                            src.group_size,
                        )
                        .ok_or_else(|| {
                            format!("canonical Q4 payload truncated for {}", src.name)
                        })?;

                        let num_scales = sc_bytes.len() / 2;
                        scales_tmp.clear();
                        scales_tmp.reserve(num_scales);
                        for &chunk in sc_bytes.as_chunks::<2>().0 {
                            scales_tmp.push(u16::from_le_bytes(chunk));
                        }

                        if scratch.len() < data_len {
                            scratch.resize(data_len, 0);
                        }
                        repack_q4_g32_into(
                            isa,
                            src.n,
                            src.k,
                            src.group_size,
                            q_bytes,
                            &scales_tmp,
                            src.bias_opt,
                            &mut scratch[..data_len],
                        )?;
                        assert_eq!(layout.packed_bytes, data_len);
                        file.write_all_at(&scratch[..data_len], data_offset as u64)
                            .map_err(|e| e.to_string())?;
                        Ok(())
                    })();

                    if let Err(err) = res {
                        failed.store(true, Ordering::Relaxed);
                        let mut guard = first_err.lock().expect("repack error lock");
                        if guard.is_none() {
                            *guard = Some(err);
                        }
                        break;
                    }
                }
            };

            if num_workers <= 1 {
                run_worker();
            } else {
                std::thread::scope(|s| {
                    for _ in 0..num_workers {
                        s.spawn(run_worker);
                    }
                });
            }

            if let Some(err) = first_err.into_inner().expect("repack error unwrap") {
                return Err(err);
            }
        }

        file.write_all_at(index_buf, index_offset as u64)
            .map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        Ok(())
    }

    #[cfg(not(unix))]
    fn write_repack_file<'a>(
        file: &File,
        _total_file_len: usize,
        hdr: &[u8; REPACK_HEADER_BYTES],
        isa: IsaTier,
        entries_meta: &[(&CanonicalQ4Source<'a>, KaiLayoutInfo, usize, usize)],
        index_offset: usize,
        index_buf: &[u8],
    ) -> Result<(), String> {
        let mut file = file;
        file.write_all(hdr).map_err(|e| e.to_string())?;

        let mut written = REPACK_HEADER_BYTES;
        let mut scratch = Vec::new();
        let mut scales_tmp: Vec<u16> = Vec::new();
        let zero_pad = [0u8; 64];

        for (src, layout, data_offset, data_len) in entries_meta {
            if written < *data_offset {
                let pad = *data_offset - written;
                file.write_all(&zero_pad[..pad])
                    .map_err(|e| e.to_string())?;
                written += pad;
            }
            let (sc_bytes, q_bytes) =
                CanonicalQ4G32::split_payload(src.canonical_payload, src.n, src.k, src.group_size)
                    .ok_or_else(|| format!("canonical Q4 payload truncated for {}", src.name))?;

            let num_scales = sc_bytes.len() / 2;
            scales_tmp.clear();
            scales_tmp.reserve(num_scales);
            for chunk in sc_bytes.chunks_exact(2) {
                scales_tmp.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }

            if scratch.len() < *data_len {
                scratch.resize(*data_len, 0);
            }
            repack_q4_g32_into(
                isa,
                src.n,
                src.k,
                src.group_size,
                q_bytes,
                &scales_tmp,
                src.bias_opt,
                &mut scratch[..*data_len],
            )?;
            file.write_all(&scratch[..*data_len])
                .map_err(|e| e.to_string())?;
            written += *data_len;
            assert_eq!(layout.packed_bytes, *data_len);
        }

        if written < index_offset {
            let pad = index_offset - written;
            file.write_all(&zero_pad[..pad])
                .map_err(|e| e.to_string())?;
        }
        file.write_all(index_buf).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        Ok(())
    }
}

struct TempPath(PathBuf);
impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn create_temp(path: &Path) -> Result<(TempPath, File), String> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    loop {
        let tmp = path.with_extension(format!(
            "repack.{}.{:?}.{}.tmp",
            std::process::id(),
            std::thread::current().id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(file) => return Ok((TempPath(tmp), file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write(&[v]);
    }

    fn write_u32_le(&mut self, v: u32) {
        self.write(&v.to_le_bytes());
    }

    fn write_u64_le(&mut self, v: u64) {
        self.write(&v.to_le_bytes());
    }

    const fn finish(self) -> u64 {
        self.0
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = Fnv1a64::new();
    h.write(bytes);
    h.finish()
}

fn hex_16(bytes: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::StaticArena;
    use crate::kleidiai::KleidiCpuBackend;
    use crate::thread_pool::{ClusterRole, ClusterThreadPool};
    use crate::topology::DeviceProfile;

    #[test]
    fn online_repack_cache_miss_then_zero_copy_mmap_hit() {
        let profile = DeviceProfile::probe();
        let n = 64;
        let k = 128;
        let weights: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32 * 0.07).sin()) * 0.5)
            .collect();
        let canonical = CanonicalQ4G32::quantize_from_f32(&weights, n, k, 32);
        let payload = canonical.to_payload_bytes();

        let tmp_dir =
            std::env::temp_dir().join(format!("voice_hal_repack_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let fp = [0xABu8; 16];
        let sources = [CanonicalQ4Source {
            name: "cp.layer0.q_proj",
            n,
            k,
            group_size: 32,
            canonical_payload: &payload,
            bias_opt: None,
        }];

        // First open: cache miss -> builds `.repack`
        let cache1 = RepackCache::open_or_build(&tmp_dir, fp, profile.isa_tier, &sources)
            .expect("build repack cache");
        assert!(!cache1.was_cache_hit());
        assert_eq!(cache1.tensor_count(), 1);
        let view1 = cache1.get("cp.layer0.q_proj").expect("tensor present");

        // Run matmul directly on `mmap`'d repacked tensor
        let backend = KleidiCpuBackend::new(profile.isa_tier);
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));
        let arena = StaticArena::new(64 * 1024);
        let lhs = vec![0.25f32; k];
        let mut out1 = vec![0.0f32; n];
        backend.matmul_q4_g32(&pool, &arena, 1, &lhs, view1, &mut out1);

        // Second open: instant cache hit!
        let cache2 = RepackCache::open_or_build(&tmp_dir, fp, profile.isa_tier, &sources)
            .expect("hit repack cache");
        assert!(cache2.was_cache_hit());
        let view2 = cache2
            .get("cp.layer0.q_proj")
            .expect("tensor present on hit");
        let mut out2 = vec![0.0f32; n];
        backend.matmul_q4_g32(&pool, &arena, 1, &lhs, view2, &mut out2);
        assert_eq!(out1, out2);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn parallel_repack_multi_tensor_is_byte_deterministic_and_exact() {
        let profile = DeviceProfile::probe();
        // Mix varied tensor shapes (small and large) to exercise LPT work stealing across threads.
        let specs: Vec<(String, usize, usize)> = (0..16usize)
            .map(|idx| {
                let n = if idx % 3 == 0 { 128 } else { 48 };
                let k = if idx % 2 == 0 { 256 } else { 96 };
                (format!("layer{idx}.proj"), n, k)
            })
            .collect();

        let payloads: Vec<Vec<u8>> = specs
            .iter()
            .enumerate()
            .map(|(idx, (_, n, k))| {
                let weights: Vec<f32> = (0..n * k)
                    .map(|i| (((i + idx * 13) as f32 * 0.09).cos()) * 0.6)
                    .collect();
                CanonicalQ4G32::quantize_from_f32(&weights, *n, *k, 32).to_payload_bytes()
            })
            .collect();

        let sources: Vec<CanonicalQ4Source<'_>> = specs
            .iter()
            .zip(payloads.iter())
            .map(|((name, n, k), payload)| CanonicalQ4Source {
                name: name.as_str(),
                n: *n,
                k: *k,
                group_size: 32,
                canonical_payload: payload.as_slice(),
                bias_opt: None,
            })
            .collect();

        let tmp_dir1 =
            std::env::temp_dir().join(format!("voice_hal_repack_par1_{}", std::process::id()));
        let tmp_dir2 =
            std::env::temp_dir().join(format!("voice_hal_repack_par2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir1);
        let _ = fs::remove_dir_all(&tmp_dir2);
        let fp = [0x5Cu8; 16];

        let cache1 = RepackCache::open_or_build(&tmp_dir1, fp, profile.isa_tier, &sources)
            .expect("parallel repack build 1");
        let cache2 = RepackCache::open_or_build(&tmp_dir2, fp, profile.isa_tier, &sources)
            .expect("parallel repack build 2");

        assert_eq!(cache1.tensor_count(), specs.len());
        assert_eq!(cache2.tensor_count(), specs.len());

        // Entire `.repack` file bytes must be 100% deterministic across parallel runs!
        let bytes1 = fs::read(cache1.path()).expect("read repack 1");
        let bytes2 = fs::read(cache2.path()).expect("read repack 2");
        assert_eq!(
            bytes1, bytes2,
            "parallel repack output must be byte-for-byte deterministic"
        );

        // Verify every tensor is readable and executes cleanly.
        let backend = KleidiCpuBackend::new(profile.isa_tier);
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));
        let arena = StaticArena::new(128 * 1024);
        for (name, n, k) in &specs {
            let v1 = cache1.get(name).expect("tensor in cache1");
            let v2 = cache2.get(name).expect("tensor in cache2");
            assert_eq!(v1.data(), v2.data());
            let lhs = vec![0.15f32; *k];
            let mut out = vec![0.0f32; *n];
            backend.matmul_q4_g32(&pool, &arena, 1, &lhs, v1, &mut out);
            assert!(out.iter().all(|v| v.is_finite()));
        }

        let _ = fs::remove_dir_all(&tmp_dir1);
        let _ = fs::remove_dir_all(&tmp_dir2);
    }

    fn source(payload: &[u8]) -> CanonicalQ4Source<'_> {
        CanonicalQ4Source {
            name: "q",
            n: 2,
            k: 32,
            group_size: 32,
            canonical_payload: payload,
            bias_opt: None,
        }
    }

    #[test]
    fn rebuilds_on_forged_index_portable_offsets_and_stale_weights() {
        let dir = std::env::temp_dir().join(format!("voice_repack_corrupt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let open = |payload: &[u8]| {
            RepackCache::open_or_build(&dir, [7; 16], IsaTier::Scalar, &[source(payload)]).unwrap()
        };
        let payload = CanonicalQ4G32::quantize_from_f32(&[1.; 64], 2, 32, 32).to_payload_bytes();
        let path = open(&payload).path().to_owned();
        let valid = fs::read(&path).unwrap();
        let idx = u64::from_le_bytes(valid[24..32].try_into().unwrap()) as usize;
        for off in [
            24,
            32,
            64 + 32,
            64 + 40,
            64 + 48,
            idx + 5 + 24,
            idx + 5 + 56,
            idx + 5 + 64,
            idx + 5 + 72,
        ] {
            let mut bad = valid.clone();
            bad[off..off + 8].fill(255);
            let hash = fnv1a_64(&bad[idx..]);
            bad[40..48].copy_from_slice(&hash.to_le_bytes());
            fs::write(&path, bad).unwrap();
            assert!(!open(&payload).was_cache_hit());
            assert_eq!(fs::read(&path).unwrap(), valid);
        }
        let first = open(&payload);
        assert!(first.was_cache_hit());
        let mut changed = payload.clone();
        changed[64] ^= 1;
        let second = open(&changed);
        assert!(!second.was_cache_hit());
        assert_ne!(first.get("q").unwrap().data(), second.get("q").unwrap().data());
        assert!(
            RepackCache::open_or_build(&dir, [7; 16], IsaTier::Scalar, &[source(&[])]).is_err()
        );
        assert!(RepackCache::open_or_build(
            &dir,
            [7; 16],
            IsaTier::Scalar,
            &[source(&changed), source(&changed)]
        )
        .is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn concurrent_cache_build_publishes_once_and_cleans_up() {
        let dir =
            std::env::temp_dir().join(format!("voice_repack_concurrent_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let barrier = std::sync::Barrier::new(8);
        let builds = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    barrier.wait();
                    let cache = RepackCache::open_or_build(
                        &dir,
                        [0; 16],
                        IsaTier::Scalar,
                        &[source(&[0; 96])],
                    )
                    .unwrap();
                    assert_eq!(cache.get("q").unwrap().n(), 2);
                    if !cache.was_cache_hit() {
                        builds.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(builds.load(Ordering::Relaxed), 1);
        assert!(!fs::read_dir(&dir)
            .unwrap()
            .any(|e| e.unwrap().path().extension().unwrap() == "tmp"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn index_entry_digest_is_deterministic_fnv1a64_and_rebuilds_from_v2() {
        let dir =
            std::env::temp_dir().join(format!("voice_repack_v3_digest_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let fp = [0x42u8; 16];
        let payload = CanonicalQ4G32::quantize_from_f32(&[0.5; 64], 2, 32, 32).to_payload_bytes();
        let bias = [0.25f32, -0.75f32];
        let src = CanonicalQ4Source {
            name: "w",
            n: 2,
            k: 32,
            group_size: 32,
            canonical_payload: &payload,
            bias_opt: Some(&bias),
        };

        // Build v3 cache and verify the trailing 8-byte entry digest matches direct FNV-1a-64.
        let built = RepackCache::open_or_build(&dir, fp, IsaTier::Scalar, &[src]).unwrap();
        assert!(!built.was_cache_hit());
        assert!(built.path().ends_with(format!(
            "{}_scalar_v3.repack",
            hex_16(&fp)
        )));

        let cache_path = built.path().to_owned();
        let bytes = fs::read(&cache_path).unwrap();
        assert_eq!(&bytes[0..8], REPACK_MAGIC);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            REPACK_SCHEMA_VERSION
        );
        let idx_off = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
        let idx_len = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
        let recorded_digest =
            u64::from_le_bytes(bytes[idx_off + idx_len - 8..idx_off + idx_len].try_into().unwrap());

        let mut expected_input = Vec::new();
        expected_input.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        expected_input.extend_from_slice(&payload);
        expected_input.push(1u8);
        for b in bias {
            expected_input.extend_from_slice(&b.to_bits().to_le_bytes());
        }
        assert_eq!(recorded_digest, fnv1a_64(&expected_input));

        // Reopen hits cleanly; drop active mmaps before rewriting the underlying file.
        let hit = RepackCache::open_or_build(&dir, fp, IsaTier::Scalar, &[CanonicalQ4Source {
            name: "w",
            n: 2,
            k: 32,
            group_size: 32,
            canonical_payload: &payload,
            bias_opt: Some(&bias),
        }])
        .unwrap();
        assert!(hit.was_cache_hit());
        drop(hit);
        drop(built);

        let mut stale_v2 = bytes;
        stale_v2[0..8].copy_from_slice(b"QRPK0002");
        stale_v2[8..12].copy_from_slice(&2u32.to_le_bytes());
        fs::write(&cache_path, stale_v2).unwrap();

        let rebuilt = RepackCache::open_or_build(&dir, fp, IsaTier::Scalar, &[CanonicalQ4Source {
            name: "w",
            n: 2,
            k: 32,
            group_size: 32,
            canonical_payload: &payload,
            bias_opt: Some(&bias),
        }])
        .unwrap();
        assert!(!rebuilt.was_cache_hit());
        assert_eq!(&fs::read(rebuilt.path()).unwrap()[0..8], REPACK_MAGIC);

        fs::remove_dir_all(dir).unwrap();
    }
}
