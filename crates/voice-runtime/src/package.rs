//! Zero-copy `.qtts` (`QTTS0001` v1) canonical model container parser & `RepackCache` bridge.
//!
//! Matches `docs/QTTS_FORMAT.md` and `tools/qtts-packer` byte-for-byte.
//! Supports both `ModelSource::FilePath` and `ModelSource::MemoryMappedFd` (Android APK zero-copy).

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;

use memmap2::{Mmap, MmapOptions};
use serde::Deserialize;
use voice_contract::{ModelSource, TtsError, VoiceInfo};
use voice_hal::{
    quant::{bf16_to_f32, f16_to_f32},
    CanonicalQ4Source, CanonicalQ8G32View, IsaTier, QuantDType, RepackCache,
};
use voice_nn::{
    BiasedLinear, DepthwiseCausalConv1d, EmbeddingTable, FloatWeightView, LinearWeight,
    Snake1dParams,
};

pub const QTTS_MAGIC: &[u8; 8] = b"QTTS0001";
pub const QTTS_VERSION: u32 = 1;
pub const QTTS_HEADER_LEN: usize = 128;
const MAX_TENSORS: usize = 65_536;
const MAX_META_BYTES: u64 = 1024 * 1024; // 1 MiB metadata JSON cap
const MAX_VOCAB_BYTES: u64 = 24 * 1024 * 1024; // 24 MiB vocab section cap
const MAX_PREFIX_INDEX_BYTES: u64 = 4 * 1024 * 1024;
const MAX_TENSOR_INDEX_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
struct HeaderSection {
    offset: u64,
    len: u64,
}

impl HeaderSection {
    #[inline]
    fn is_empty(self) -> bool {
        self.len == 0
    }

    fn as_range(self) -> Result<Range<usize>, TtsError> {
        let start = checked_size(self.offset)?;
        let len = checked_size(self.len)?;
        let end = start.checked_add(len).ok_or_else(size_error)?;
        Ok(start..end)
    }
}

struct ParsedQttsHeader {
    version: u32,
    flags: u32,
    model_fingerprint: [u8; 16],
    metadata: HeaderSection,
    vocab: HeaderSection,
    prefix_kv: HeaderSection,
    tensor_index: HeaderSection,
    tensor_count: usize,
    payload_start: u64,
}

impl ParsedQttsHeader {
    fn parse_header_bytes(header: &[u8; QTTS_HEADER_LEN], file_len: u64) -> Result<Self, TtsError> {
        if file_len < QTTS_HEADER_LEN as u64 {
            return Err(TtsError::InvalidModel(
                "file smaller than 128B QTTS header".into(),
            ));
        }
        if &header[0..8] != QTTS_MAGIC {
            return Err(TtsError::InvalidModel(
                "invalid QTTS magic (expected QTTS0001)".into(),
            ));
        }
        let version = read_u32_le(header, 8);
        if version != QTTS_VERSION {
            return Err(TtsError::InvalidModel(format!(
                "unsupported QTTS version {version} (expected {QTTS_VERSION})"
            )));
        }
        let flags = read_u32_le(header, 12);
        let mut model_fingerprint = [0u8; 16];
        model_fingerprint.copy_from_slice(&header[16..32]);

        let expected_crc = read_u32_le(header, 100);
        let actual_crc = crc32_ieee(&header[0..100]);
        if actual_crc != expected_crc {
            return Err(TtsError::InvalidModel(format!(
                "QTTS header CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )));
        }

        // All four index sections precede the aligned payload area. Empty optional
        // sections must carry offset 0. Monotonic `off >= end` guarantees pairwise non-overlap.
        let mut end = QTTS_HEADER_LEN as u64;
        let mut parse_sec = |off_field: usize, max_len: u64, label: &str| -> Result<HeaderSection, TtsError> {
            let offset = read_u64_le(header, off_field);
            let len = read_u64_le(header, off_field + 8);
            if len == 0 {
                return if offset == 0 {
                    Ok(HeaderSection { offset: 0, len: 0 })
                } else {
                    Err(TtsError::InvalidModel(format!(
                        "non-zero offset for empty {label}"
                    )))
                };
            }
            let sec_end = offset.checked_add(len).ok_or_else(size_error)?;
            if offset < end || !offset.is_multiple_of(64) || sec_end > file_len || len > max_len {
                return Err(TtsError::InvalidModel(format!(
                    "invalid, unaligned, or oversized {label} section (off={offset}, len={len}, max={max_len})"
                )));
            }
            end = sec_end;
            Ok(HeaderSection { offset, len })
        };

        let metadata = parse_sec(32, MAX_META_BYTES, "metadata")?;
        let vocab = parse_sec(48, MAX_VOCAB_BYTES, "vocab")?;
        let prefix_kv = parse_sec(64, MAX_PREFIX_INDEX_BYTES, "prefix_kv")?;
        let tensor_index = parse_sec(80, MAX_TENSOR_INDEX_BYTES, "tensor_index")?;

        // Defensive pairwise non-overlap check across non-empty sections.
        let non_empty: Vec<HeaderSection> = [metadata, vocab, prefix_kv, tensor_index]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        for pair in non_empty.windows(2) {
            if pair[0].offset.saturating_add(pair[0].len) > pair[1].offset {
                return Err(TtsError::InvalidModel(
                    "overlapping QTTS header sections".into(),
                ));
            }
        }

        let tensor_count = checked_size(read_u32_le(header, 96).into())?;
        // Every index record requires a u32 name length and 56 fixed bytes.
        if metadata.is_empty()
            || tensor_count > MAX_TENSORS
            || (tensor_count as u64) > tensor_index.len / 60
        {
            return Err(TtsError::InvalidModel(format!(
                "invalid metadata or tensor_count {tensor_count}"
            )));
        }

        Ok(Self {
            version,
            flags,
            model_fingerprint,
            metadata,
            vocab,
            prefix_kv,
            tensor_index,
            tensor_count,
            payload_start: end,
        })
    }
}

pub const QTTS_FLAG_ENCODER_STRIPPED: u32 = 1 << 0;
pub const QTTS_FLAG_VOCAB_PRUNED: u32 = 1 << 1;
pub const QTTS_FLAG_HAS_PREFIX_KV: u32 = 1 << 2;

/// Canonical `.qtts` tensor module tag.
///
/// Discriminants `0..=3` are historical `.qtts` v1 wire tags preserved for binary container
/// compatibility with existing model packages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum TensorModule {
    TextEmbedding = 0,
    Talker = 1,
    CodePredictor = 2,
    Code2Wav = 3,
    Other = 4,
}

impl TensorModule {
    pub fn from_u16(v: u16) -> Self {
        match v {
            0 => Self::TextEmbedding,
            1 => Self::Talker,
            2 => Self::CodePredictor,
            3 => Self::Code2Wav,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct QttsVoiceMeta {
    pub voice_id: String,
    pub display_name: String,
    pub language_tag: String,
    pub preview_text: String,
}

impl From<QttsVoiceMeta> for VoiceInfo {
    fn from(v: QttsVoiceMeta) -> Self {
        Self {
            voice_id: v.voice_id,
            display_name: v.display_name,
            language_tag: v.language_tag,
            preview_text: v.preview_text,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelArch {
    VoxCpm15,
    ProsodyLm,
    Unknown(String),
}

impl ModelArch {
    pub fn from_arch_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "voxcpm15" | "voxcpm1.5" | "voxcpm-1.5" | "voxcpm" | "voxcpm2" | "voxcpm2.0"
            | "voxcpm-2" => Self::VoxCpm15,
            "prosody_lm" | "prosody-lm" => Self::ProsodyLm,
            other => Self::Unknown(other.to_owned()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::VoxCpm15 => "voxcpm15",
            Self::ProsodyLm => "prosody_lm",
            Self::Unknown(s) => s.as_str(),
        }
    }
}

impl std::fmt::Display for ModelArch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

fn default_model_arch() -> String {
    String::new()
}

#[derive(Debug, Clone, Deserialize)]
pub struct QttsMetadata {
    #[serde(default = "default_model_arch")]
    pub model_arch: String,
    pub model_id: String,
    pub preset: String,
    pub sample_rate: u32,
    pub frame_rate_hz: f32,
    #[serde(default)]
    pub num_codebooks: usize,
    #[serde(default)]
    pub model_config: serde_json::Value,
    #[serde(default)]
    pub voices: Vec<QttsVoiceMeta>,
    #[serde(default)]
    pub speaker_ids: HashMap<String, u32>,
    #[serde(default)]
    pub language_ids: HashMap<String, u32>,
}

impl QttsMetadata {
    /// Open architecture string from metadata JSON (supports arbitrary future model families).
    pub fn arch_str(&self) -> &str {
        self.model_arch.as_str()
    }

    /// Detect the typed model architecture family (`voxcpm15`, `prosody_lm`, or unknown/retired).
    pub fn arch(&self) -> ModelArch {
        ModelArch::from_arch_str(&self.model_arch)
    }

    /// Whether this container uses the self-describing tensor-index layout (no pre-baked
    /// section-3 `prefix_kv`, strictly increasing pruned vocab remap, and streaming numeric
    /// finiteness checks on tensor payloads).
    pub fn is_self_describing_index_only(&self) -> bool {
        self.arch() == ModelArch::ProsodyLm
    }
}

#[derive(Debug, Clone)]
pub struct QttsVocabSummary {
    pub vocab_count: u32,
    pub orig_vocab_size: u32,
    pub remap_offset: usize,
    pub tokenizer_json_offset: usize,
    pub tokenizer_json_len: usize,
}

#[derive(Debug, Clone)]
pub struct PrefixKvEntry {
    pub voice_id: String,
    pub num_layers: u32,
    pub prefix_len: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub kv_dtype: QuantDType,
    pub k_offset: usize,
    pub k_len: usize,
    pub v_offset: usize,
    pub v_len: usize,
}

#[derive(Debug, Clone)]
pub struct QttsTensorEntry {
    pub name: String,
    pub module: TensorModule,
    pub dtype: QuantDType,
    pub group_size: u16,
    pub ndim: u16,
    pub shape: [u64; 4],
    pub data_offset: usize,
    pub data_len: usize,
}

impl QttsTensorEntry {
    /// Check the exact canonical payload size before exposing any typed view.
    fn validate_layout(&self) -> Result<(), TtsError> {
        let invalid = || {
            TtsError::InvalidModel(format!(
                "invalid {:?} layout for {} (ndim={}, shape={:?}, group_size={}, bytes={})",
                self.dtype, self.name, self.ndim, self.shape, self.group_size, self.data_len
            ))
        };
        if !(1..=4).contains(&self.ndim) {
            return Err(invalid());
        }
        let mut elements = 1usize;
        for &dim in &self.shape[..usize::from(self.ndim)] {
            if dim == 0 {
                return Err(invalid());
            }
            elements = elements
                .checked_mul(checked_size(dim)?)
                .ok_or_else(size_error)?;
        }
        isize::try_from(elements).map_err(|_| size_error())?;
        let expected = match self.dtype {
            QuantDType::F32 | QuantDType::F16 | QuantDType::Bf16 => {
                if self.group_size != 0 {
                    return Err(invalid());
                }
                let width = if self.dtype == QuantDType::F32 { 4 } else { 2 };
                elements.checked_mul(width).ok_or_else(size_error)?
            }
            QuantDType::Q8Row => {
                const MAX_Q8_ROW_K: u64 = (i32::MAX as u64) / (128 * 128);
                if self.ndim != 2
                    || self.group_size != 0
                    || self.shape[0] == 0
                    || self.shape[1] == 0
                    || self.shape[1] > MAX_Q8_ROW_K
                {
                    return Err(invalid());
                }
                let scales = checked_size(self.shape[0])?.checked_mul(4).ok_or_else(size_error)?;
                elements.checked_add(scales).ok_or_else(size_error)?
            }
            QuantDType::Q4_0G32 | QuantDType::Q8_0G32 => {
                if self.ndim != 2 || self.group_size != 32 || !self.shape[1].is_multiple_of(32) {
                    return Err(invalid());
                }
                // BF16 scales, zero padding to 64 bytes, then packed quants.
                let scales = (elements / 32).checked_mul(2).ok_or_else(size_error)?;
                let quants_offset = scales.checked_add(63).ok_or_else(size_error)? & !63;
                let quants = if self.dtype == QuantDType::Q4_0G32 {
                    elements / 2
                } else {
                    elements
                };
                quants_offset.checked_add(quants).ok_or_else(size_error)?
            }
        };
        if expected != self.data_len {
            return Err(invalid());
        }
        Ok(())
    }
}

/// Generalized memory-mapped `.qtts` (`QTTS0001` v1) weight package supporting zero-copy
/// inspection, typed `voice-nn` loaders, and online ISA repack.
pub struct WeightPackage {
    mmap: Mmap,
    file_backed: bool,
    pub version: u32,
    pub flags: u32,
    pub model_fingerprint: [u8; 16],
    pub metadata: QttsMetadata,
    pub vocab: Option<QttsVocabSummary>,
    pub prefix_kv: HashMap<String, PrefixKvEntry>,
    pub tensors: Vec<QttsTensorEntry>,
    tensor_by_name: HashMap<String, usize>,
}

/// Backward-compatible alias for [`WeightPackage`].
pub type QttsContainer = WeightPackage;

impl WeightPackage {
    /// Open a `.qtts` container from a cross-platform `ModelSource`.
    pub fn open(source: &ModelSource) -> Result<Self, TtsError> {
        let mmap = match source {
            ModelSource::FilePath(path) => {
                let file = File::open(path)
                    .map_err(|e| TtsError::InvalidModel(format!("cannot open {path}: {e}")))?;
                map_asset(&file, 0, None)?
            }
            ModelSource::MemoryMappedFd { fd, offset, len } => {
                #[cfg(unix)]
                {
                    use std::os::unix::io::FromRawFd;
                    // Duplicate fd so caller retains ownership of its Android AssetFileDescriptor
                    let dup_fd = unsafe { libc_dup(*fd) };
                    if dup_fd < 0 {
                        return Err(TtsError::InvalidModel(format!("dup(fd={fd}) failed")));
                    }
                    let file = unsafe { File::from_raw_fd(dup_fd) };
                    map_asset(&file, *offset, Some(*len))?
                }
                #[cfg(not(unix))]
                {
                    let _ = (fd, offset, len);
                    return Err(TtsError::InvalidModel(
                        "MemoryMappedFd is only supported on Unix/Android targets".into(),
                    ));
                }
            }
        };

        Self::from_mmap(mmap, true)
    }

    fn from_mmap(mmap: Mmap, file_backed: bool) -> Result<Self, TtsError> {
        let hdr: &[u8; QTTS_HEADER_LEN] = mmap
            .get(..QTTS_HEADER_LEN)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| TtsError::InvalidModel("file smaller than 128B QTTS header".into()))?;
        let parsed = ParsedQttsHeader::parse_header_bytes(hdr, mmap.len() as u64)?;
        let version = parsed.version;
        let flags = parsed.flags;
        let model_fingerprint = parsed.model_fingerprint;
        let end = checked_size(parsed.payload_start)?;
        let meta = parsed.metadata.as_range()?;
        let vocab_range = parsed.vocab.as_range()?;
        let prefix = parsed.prefix_kv.as_range()?;
        let index = parsed.tensor_index.as_range()?;
        let tensor_count = parsed.tensor_count;

        let metadata: QttsMetadata = serde_json::from_slice(&mmap[meta])
            .map_err(|e| TtsError::InvalidModel(format!("invalid metadata JSON: {e}")))?;

        let vocab = if vocab_range.is_empty() {
            None
        } else {
            let mut bytes = &mmap[vocab_range.clone()];
            let header = take(&mut bytes, 16, "vocab header")?;
            let vocab_count = read_u32_le(header, 0);
            let orig_vocab_size = read_u32_le(header, 4);
            let tokenizer_json_len = checked_size(read_u32_le(header, 8).into())?;
            let remap_bytes = checked_size(vocab_count.into())?
                .checked_mul(4)
                .ok_or_else(size_error)?;
            take(&mut bytes, remap_bytes, "vocab remap")?;
            take(&mut bytes, tokenizer_json_len, "tokenizer JSON")?;
            let remap_offset = vocab_range.start.checked_add(16).ok_or_else(size_error)?;
            Some(QttsVocabSummary {
                vocab_count,
                orig_vocab_size,
                remap_offset,
                tokenizer_json_offset: remap_offset
                    .checked_add(remap_bytes)
                    .ok_or_else(size_error)?,
                tokenizer_json_len,
            })
        };

        let mut payloads = Vec::with_capacity(tensor_count);
        let mut prefix_kv = HashMap::new();
        if !prefix.is_empty() {
            let mut bytes = &mmap[prefix];
            let voice_count = read_u32_le(take(&mut bytes, 8, "prefix_kv header")?, 0);
            for _ in 0..voice_count {
                let voice_id = read_name(&mut bytes, "voice_id")?;
                let entry = take(&mut bytes, 52, "prefix_kv entry")?;
                let kv_dtype_raw = read_u16_le(entry, 16);
                let kv_dtype = QuantDType::from_u16(kv_dtype_raw).ok_or_else(|| {
                    TtsError::InvalidModel(format!("unknown prefix_kv dtype {kv_dtype_raw}"))
                })?;
                let k = read_region(&mmap, entry, 20, end, "prefix_kv.k")?;
                let v = read_region(&mmap, entry, 36, end, "prefix_kv.v")?;
                if k.is_empty() || v.is_empty() || prefix_kv.contains_key(&voice_id) {
                    return Err(TtsError::InvalidModel(format!(
                        "invalid prefix_kv for {voice_id}"
                    )));
                }
                prefix_kv.insert(
                    voice_id.clone(),
                    PrefixKvEntry {
                        voice_id,
                        num_layers: read_u32_le(entry, 0),
                        prefix_len: read_u32_le(entry, 4),
                        num_kv_heads: read_u32_le(entry, 8),
                        head_dim: read_u32_le(entry, 12),
                        kv_dtype,
                        k_offset: k.start,
                        k_len: k.len(),
                        v_offset: v.start,
                        v_len: v.len(),
                    },
                );
                payloads.extend([k, v]);
            }
        }

        let mut bytes = &mmap[index];
        let mut tensors = Vec::with_capacity(tensor_count);
        let mut tensor_by_name = HashMap::with_capacity(tensor_count);
        for i in 0..tensor_count {
            let name = read_name(&mut bytes, "tensor name")?;
            if tensor_by_name.insert(name.clone(), i).is_some() {
                return Err(TtsError::InvalidModel(format!("duplicate tensor {name}")));
            }
            let entry = take(&mut bytes, 56, "tensor_index entry")?;
            let dtype_raw = read_u16_le(entry, 2);
            let dtype = QuantDType::from_u16(dtype_raw).ok_or_else(|| {
                TtsError::InvalidModel(format!("unknown tensor dtype {dtype_raw} for {name}"))
            })?;
            let data = read_region(&mmap, entry, 40, end, &name)?;
            let tensor = QttsTensorEntry {
                name,
                module: TensorModule::from_u16(read_u16_le(entry, 0)),
                dtype,
                group_size: read_u16_le(entry, 4),
                ndim: read_u16_le(entry, 6),
                shape: [
                    read_u64_le(entry, 8),
                    read_u64_le(entry, 16),
                    read_u64_le(entry, 24),
                    read_u64_le(entry, 32),
                ],
                data_offset: data.start,
                data_len: data.len(),
            };
            tensor.validate_layout()?;
            payloads.push(data);
            tensors.push(tensor);
        }
        if !bytes.is_empty() {
            return Err(TtsError::InvalidModel("trailing tensor index data".into()));
        }
        payloads.sort_unstable_by_key(|range| range.start);
        if payloads.windows(2).any(|pair| pair[0].end > pair[1].start) {
            return Err(TtsError::InvalidModel("overlapping QTTS payloads".into()));
        }

        Ok(Self {
            mmap,
            file_backed,
            version,
            flags,
            model_fingerprint,
            metadata,
            vocab,
            prefix_kv,
            tensors,
            tensor_by_name,
        })
    }

    /// Open architecture string from package metadata (e.g. `"voxcpm15"`, `"prosody_lm"`, `"ming"`).
    pub fn arch_str(&self) -> &str {
        self.metadata.arch_str()
    }

    pub fn arch(&self) -> ModelArch {
        self.metadata.arch()
    }

    pub fn file_size_bytes(&self) -> usize {
        self.mmap.len()
    }

    pub fn tensors(&self) -> &[QttsTensorEntry] {
        &self.tensors
    }

    pub fn voices(&self) -> Vec<VoiceInfo> {
        self.metadata
            .voices
            .iter()
            .cloned()
            .map(VoiceInfo::from)
            .collect()
    }

    /// Borrow a tensor's raw canonical payload bytes directly from `mmap` (zero-copy).
    pub fn tensor_bytes(&self, name: &str) -> Option<(&QttsTensorEntry, &[u8])> {
        let &idx = self.tensor_by_name.get(name)?;
        let entry = self.tensors.get(idx)?;
        let bytes = self
            .mmap
            .get(entry.data_offset..entry.data_offset.checked_add(entry.data_len)?)?;
        Some((entry, bytes))
    }

    /// Advise the OS kernel to reclaim clean file-backed page-cache pages covering a tensor
    /// (for example after uploading a blob into GPU/NPU memory).
    ///
    /// Strictly aligns inward to full OS pages (`[ceil(offset, page), floor(end, page))`) so
    /// neighboring tensors sharing boundary pages are never evicted. Only applies to read-only
    /// file-backed `memmap2::Mmap` mappings owned by this `WeightPackage` (never anonymous memory).
    /// Returns the number of bytes advised (or `0` if unavailable, smaller than one aligned page,
    /// or ignored by the OS).
    pub fn advise_dontneed_tensor(&self, name: &str) -> usize {
        if !self.file_backed {
            return 0;
        }
        let Some(&idx) = self.tensor_by_name.get(name) else {
            return 0;
        };
        let Some(entry) = self.tensors.get(idx) else {
            return 0;
        };
        let Some(end) = entry.data_offset.checked_add(entry.data_len) else {
            return 0;
        };
        if end > self.mmap.len() {
            return 0;
        }
        #[cfg(unix)]
        {
            let page_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let Ok(page_size) = usize::try_from(page_raw) else {
                return 0;
            };
            let base_addr = self.mmap.as_ptr() as usize;
            let Some((aligned_start, aligned_len)) =
                inward_page_aligned_range(base_addr, entry.data_offset, entry.data_len, page_size)
            else {
                return 0;
            };
            // Safety: `self.file_backed` guarantees this `Mmap` is an immutable read-only
            // file-backed mapping (never anonymous memory), so `MADV_DONTNEED` only drops clean
            // page-cache pages and subsequent accesses repopulate identical file bytes from disk.
            // `aligned_start..aligned_start + aligned_len` is strictly inward-aligned on the
            // actual virtual address `base_addr + aligned_start` (handling non-page-aligned
            // `MemoryMappedFd` offsets without `memmap2` rounding downward into adjacent pages).
            if unsafe {
                self.mmap.unchecked_advise_range(
                    memmap2::UncheckedAdvice::DontNeed,
                    aligned_start,
                    aligned_len,
                )
            }
            .is_ok()
            {
                aligned_len
            } else {
                0
            }
        }
        #[cfg(not(unix))]
        {
            0
        }
    }

    /// Borrow signed weights and validate the per-output FP32 scale vector once.
    pub fn tensor_row_q8(
        &self,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<voice_hal::row_q8::RowQ8<'_>, TtsError> {
        let invalid = || TtsError::InvalidModel(format!("expected Q8_ROW [{n},{k}] for {name}"));
        let (entry, bytes) = self.tensor_bytes(name).ok_or_else(invalid)?;
        entry.validate_layout()?;
        if entry.dtype != QuantDType::Q8Row || entry.shape[..2] != [n as u64, k as u64] {
            return Err(invalid());
        }
        voice_hal::row_q8::RowQ8::from_payload(n, k, bytes).ok_or_else(invalid)
    }

    /// Borrow a 2D `Q8_0_G32` tensor directly from `mmap` with zero copies.
    pub fn tensor_q8_view(&self, name: &str) -> Result<CanonicalQ8G32View<'_>, TtsError> {
        let (entry, bytes) = self
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing tensor: {name}")))?;
        if entry.dtype != QuantDType::Q8_0G32 || entry.ndim != 2 {
            return Err(TtsError::InvalidModel(format!(
                "tensor {name} expected 2D Q8_0G32, got {:?} ndim={}",
                entry.dtype, entry.ndim
            )));
        }
        let n = checked_size(entry.shape[0])?;
        let k = checked_size(entry.shape[1])?;
        let gs = usize::from(entry.group_size);
        CanonicalQ8G32View::from_payload(bytes, n, k, gs).ok_or_else(|| {
            TtsError::InvalidModel(format!(
                "invalid Q8_0G32 payload for {name} (shape=[{n}, {k}], gs={gs}, bytes={})",
                bytes.len()
            ))
        })
    }

    /// Borrow a raw floating-point (`F32` / `F16` / `BF16`) weight tensor directly from `mmap`.
    pub fn load_float_weight(&self, name: &str) -> Result<FloatWeightView<'_>, TtsError> {
        let (entry, bytes) = self
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing float tensor: {name}")))?;
        FloatWeightView::from_raw(
            name,
            entry.dtype,
            bytes,
            [
                entry.shape[0] as usize,
                entry.shape[1] as usize,
                entry.shape[2] as usize,
                entry.shape[3] as usize,
            ],
            entry.ndim as usize,
        )
    }

    /// Resolve a 2D quantized linear projection weight (`Q4_0_G32` via `RepackCache` or zero-copy `Q8_0_G32`).
    pub fn load_linear_weight<'a>(
        &'a self,
        repack: &'a RepackCache,
        name: &str,
    ) -> Result<LinearWeight<'a>, TtsError> {
        let (entry, _) = self
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing linear tensor: {name}")))?;
        match entry.dtype {
            QuantDType::Q4_0G32 => {
                let view = repack.get(name).ok_or_else(|| {
                    TtsError::InvalidModel(format!(
                        "missing repacked Q4 tensor in RepackCache: {name}"
                    ))
                })?;
                if entry.ndim != 2 || entry.shape[..2] != [view.n() as u64, view.k() as u64] {
                    return Err(TtsError::InvalidModel(format!(
                        "repacked dimensions differ for {name}"
                    )));
                }
                Ok(LinearWeight::Q4(view))
            }
            QuantDType::Q8_0G32 => Ok(LinearWeight::Q8(self.tensor_q8_view(name)?)),
            other => Err(TtsError::InvalidModel(format!(
                "unsupported linear weight dtype {other:?} for {name}"
            ))),
        }
    }

    /// Load a quantized linear layer with mandatory bias (`{prefix}.weight` + `{prefix}.bias`).
    pub fn load_biased_linear<'a>(
        &'a self,
        repack: &'a RepackCache,
        prefix: &str,
    ) -> Result<BiasedLinear<'a>, TtsError> {
        let weight = self.load_linear_weight(repack, &format!("{prefix}.weight"))?;
        let bias = self.tensor_f32_vec(&format!("{prefix}.bias"))?;
        BiasedLinear::new(prefix, weight, bias)
    }

    /// Borrow a 2D token/discrete embedding table (`F16`, `BF16` or `Q8_0_G32`) with zero copies.
    pub fn load_embedding(&self, name: &str) -> Result<EmbeddingTable<'_>, TtsError> {
        let (entry, bytes) = self
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing embedding tensor: {name}")))?;
        if entry.ndim != 2 {
            return Err(TtsError::InvalidModel(format!(
                "embedding {name} must be 2D, got ndim={}",
                entry.ndim
            )));
        }
        let rows = entry.shape[0] as usize;
        let dim = entry.shape[1] as usize;
        if rows == 0 || dim == 0 {
            return Err(TtsError::InvalidModel(format!(
                "embedding {name} has empty shape [{rows}, {dim}]"
            )));
        }
        match entry.dtype {
            QuantDType::Bf16 => EmbeddingTable::from_bf16_bytes(name, rows, dim, bytes),
            QuantDType::F16 => EmbeddingTable::from_f16_bytes(name, rows, dim, bytes),
            QuantDType::Q8_0G32 => Ok(EmbeddingTable::from_q8(self.tensor_q8_view(name)?)),
            other => Err(TtsError::InvalidModel(format!(
                "unsupported embedding dtype {other:?} for {name}"
            ))),
        }
    }

    /// Load 1D Snake activation `alpha` parameters from `name`.
    pub fn load_snake1d(&self, name: &str) -> Result<Snake1dParams, TtsError> {
        let alpha = self.tensor_f32_vec(name)?;
        Ok(Snake1dParams::from_alpha_default(alpha))
    }

    /// Load a depthwise causal 1D convolution (`{prefix}.weight` + `{prefix}.bias`).
    pub fn load_depthwise_conv1d(
        &self,
        prefix: &str,
        dilation: usize,
    ) -> Result<DepthwiseCausalConv1d, TtsError> {
        let w = self.load_float_weight(&format!("{prefix}.weight"))?;
        let bias = self.tensor_f32_vec(&format!("{prefix}.bias"))?;
        let bias_len = bias.len();
        DepthwiseCausalConv1d::from_weight_view(w, bias, dilation).map_err(|_| {
            TtsError::InvalidModel(format!(
                "invalid depthwise conv at {prefix}: shape={:?} bias={bias_len}",
                w.shape
            ))
        })
    }

    /// Read a small `F32`, `F16`, or `BF16` tensor (e.g. norms & biases) into an owned `Vec<f32>`.
    pub fn tensor_f32_vec(&self, name: &str) -> Result<Vec<f32>, TtsError> {
        self.tensor_f32_vec_inner(name, None)
    }

    /// Read a float tensor into an owned `Vec<f32>`, validating the exact expected element count
    /// BEFORE allocating heap memory (prevents OOM from malformed/adversarial containers).
    pub fn tensor_f32_vec_checked(
        &self,
        name: &str,
        expected_len: usize,
    ) -> Result<Vec<f32>, TtsError> {
        self.tensor_f32_vec_inner(name, Some(expected_len))
    }

    fn tensor_f32_vec_inner(
        &self,
        name: &str,
        expected_len: Option<usize>,
    ) -> Result<Vec<f32>, TtsError> {
        let (entry, bytes) = self
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing tensor: {name}")))?;
        entry.validate_layout()?;
        let width = match entry.dtype {
            QuantDType::F32 => 4,
            QuantDType::F16 | QuantDType::Bf16 => 2,
            other => {
                return Err(TtsError::InvalidModel(format!(
                    "tensor {name} has quantized dtype {other:?}, cannot decode as raw float vec"
                )))
            }
        };
        let elem_count = bytes.len() / width;
        if let Some(exp) = expected_len {
            if elem_count != exp {
                return Err(TtsError::InvalidModel(format!(
                    "tensor {name} length mismatch: got {elem_count}, expected {exp}"
                )));
            }
        }
        let mut out = Vec::new();
        out.try_reserve_exact(elem_count)
            .map_err(|_| size_error())?;
        for chunk in bytes.chunks_exact(width) {
            out.push(if width == 4 {
                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
            } else {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if entry.dtype == QuantDType::F16 {
                    f16_to_f32(bits)
                } else {
                    bf16_to_f32(bits)
                }
            });
        }
        Ok(out)
    }

    /// Read the `pruned_id -> orig_id` vocabulary remap table from section 2.
    pub fn vocab_remap_ids(&self) -> Option<Vec<u32>> {
        let v = self.vocab.as_ref()?;
        let count = usize::try_from(v.vocab_count).ok()?;
        let bytes = self
            .mmap
            .get(v.remap_offset..v.remap_offset.checked_add(count.checked_mul(4)?)?)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in bytes.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(chunk));
        }
        Some(out)
    }

    /// Borrow the pruned tokenizer JSON bytes directly from section 2 of `mmap`.
    pub fn tokenizer_json_bytes(&self) -> Option<&[u8]> {
        let v = self.vocab.as_ref()?;
        self.mmap.get(
            v.tokenizer_json_offset..v.tokenizer_json_offset.checked_add(v.tokenizer_json_len)?,
        )
    }

    /// Borrow pre-baked `(K_bytes, V_bytes)` for a curated voice directly from `mmap`.
    pub fn voice_prefix_kv_bytes(&self, voice_id: &str) -> Option<(&PrefixKvEntry, &[u8], &[u8])> {
        let entry = self.prefix_kv.get(voice_id)?;
        let k = self
            .mmap
            .get(entry.k_offset..entry.k_offset.checked_add(entry.k_len)?)?;
        let v = self
            .mmap
            .get(entry.v_offset..entry.v_offset.checked_add(entry.v_len)?)?;
        Some((entry, k, v))
    }

    /// Build or zero-copy open the device-specific `.repack` cache for all `Q4_0G32` tensors
    /// in this `.qtts` container!
    pub fn open_or_build_repack_cache(
        &self,
        cache_dir: &Path,
        isa: IsaTier,
    ) -> Result<RepackCache, TtsError> {
        let mut sources = Vec::new();
        for t in &self.tensors {
            if t.dtype == QuantDType::Q4_0G32 && t.ndim == 2 {
                t.validate_layout()?;
                let end = t
                    .data_offset
                    .checked_add(t.data_len)
                    .ok_or_else(size_error)?;
                let payload = self.mmap.get(t.data_offset..end).ok_or_else(size_error)?;
                sources.push(CanonicalQ4Source {
                    name: &t.name,
                    n: checked_size(t.shape[0])?,
                    k: checked_size(t.shape[1])?,
                    group_size: usize::from(t.group_size),
                    canonical_payload: payload,
                    bias_opt: None,
                });
            }
        }
        RepackCache::open_or_build(cache_dir, self.model_fingerprint, isa, &sources)
            .map_err(|e| TtsError::Internal(format!("repack cache error: {e}")))
    }

    /// Lightweight header-only metadata inspection (reads only 128B header + metadata JSON via
    /// bounded `File` IO without `mmap`-ing model weights). Suitable for Settings UI discovery.
    pub fn inspect_metadata_from_path(path: &Path) -> Result<(QttsMetadata, u64, [u8; 16]), TtsError> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = File::open(path)
            .map_err(|e| TtsError::InvalidModel(format!("cannot open {}: {e}", path.display())))?;
        let file_meta = file
            .metadata()
            .map_err(|e| TtsError::InvalidModel(format!("cannot stat {}: {e}", path.display())))?;
        if !file_meta.is_file() {
            return Err(TtsError::InvalidModel("QTTS path is not a regular file".into()));
        }
        let file_size = file_meta.len();
        if file_size < QTTS_HEADER_LEN as u64 {
            return Err(TtsError::InvalidModel("file smaller than 128B QTTS header".into()));
        }
        let mut hdr = [0u8; QTTS_HEADER_LEN];
        file.read_exact(&mut hdr)
            .map_err(|e| TtsError::InvalidModel(format!("failed to read QTTS header: {e}")))?;
        let parsed = ParsedQttsHeader::parse_header_bytes(&hdr, file_size)?;
        file.seek(SeekFrom::Start(parsed.metadata.offset))
            .map_err(|e| TtsError::InvalidModel(format!("seek metadata failed: {e}")))?;
        let mut meta_bytes = vec![0u8; parsed.metadata.len as usize];
        file.read_exact(&mut meta_bytes)
            .map_err(|e| TtsError::InvalidModel(format!("read metadata failed: {e}")))?;
        let metadata: QttsMetadata = serde_json::from_slice(&meta_bytes)
            .map_err(|e| TtsError::InvalidModel(format!("invalid metadata JSON: {e}")))?;
        Ok((metadata, file_size, parsed.model_fingerprint))
    }

    /// Streaming verification of the QTTS v1 canonical 128-bit SHA-256 fingerprint using bounded
    /// 256 KiB heap buffers (zero `mmap`, safe against dual-residency spikes on 8 GB devices).
    /// Also validates header CRC32, section bounds, tensor index layout, and non-overlapping payloads.
    pub fn verify_canonical_fingerprint_file(path: &Path) -> Result<(QttsMetadata, u64, [u8; 16]), TtsError> {
        let verified = Self::verify_canonical_fingerprint_file_with_index(path)?;
        Ok((verified.metadata, verified.file_size, verified.fingerprint))
    }

    /// Full streaming verification returning parsed metadata, embedded tokenizer JSON, and validated
    /// tensor index entries without `mmap`-ing the file. Enables import-time validation to enforce
    /// the exact same alignment, remap, numeric finiteness, tensor, schema, and tokenizer invariants
    /// as runtime loading — all within strict bounded memory budgets.
    pub fn verify_canonical_fingerprint_file_with_index(
        path: &Path,
    ) -> Result<QttsVerifiedIndex, TtsError> {
        use std::io::{Read, Seek, SeekFrom};
        const MAX_TOKENIZER_JSON_BYTES: usize = 20 * 1024 * 1024;
        const CHUNK: usize = 256 * 1024;

        let mut file = File::open(path)
            .map_err(|e| TtsError::InvalidModel(format!("cannot open {}: {e}", path.display())))?;
        let file_meta = file
            .metadata()
            .map_err(|e| TtsError::InvalidModel(format!("cannot stat {}: {e}", path.display())))?;
        if !file_meta.is_file() {
            return Err(TtsError::InvalidModel("QTTS path is not a regular file".into()));
        }
        let file_size = file_meta.len();
        if file_size < QTTS_HEADER_LEN as u64 {
            return Err(TtsError::InvalidModel("file smaller than 128B QTTS header".into()));
        }
        let mut hdr = [0u8; QTTS_HEADER_LEN];
        file.read_exact(&mut hdr)
            .map_err(|e| TtsError::InvalidModel(format!("read header failed: {e}")))?;
        let parsed = ParsedQttsHeader::parse_header_bytes(&hdr, file_size)?;
        let expected_fp = parsed.model_fingerprint;
        let end = parsed.payload_start;
        let (meta_off, meta_len) = (parsed.metadata.offset, parsed.metadata.len);
        let (vocab_off, vocab_len) = (parsed.vocab.offset, parsed.vocab.len);
        let (prefix_off, prefix_len) = (parsed.prefix_kv.offset, parsed.prefix_kv.len);
        let (index_off, index_len) = (parsed.tensor_index.offset, parsed.tensor_index.len);
        let tensor_count = parsed.tensor_count;

        let mut sha = Sha256::new();
        let mut buf = vec![0u8; CHUNK];

        // 1. Metadata (bounded <= 1 MiB)
        file.seek(SeekFrom::Start(meta_off))
            .map_err(|e| TtsError::InvalidModel(format!("seek metadata failed: {e}")))?;
        let mut meta_bytes = vec![0u8; meta_len as usize];
        file.read_exact(&mut meta_bytes)
            .map_err(|e| TtsError::InvalidModel(format!("read metadata failed: {e}")))?;
        let metadata: QttsMetadata = serde_json::from_slice(&meta_bytes)
            .map_err(|e| TtsError::InvalidModel(format!("invalid metadata JSON: {e}")))?;
        sha.update(&meta_bytes);
        drop(meta_bytes);
        let self_describing = metadata.is_self_describing_index_only();

        // Self-describing index-only models do not use pre-baked section 3 prefix_kv; reject
        // unexpected payloads cleanly.
        if self_describing && prefix_len > 0 {
            return Err(TtsError::InvalidModel(format!(
                "{} v1 does not support section 3 prefix_kv payloads",
                metadata.arch_str()
            )));
        }

        // 2. Vocab section (validate structure, zero trailing bytes, identity remap for prosody_lm)
        let mut tokenizer_json = None;
        if vocab_len > 0 {
            file.seek(SeekFrom::Start(vocab_off))
                .map_err(|e| TtsError::InvalidModel(format!("seek vocab failed: {e}")))?;
            let mut vbytes = vec![0u8; vocab_len as usize];
            file.read_exact(&mut vbytes)
                .map_err(|e| TtsError::InvalidModel(format!("read vocab failed: {e}")))?;
            sha.update(&vbytes);
            let mut vslice = vbytes.as_slice();
            let vhdr = take(&mut vslice, 16, "vocab header")?;
            let vocab_count = read_u32_le(vhdr, 0);
            let orig_vocab_size = read_u32_le(vhdr, 4);
            let tok_len = checked_size(read_u32_le(vhdr, 8).into())?;
            if tok_len > MAX_TOKENIZER_JSON_BYTES {
                return Err(TtsError::InvalidModel("tokenizer JSON exceeds 20 MiB limit".into()));
            }
            let remap_bytes = checked_size(vocab_count.into())?
                .checked_mul(4)
                .ok_or_else(size_error)?;
            let remap_slice = take(&mut vslice, remap_bytes, "vocab remap")?;
            if self_describing {
                if vocab_count == 0 || vocab_count > orig_vocab_size {
                    return Err(TtsError::InvalidModel(format!(
                        "{} invalid vocab bounds (vocab_count={vocab_count}, orig={orig_vocab_size})",
                        metadata.arch_str()
                    )));
                }
                let mut prev: Option<u32> = None;
                for (i, &chunk) in remap_slice.as_chunks::<4>().0.iter().enumerate() {
                    let mapped = u32::from_le_bytes(chunk);
                    if mapped >= orig_vocab_size {
                        return Err(TtsError::InvalidModel(format!(
                            "{} vocab remap out of range (index {i} -> {mapped} >= {orig_vocab_size})",
                            metadata.arch_str()
                        )));
                    }
                    if let Some(p) = prev {
                        if mapped <= p {
                            return Err(TtsError::InvalidModel(format!(
                                "{} vocab remap must be strictly increasing (index {i}: {mapped} <= {p})",
                                metadata.arch_str()
                            )));
                        }
                    }
                    prev = Some(mapped);
                }
            }
            let tok_bytes = take(&mut vslice, tok_len, "tokenizer JSON")?;
            if !vslice.is_empty() {
                return Err(TtsError::InvalidModel("trailing bytes in vocab section".into()));
            }
            if tok_len > 0 {
                tokenizer_json = Some(tok_bytes.to_vec());
            }
        }

        // 3. Prefix KV index (collect payload ranges in order)
        enum PayloadCheck {
            Raw,
            F32Finite,
            F16Finite,
            Bf16Finite,
            Q8ScalesFinite { scale_bytes: u64 },
        }
        struct StreamBlob {
            off: u64,
            len: u64,
            check: PayloadCheck,
        }
        let mut blobs: Vec<StreamBlob> = Vec::with_capacity(tensor_count);
        if prefix_len > 0 {
            file.seek(SeekFrom::Start(prefix_off))
                .map_err(|e| TtsError::InvalidModel(format!("seek prefix_kv failed: {e}")))?;
            let mut pbytes = vec![0u8; prefix_len as usize];
            file.read_exact(&mut pbytes)
                .map_err(|e| TtsError::InvalidModel(format!("read prefix_kv failed: {e}")))?;
            sha.update(&pbytes);
            let mut slice = pbytes.as_slice();
            let vcount = read_u32_le(take(&mut slice, 8, "prefix_kv header")?, 0);
            let mut seen_voices = std::collections::HashSet::new();
            for _ in 0..vcount {
                let vid = read_name(&mut slice, "voice_id")?;
                if !seen_voices.insert(vid.clone()) {
                    return Err(TtsError::InvalidModel(format!("duplicate prefix_kv voice {vid}")));
                }
                let entry = take(&mut slice, 52, "prefix_kv entry")?;
                let kv_dtype_raw = read_u16_le(entry, 16);
                QuantDType::from_u16(kv_dtype_raw).ok_or_else(|| {
                    TtsError::InvalidModel(format!("unknown prefix_kv dtype {kv_dtype_raw}"))
                })?;
                let k_off = u64::from_le_bytes(entry[20..28].try_into().unwrap());
                let k_len = u64::from_le_bytes(entry[28..36].try_into().unwrap());
                let v_off = u64::from_le_bytes(entry[36..44].try_into().unwrap());
                let v_len = u64::from_le_bytes(entry[44..52].try_into().unwrap());
                if k_len == 0 || v_len == 0 || k_off < end || v_off < end
                    || k_off.checked_add(k_len).is_none_or(|e| e > file_size)
                    || v_off.checked_add(v_len).is_none_or(|e| e > file_size)
                {
                    return Err(TtsError::InvalidModel("invalid prefix_kv payload range".into()));
                }
                blobs.push(StreamBlob { off: k_off, len: k_len, check: PayloadCheck::Raw });
                blobs.push(StreamBlob { off: v_off, len: v_len, check: PayloadCheck::Raw });
            }
            if !slice.is_empty() {
                return Err(TtsError::InvalidModel("trailing bytes in prefix_kv section".into()));
            }
        }

        // 4. Tensor index (parse full descriptors, reject duplicates, alignment violations, trailing bytes)
        file.seek(SeekFrom::Start(index_off))
            .map_err(|e| TtsError::InvalidModel(format!("seek tensor_index failed: {e}")))?;
        let mut ibytes = vec![0u8; index_len as usize];
        file.read_exact(&mut ibytes)
            .map_err(|e| TtsError::InvalidModel(format!("read tensor_index failed: {e}")))?;
        sha.update(&ibytes);
        let mut islice = ibytes.as_slice();
        let mut tensors = Vec::with_capacity(tensor_count);
        let mut seen_tensors = std::collections::HashSet::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = read_name(&mut islice, "tensor name")?;
            if !seen_tensors.insert(name.clone()) {
                return Err(TtsError::InvalidModel(format!("duplicate tensor {name}")));
            }
            let entry = take(&mut islice, 56, "tensor_index entry")?;
            let dtype_raw = read_u16_le(entry, 2);
            let dtype = QuantDType::from_u16(dtype_raw).ok_or_else(|| {
                TtsError::InvalidModel(format!("unknown tensor dtype {dtype_raw} for {name}"))
            })?;
            let d_off = u64::from_le_bytes(entry[40..48].try_into().unwrap());
            let d_len = u64::from_le_bytes(entry[48..56].try_into().unwrap());
            if d_off < end || d_off.checked_add(d_len).is_none_or(|e| e > file_size) {
                return Err(TtsError::InvalidModel(format!(
                    "invalid tensor payload range for {name}"
                )));
            }
            if d_off % 64 != 0 {
                return Err(TtsError::InvalidModel(format!(
                    "tensor {name} payload offset {d_off} is not 64-byte aligned"
                )));
            }
            let tensor = QttsTensorEntry {
                name,
                module: TensorModule::from_u16(read_u16_le(entry, 0)),
                dtype,
                group_size: read_u16_le(entry, 4),
                ndim: read_u16_le(entry, 6),
                shape: [
                    read_u64_le(entry, 8),
                    read_u64_le(entry, 16),
                    read_u64_le(entry, 24),
                    read_u64_le(entry, 32),
                ],
                data_offset: checked_size(d_off)?,
                data_len: checked_size(d_len)?,
            };
            tensor.validate_layout()?;
            let check = if self_describing {
                match tensor.dtype {
                    QuantDType::F32 => PayloadCheck::F32Finite,
                    QuantDType::F16 => PayloadCheck::F16Finite,
                    QuantDType::Bf16 => PayloadCheck::Bf16Finite,
                    QuantDType::Q8_0G32 if tensor.ndim == 2 && tensor.group_size > 0 => {
                        let blocks = tensor.shape[1] / u64::from(tensor.group_size);
                        let scale_bytes = tensor
                            .shape[0]
                            .checked_mul(blocks)
                            .and_then(|v| v.checked_mul(2))
                            .ok_or_else(size_error)?;
                        PayloadCheck::Q8ScalesFinite { scale_bytes }
                    }
                    _ => PayloadCheck::Raw,
                }
            } else {
                PayloadCheck::Raw
            };
            tensors.push(tensor);
            blobs.push(StreamBlob { off: d_off, len: d_len, check });
        }
        if !islice.is_empty() {
            return Err(TtsError::InvalidModel("trailing tensor index data".into()));
        }
        drop(ibytes);

        // 5. Stream-hash all payload blobs in file order AND validate numeric finiteness in-stream
        blobs.sort_unstable_by_key(|b| b.off);
        for pair in blobs.windows(2) {
            if pair[0].off + pair[0].len > pair[1].off {
                return Err(TtsError::InvalidModel("overlapping QTTS payloads".into()));
            }
        }
        for blob in blobs {
            if blob.len == 0 {
                continue;
            }
            file.seek(SeekFrom::Start(blob.off))
                .map_err(|e| TtsError::InvalidModel(format!("seek failed: {e}")))?;
            let mut rem = blob.len;
            let mut pos_in_blob = 0u64;
            while rem > 0 {
                // Keep chunk length a multiple of 4 bytes so F32/F16/BF16 checks never straddle chunks
                let take_max = (buf.len() / 4) * 4;
                let take_n = (rem as usize).min(take_max);
                file.read_exact(&mut buf[..take_n])
                    .map_err(|e| TtsError::InvalidModel(format!("read failed: {e}")))?;
                sha.update(&buf[..take_n]);

                match blob.check {
                    PayloadCheck::Raw => {}
                    PayloadCheck::F32Finite => {
                        for &c in buf[..take_n].as_chunks::<4>().0 {
                            if !f32::from_le_bytes(c).is_finite() {
                                return Err(TtsError::InvalidModel(
                                    "non-finite F32 weight detected during streaming verify".into(),
                                ));
                            }
                        }
                    }
                    PayloadCheck::F16Finite => {
                        for &c in buf[..take_n].as_chunks::<2>().0 {
                            let bits = u16::from_le_bytes(c);
                            if (bits & 0x7C00) == 0x7C00 {
                                return Err(TtsError::InvalidModel(
                                    "non-finite F16 weight detected during streaming verify".into(),
                                ));
                            }
                        }
                    }
                    PayloadCheck::Bf16Finite => {
                        for &c in buf[..take_n].as_chunks::<2>().0 {
                            let bits = u16::from_le_bytes(c);
                            if (bits & 0x7F80) == 0x7F80 {
                                return Err(TtsError::InvalidModel(
                                    "non-finite BF16 weight detected during streaming verify".into(),
                                ));
                            }
                        }
                    }
                    PayloadCheck::Q8ScalesFinite { scale_bytes } => {
                        // In CanonicalQ8G32 layout, scales_bf16 occupy [0..scale_bytes]
                        if pos_in_blob < scale_bytes {
                            let check_len = ((scale_bytes - pos_in_blob) as usize).min(take_n);
                            for &c in buf[..check_len].as_chunks::<2>().0 {
                                let bits = u16::from_le_bytes(c);
                                if (bits & 0x7F80) == 0x7F80 {
                                    return Err(TtsError::InvalidModel(
                                        "non-finite BF16 scale in Q8_0_G32 tensor during streaming verify".into(),
                                    ));
                                }
                            }
                        }
                    }
                }
                pos_in_blob += take_n as u64;
                rem -= take_n as u64;
            }
        }

        let digest = sha.finalize();
        if digest[..16] != expected_fp {
            return Err(TtsError::InvalidModel(
                "QTTS canonical SHA-256 fingerprint mismatch (file corrupted or truncated)".into(),
            ));
        }
        Ok(QttsVerifiedIndex {
            metadata,
            file_size,
            fingerprint: expected_fp,
            tokenizer_json,
            tensors,
        })
    }
}

/// Verified streaming index snapshot returned by
/// [`QttsContainer::verify_canonical_fingerprint_file_with_index`].
#[derive(Debug, Clone)]
pub struct QttsVerifiedIndex {
    pub metadata: QttsMetadata,
    pub file_size: u64,
    pub fingerprint: [u8; 16],
    pub tokenizer_json: Option<Vec<u8>>,
    pub tensors: Vec<QttsTensorEntry>,
}

/// Minimal dependency-free RFC 6234 streaming SHA-256 hasher for QTTS integrity verification.
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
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

    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for (&k, &wi) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(k).wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64).wrapping_mul(8));
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.h, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.h, blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            Self::compress(&mut self.h, &blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.h, &blk);
        let mut out = [0u8; 32];
        for (i, &w) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(unix)]
unsafe fn libc_dup(fd: i32) -> i32 {
    extern "C" {
        fn dup(oldfd: i32) -> i32;
    }
    dup(fd)
}

fn map_asset(file: &File, offset: u64, requested_len: Option<u64>) -> Result<Mmap, TtsError> {
    // File::metadata is the standard library's descriptor-based fstat wrapper on Unix.
    // Query the owned (duplicated) descriptor so a path replacement cannot change the file.
    let file_size = file
        .metadata()
        .map_err(|e| TtsError::InvalidModel(format!("cannot stat model file: {e}")))?
        .len();
    let len = requested_len.unwrap_or(file_size);
    let end = offset.checked_add(len).ok_or_else(size_error)?;
    if len == 0 || end > file_size {
        return Err(TtsError::InvalidModel(format!(
            "invalid QTTS mapping [{offset}..{end}] for file size {file_size}"
        )));
    }
    let len = checked_size(len)?;
    // Safety: the requested extent exists and model assets must remain immutable
    // for the lifetime of the mapping. The packer publishes by atomic replacement.
    unsafe { MmapOptions::new().offset(offset).len(len).map(file) }
        .map_err(|e| TtsError::InvalidModel(format!("mmap failed at offset {offset}: {e}")))
}

/// Compute the maximal relative `[rel_start, rel_start + rel_len)` byte subrange fully
/// contained within `[offset, offset + len)` whose **actual virtual address**
/// `[base_addr + rel_start, base_addr + rel_start + rel_len)` is aligned to `page_size`
/// (power of two). Accounting for `base_addr` prevents `madvise` from rounding downward
/// into adjacent pages when `MemoryMappedFd` maps at a non-page-aligned file offset.
pub(crate) fn inward_page_aligned_range(
    base_addr: usize,
    offset: usize,
    len: usize,
    page_size: usize,
) -> Option<(usize, usize)> {
    if page_size == 0 || !page_size.is_power_of_two() || len == 0 {
        return None;
    }
    let virt_start = base_addr.checked_add(offset)?;
    let virt_end = virt_start.checked_add(len)?;
    let mask = page_size - 1;
    let aligned_virt_start = virt_start.checked_add(mask)? & !mask;
    let aligned_virt_end = virt_end & !mask;
    if aligned_virt_end <= aligned_virt_start {
        return None;
    }
    Some((
        aligned_virt_start - base_addr,
        aligned_virt_end - aligned_virt_start,
    ))
}

fn size_error() -> TtsError {
    TtsError::InvalidModel("QTTS size or offset overflow".into())
}

fn checked_size(value: u64) -> Result<usize, TtsError> {
    let size = usize::try_from(value).map_err(|_| size_error())?;
    isize::try_from(size).map_err(|_| size_error())?;
    Ok(size)
}

/// Read an offset/length pair from a fixed-size record already checked by the caller.
fn read_region(
    mmap: &[u8],
    record: &[u8],
    field: usize,
    minimum: usize,
    label: &str,
) -> Result<Range<usize>, TtsError> {
    let offset = checked_size(read_u64_le(record, field))?;
    let len = checked_size(read_u64_le(record, field + 8))?;
    let end = offset.checked_add(len).ok_or_else(size_error)?;
    if offset % 64 != 0 || (len != 0 && offset < minimum) || end > mmap.len() {
        return Err(TtsError::InvalidModel(format!(
            "invalid {label} range [{offset}..{end}]"
        )));
    }
    Ok(offset..end)
}

/// Advance only after confirming that the complete field fits in this section.
fn take<'a>(bytes: &mut &'a [u8], len: usize, label: &str) -> Result<&'a [u8], TtsError> {
    let (field, rest) = bytes
        .split_at_checked(len)
        .ok_or_else(|| TtsError::InvalidModel(format!("truncated {label}")))?;
    *bytes = rest;
    Ok(field)
}

fn read_name(bytes: &mut &[u8], label: &str) -> Result<String, TtsError> {
    let len = checked_size(read_u32_le(take(bytes, 4, label)?, 0).into())?;
    let name = take(bytes, len, label)?;
    std::str::from_utf8(name)
        .map(str::to_owned)
        .map_err(|_| TtsError::InvalidModel(format!("invalid UTF-8 {label}")))
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Standard IEEE 802.3 CRC32 (matches Python `zlib.crc32(...) & 0xFFFFFFFF`).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEX: usize = 256;
    const FIRST: usize = INDEX + 8; // u32 length + four-byte name

    fn seal_header(bytes: &mut [u8]) {
        let crc = crc32_ieee(&bytes[..100]);
        bytes[100..104].copy_from_slice(&crc.to_le_bytes());
    }

    fn fixture() -> Vec<u8> {
        let mut bytes = vec![0; 608];
        let meta =
            br#"{"model_id":"tiny","preset":"test","sample_rate":24000,"frame_rate_hz":12.5}"#;
        bytes[..8].copy_from_slice(QTTS_MAGIC);
        bytes[8..12].copy_from_slice(&QTTS_VERSION.to_le_bytes());
        bytes[16..32].fill(42); // v1 fingerprints are opaque to the reader.
        bytes[32..40].copy_from_slice(&128u64.to_le_bytes());
        bytes[40..48].copy_from_slice(&(meta.len() as u64).to_le_bytes());
        bytes[80..88].copy_from_slice(&(INDEX as u64).to_le_bytes());
        bytes[88..96].copy_from_slice(&128u64.to_le_bytes());
        bytes[96..100].copy_from_slice(&2u32.to_le_bytes());
        bytes[128..128 + meta.len()].copy_from_slice(meta);
        for (off, name, dtype, start, len) in [
            (INDEX, b"proj", 4u16, 384u64, 80u64),
            (INDEX + 64, b"head", 3, 512, 96),
        ] {
            let entry = &mut bytes[off..off + 64];
            entry[..4].copy_from_slice(&4u32.to_le_bytes());
            entry[4..8].copy_from_slice(name);
            entry[10..12].copy_from_slice(&dtype.to_le_bytes());
            entry[12..14].copy_from_slice(&32u16.to_le_bytes());
            entry[14..16].copy_from_slice(&2u16.to_le_bytes());
            entry[16..24].copy_from_slice(&1u64.to_le_bytes());
            entry[24..32].copy_from_slice(&32u64.to_le_bytes());
            entry[48..56].copy_from_slice(&start.to_le_bytes());
            entry[56..64].copy_from_slice(&len.to_le_bytes());
        }
        seal_header(&mut bytes);
        bytes
    }

    fn parse(bytes: &[u8]) -> Result<QttsContainer, TtsError> {
        let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
        map.copy_from_slice(bytes);
        QttsContainer::from_mmap(map.make_read_only().unwrap(), false)
    }

    fn reject(bytes: &[u8]) {
        assert!(matches!(parse(bytes), Err(TtsError::InvalidModel(_))));
    }

    #[test]
    fn row_q8_layout_is_distinct_from_grouped_q8() {
        let mut bytes = fixture();
        let off = INDEX + 64;
        bytes[off + 10..off + 12].copy_from_slice(&5u16.to_le_bytes());
        bytes[off + 12..off + 14].fill(0);
        bytes[off + 56..off + 64].copy_from_slice(&36u64.to_le_bytes());
        bytes[512..516].copy_from_slice(&0.5f32.to_le_bytes());
        let model = parse(&bytes).unwrap();
        assert_eq!(model.tensor_row_q8("head", 1, 32).unwrap().shape(), (1, 32));
        assert!(model.tensor_row_q8("head", 32, 1).is_err());
        assert!(model.tensor_q8_view("head").is_err());
        bytes[512..516].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(parse(&bytes).unwrap().tensor_row_q8("head", 1, 32).is_err());
        bytes[off + 12..off + 14].copy_from_slice(&32u16.to_le_bytes());
        reject(&bytes);
    }

    #[test]
    fn legacy_v1_quantized_payloads_are_readable() {
        let model = parse(&fixture()).unwrap();
        assert_eq!(model.model_fingerprint, [42; 16]);
        assert_eq!(model.tensor_bytes("proj").unwrap().1.len(), 80);
        assert!(model.tensor_q8_view("head").is_ok());
    }

    #[test]
    fn rejects_corrupt_header_and_truncation() {
        let mut bytes = fixture();
        for len in [1, 127, 128, INDEX, 607] {
            reject(&bytes[..len]);
        }
        bytes[16] ^= 1;
        reject(&bytes);
        bytes[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
        seal_header(&mut bytes);
        reject(&bytes);
    }

    #[test]
    fn rejects_excessive_tensor_count_before_allocation() {
        let mut bytes = fixture();
        for count in [3u32, 65_537, u32::MAX] {
            bytes[96..100].copy_from_slice(&count.to_le_bytes());
            seal_header(&mut bytes);
            reject(&bytes);
        }
    }

    #[test]
    fn rejects_duplicate_and_truncated_names() {
        let mut bytes = fixture();
        bytes[INDEX + 68..INDEX + 72].copy_from_slice(b"proj");
        reject(&bytes);
        bytes[INDEX..INDEX + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        reject(&bytes);
    }

    #[test]
    fn rejects_overflowing_dimensions_and_byte_lengths() {
        for (rows, cols) in [(u64::MAX, 32u64), (1 << 60, 32), (0, 32), (1, 33)] {
            let mut bytes = fixture();
            bytes[FIRST + 8..FIRST + 16].copy_from_slice(&rows.to_le_bytes());
            bytes[FIRST + 16..FIRST + 24].copy_from_slice(&cols.to_le_bytes());
            reject(&bytes);
        }
        let mut bytes = fixture();
        bytes[FIRST + 2..FIRST + 6].fill(0); // F32, no groups
        bytes[FIRST + 8..FIRST + 16].copy_from_slice(&(1u64 << 57).to_le_bytes());
        reject(&bytes); // 2^62 elements times four bytes
    }

    #[test]
    fn rejects_invalid_rank_group_and_payload_ranges() {
        for (field, value) in [(6, 0u16), (6, 5), (4, 0), (4, 16), (4, 64)] {
            let mut bytes = fixture();
            bytes[FIRST + field..FIRST + field + 2].copy_from_slice(&value.to_le_bytes());
            reject(&bytes);
        }
        for (field, value) in [
            (40, 128u64),
            (40, 385),
            (40, 448),
            (40, 576),
            (40, u64::MAX),
            (48, 79),
            (48, 81),
            (48, u64::MAX),
            (64 + 48, 95),
        ] {
            let mut bytes = fixture();
            bytes[FIRST + field..FIRST + field + 8].copy_from_slice(&value.to_le_bytes());
            reject(&bytes);
        }
    }

    #[cfg(unix)]
    #[test]
    fn fd_extent_checked_before_mapping_and_original_fd_preserved() {
        use std::io::Write;
        use std::os::fd::AsRawFd;

        let path = std::env::temp_dir().join(format!("qtts-fd-{}", std::process::id()));
        let mut file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        std::fs::remove_file(&path).unwrap();
        let bytes = fixture();
        let len = bytes.len() as u64;
        file.write_all(&[0; 12]).unwrap(); // non-page-aligned APK asset
        file.write_all(&bytes).unwrap();
        let open = |offset, len| {
            QttsContainer::open(&ModelSource::MemoryMappedFd {
                fd: file.as_raw_fd(),
                offset,
                len,
            })
        };
        for (offset, size) in [(12, 0), (12, len + 1), (u64::MAX, len), (12, u64::MAX)] {
            assert!(matches!(open(offset, size), Err(TtsError::InvalidModel(_))));
        }
        assert_eq!(open(12, len).unwrap().tensors.len(), 2);
        file.set_len(12 + len - 1).unwrap();
        assert!(matches!(open(12, len), Err(TtsError::InvalidModel(_))));
        assert_eq!(file.metadata().unwrap().len(), 12 + len - 1);
    }

    #[test]
    fn metadata_omitted_and_retired_qwen3_tts_map_to_unknown() {
        let omitted_arch_json = r#"{
            "model_id": "legacy-without-arch",
            "preset": "legacy",
            "sample_rate": 24000,
            "frame_rate_hz": 12.5,
            "num_codebooks": 16
        }"#;
        let omitted: QttsMetadata =
            serde_json::from_str(omitted_arch_json).expect("parse omitted arch meta");
        assert_eq!(omitted.model_arch, "");
        assert_eq!(omitted.arch(), ModelArch::Unknown(String::new()));
        assert!(!omitted.is_self_describing_index_only());
        assert!(omitted.model_config.is_null());

        let legacy_json = r#"{
            "model_arch": "qwen3_tts",
            "model_id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "preset": "qwen3-tts-12hz-1.7b",
            "sample_rate": 24000,
            "frame_rate_hz": 12.5,
            "num_codebooks": 16
        }"#;
        let meta: QttsMetadata = serde_json::from_str(legacy_json).expect("parse legacy meta");
        assert_eq!(meta.arch(), ModelArch::Unknown("qwen3_tts".to_owned()));
        assert_eq!(meta.model_arch, "qwen3_tts");
        assert!(meta.model_config.is_null());
    }

    #[test]
    fn metadata_parses_voxcpm15_with_embedded_config() {
        let vox_json = r#"{
            "model_arch": "voxcpm15",
            "model_id": "openbmb/VoxCPM1.5",
            "preset": "voxcpm-1.5",
            "sample_rate": 44100,
            "frame_rate_hz": 6.25,
            "num_codebooks": 0,
            "model_config": { "architecture": "voxcpm", "patch_size": 4 }
        }"#;
        let meta: QttsMetadata = serde_json::from_str(vox_json).expect("parse voxcpm meta");
        assert_eq!(meta.arch(), ModelArch::VoxCpm15);
        assert_eq!(meta.sample_rate, 44100);
        assert_eq!(meta.model_config["patch_size"], 4);
    }

    #[test]
    fn prosody_lm_vocab_remap_accepts_pruned_monotonic_and_rejects_bad_remaps() {
        use std::io::Write;

        let build_prosody_qtts = |orig_vocab: u32, remap: &[u32]| -> Vec<u8> {
            let meta = br#"{"model_arch":"prosody_lm","model_id":"tiny_prosody","preset":"q8","sample_rate":24000,"frame_rate_hz":0.0}"#;
            let tok = br#"{"model":{"vocab":{},"merges":[]}}"#;
            let mut vocab = Vec::new();
            vocab.extend_from_slice(&(remap.len() as u32).to_le_bytes());
            vocab.extend_from_slice(&orig_vocab.to_le_bytes());
            vocab.extend_from_slice(&(tok.len() as u32).to_le_bytes());
            vocab.extend_from_slice(&0u32.to_le_bytes());
            for &id in remap {
                vocab.extend_from_slice(&id.to_le_bytes());
            }
            vocab.extend_from_slice(tok);

            let meta_off = 128u64;
            let vocab_off = (meta_off + meta.len() as u64).div_ceil(64) * 64;
            let index_off = (vocab_off + vocab.len() as u64).div_ceil(64) * 64;
            let data_off = (index_off + 64).div_ceil(64) * 64;
            let total = (data_off + 64) as usize;
            let mut buf = vec![0u8; total];
            buf[..8].copy_from_slice(QTTS_MAGIC);
            buf[8..12].copy_from_slice(&QTTS_VERSION.to_le_bytes());
            buf[32..40].copy_from_slice(&meta_off.to_le_bytes());
            buf[40..48].copy_from_slice(&(meta.len() as u64).to_le_bytes());
            buf[48..56].copy_from_slice(&vocab_off.to_le_bytes());
            buf[56..64].copy_from_slice(&(vocab.len() as u64).to_le_bytes());
            buf[80..88].copy_from_slice(&index_off.to_le_bytes());
            buf[88..96].copy_from_slice(&64u64.to_le_bytes());
            buf[96..100].copy_from_slice(&1u32.to_le_bytes());
            buf[meta_off as usize..meta_off as usize + meta.len()].copy_from_slice(meta);
            buf[vocab_off as usize..vocab_off as usize + vocab.len()].copy_from_slice(&vocab);
            let entry = &mut buf[index_off as usize..index_off as usize + 64];
            entry[..4].copy_from_slice(&4u32.to_le_bytes());
            entry[4..8].copy_from_slice(b"head");
            entry[10..12].copy_from_slice(&0u16.to_le_bytes()); // F32
            entry[14..16].copy_from_slice(&2u16.to_le_bytes());
            entry[16..24].copy_from_slice(&2u64.to_le_bytes());
            entry[24..32].copy_from_slice(&2u64.to_le_bytes());
            entry[48..56].copy_from_slice(&data_off.to_le_bytes());
            entry[56..64].copy_from_slice(&16u64.to_le_bytes());

            let mut sha = Sha256::new();
            sha.update(meta);
            sha.update(&vocab);
            sha.update(&buf[index_off as usize..index_off as usize + 64]);
            sha.update(&buf[data_off as usize..data_off as usize + 16]);
            let digest = sha.finalize();
            buf[16..32].copy_from_slice(&digest[..16]);
            seal_header(&mut buf);
            buf
        };

        let verify_bytes = |bytes: &[u8]| {
            let p = std::env::temp_dir().join(format!(
                "qtts-prosody-remap-{}-{}.qtts",
                std::process::id(),
                bytes.len()
            ));
            let mut f = File::create(&p).unwrap();
            f.write_all(bytes).unwrap();
            drop(f);
            let res = QttsContainer::verify_canonical_fingerprint_file_with_index(&p);
            let _ = std::fs::remove_file(&p);
            res
        };

        // 1. Unpruned identity remap passes.
        verify_bytes(&build_prosody_qtts(4, &[0, 1, 2, 3])).expect("identity remap must pass");
        // 2. Pruned strictly increasing remap passes.
        verify_bytes(&build_prosody_qtts(10, &[0, 2, 5, 9])).expect("pruned monotonic remap must pass");
        // 3. Non-monotonic / duplicate remap rejected with exact reason.
        let err_dup = verify_bytes(&build_prosody_qtts(10, &[0, 5, 5, 9]))
            .unwrap_err()
            .to_string();
        assert!(err_dup.contains("strictly increasing"), "unexpected err: {err_dup}");
        let err_dec = verify_bytes(&build_prosody_qtts(10, &[0, 6, 3, 9]))
            .unwrap_err()
            .to_string();
        assert!(err_dec.contains("strictly increasing"), "unexpected err: {err_dec}");
        // 4. Out-of-range remap rejected with exact reason.
        let err_oor = verify_bytes(&build_prosody_qtts(10, &[0, 2, 10]))
            .unwrap_err()
            .to_string();
        assert!(err_oor.contains("out of range"), "unexpected err: {err_oor}");
    }

    #[test]
    fn weight_package_open_arch_str_and_nn_loaders() {
        let model = parse(&fixture()).unwrap();
        // Omitted model_arch defaults to empty string (never pretends to be retired Qwen3-TTS).
        assert_eq!(model.arch_str(), "");
        assert_eq!(model.metadata.arch_str(), "");
        assert_eq!(model.arch(), ModelArch::Unknown(String::new()));

        // Open custom model arch string round-trips through metadata.
        let ming_meta: QttsMetadata = serde_json::from_str(
            r#"{"model_arch":"ming_omni_v1","model_id":"ming","preset":"q4","sample_rate":24000,"frame_rate_hz":12.5}"#,
        )
        .unwrap();
        assert_eq!(ming_meta.arch_str(), "ming_omni_v1");
        assert_eq!(ming_meta.arch(), ModelArch::Unknown("ming_omni_v1".into()));

        // Typed voice-nn zero-copy loaders work directly on WeightPackage.
        let emb = model.load_embedding("head").expect("Q8 embedding view");
        assert_eq!(emb.rows(), 1);
        assert_eq!(emb.dim(), 32);

        let dir = std::env::temp_dir().join(format!(
            "voice_runtime_pkg_repack_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let repack = model
            .open_or_build_repack_cache(&dir, IsaTier::Scalar)
            .expect("repack Q4");
        let lin_q4 = model
            .load_linear_weight(&repack, "proj")
            .expect("Q4 linear weight");
        assert!(matches!(lin_q4, LinearWeight::Q4(_)));
        let lin_q8 = model
            .load_linear_weight(&repack, "head")
            .expect("Q8 linear weight");
        assert!(matches!(lin_q8, LinearWeight::Q8(_)));
        assert!(model.load_float_weight("missing").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inward_page_aligned_range_handles_4k_16k_boundaries_fd_offsets_and_overflow() {
        // 4 KiB pages (page-aligned base)
        assert_eq!(inward_page_aligned_range(0, 0, 4096, 4096), Some((0, 4096)));
        assert_eq!(inward_page_aligned_range(0, 1, 4095, 4096), None);
        assert_eq!(inward_page_aligned_range(0, 1, 8192, 4096), Some((4096, 4096)));
        assert_eq!(inward_page_aligned_range(0, 4096, 10000, 4096), Some((4096, 8192)));
        assert_eq!(inward_page_aligned_range(0, 2000, 4000, 4096), None);
        // 4 KiB pages with non-page-aligned FD base_addr (e.g. offset=12 inside a page):
        // relative [4096, 12288) sits at virtual [4108, 12300) -> inward page range is virtual [8192, 12288),
        // i.e. relative (8180, 4096), strictly avoiding virtual page [4096, 8192) and [12288, 16384)!
        assert_eq!(
            inward_page_aligned_range(12, 4096, 8192, 4096),
            Some((8180, 4096))
        );
        assert_eq!(inward_page_aligned_range(12, 4096, 4096, 4096), None);
        // 16 KiB Android pages (page-aligned & non-page-aligned FD base_addr)
        assert_eq!(inward_page_aligned_range(0, 0, 16384, 16384), Some((0, 16384)));
        assert_eq!(inward_page_aligned_range(0, 128, 32768, 16384), Some((16384, 16384)));
        assert_eq!(inward_page_aligned_range(0, 128, 49152, 16384), Some((16384, 32768)));
        assert_eq!(inward_page_aligned_range(0, 100, 20000, 16384), None);
        assert_eq!(
            inward_page_aligned_range(12, 16384, 32768, 16384),
            Some((32756, 16384))
        );
        assert_eq!(inward_page_aligned_range(4096, 16384, 16384, 16384), None);
        // Degenerate / overflow cases
        assert_eq!(inward_page_aligned_range(0, 0, 0, 4096), None);
        assert_eq!(inward_page_aligned_range(0, 0, 4096, 0), None);
        assert_eq!(inward_page_aligned_range(0, 0, 4096, 3000), None);
        assert_eq!(inward_page_aligned_range(0, usize::MAX - 10, 20, 4096), None);
        assert_eq!(inward_page_aligned_range(0, usize::MAX - 10, 5, 4096), None);
        assert_eq!(inward_page_aligned_range(usize::MAX - 10, 20, 4096, 4096), None);
    }

    #[cfg(unix)]
    #[test]
    fn advise_dontneed_tensor_reclaims_file_backed_pages_and_preserves_data() {
        use std::io::Write;
        use std::os::unix::io::AsRawFd;

        let tensor_bytes_len = 256 * 1024usize; // 256 KiB (> 16 KiB Android page and 4 KiB Linux page)
        let num_f32 = tensor_bytes_len / 4;
        let meta = br#"{"model_id":"reclaim","preset":"test","sample_rate":24000,"frame_rate_hz":12.5}"#;
        let index_off = 256u64;
        let data_off = 384u64; // intentionally not 4 KiB / 16 KiB aligned to exercise inward rounding
        let mut buf = vec![0u8; data_off as usize + tensor_bytes_len];
        buf[..8].copy_from_slice(QTTS_MAGIC);
        buf[8..12].copy_from_slice(&QTTS_VERSION.to_le_bytes());
        buf[16..32].fill(7);
        buf[32..40].copy_from_slice(&128u64.to_le_bytes());
        buf[40..48].copy_from_slice(&(meta.len() as u64).to_le_bytes());
        buf[80..88].copy_from_slice(&index_off.to_le_bytes());
        buf[88..96].copy_from_slice(&64u64.to_le_bytes());
        buf[96..100].copy_from_slice(&1u32.to_le_bytes());
        buf[128..128 + meta.len()].copy_from_slice(meta);

        let entry = &mut buf[index_off as usize..index_off as usize + 64];
        entry[..4].copy_from_slice(&4u32.to_le_bytes());
        entry[4..8].copy_from_slice(b"blob");
        entry[10..12].copy_from_slice(&0u16.to_le_bytes()); // F32
        entry[14..16].copy_from_slice(&1u16.to_le_bytes()); // 1D
        entry[16..24].copy_from_slice(&(num_f32 as u64).to_le_bytes());
        entry[48..56].copy_from_slice(&data_off.to_le_bytes());
        entry[56..64].copy_from_slice(&(tensor_bytes_len as u64).to_le_bytes());
        for (i, byte) in buf[data_off as usize..].iter_mut().enumerate() {
            *byte = (i.wrapping_mul(37).wrapping_add(13) & 0xFF) as u8;
        }
        seal_header(&mut buf);

        let path = std::env::temp_dir().join(format!(
            "qtts-dontneed-{}.qtts",
            std::process::id()
        ));
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&buf).unwrap();
        }
        let pkg = WeightPackage::open(&ModelSource::FilePath(path.to_string_lossy().into()))
            .expect("open file-backed qtts");

        assert_eq!(pkg.advise_dontneed_tensor("unknown"), 0);
        let expected_slice = &buf[data_off as usize..];
        assert_eq!(pkg.tensor_bytes("blob").unwrap().1, expected_slice);
        let advised = pkg.advise_dontneed_tensor("blob");
        assert!(advised > 0, "expected non-zero advised bytes for 256 KiB tensor");
        assert!(advised <= tensor_bytes_len);
        // After MADV_DONTNEED on read-only file mapping, bytes must remain 100% intact.
        assert_eq!(pkg.tensor_bytes("blob").unwrap().1, expected_slice);

        // Non-page-aligned MemoryMappedFd (prefix = 12 bytes): must align on actual virtual address
        // without spilling into boundary pages and preserve full file contents.
        let fd_path = std::env::temp_dir().join(format!(
            "qtts-dontneed-fd-{}.bin",
            std::process::id()
        ));
        {
            let mut f = File::create(&fd_path).unwrap();
            f.write_all(&[0xABu8; 12]).unwrap();
            f.write_all(&buf).unwrap();
            f.write_all(&[0xCDu8; 12]).unwrap();
        }
        {
            let f = File::open(&fd_path).unwrap();
            let fd_pkg = WeightPackage::open(&ModelSource::MemoryMappedFd {
                fd: f.as_raw_fd(),
                offset: 12,
                len: buf.len() as u64,
            })
            .expect("open non-page-aligned MemoryMappedFd");
            let fd_advised = fd_pkg.advise_dontneed_tensor("blob");
            assert!(fd_advised > 0 && fd_advised <= tensor_bytes_len);
            assert_eq!(fd_pkg.tensor_bytes("blob").unwrap().1, expected_slice);
        }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&fd_path);

        // Anonymous-backed large (256 KiB) fixture must NEVER invoke MADV_DONTNEED
        // (removing the `file_backed` guard would return > 0 and zero anonymous pages!).
        let anon_pkg = parse(&buf).unwrap();
        assert_eq!(anon_pkg.advise_dontneed_tensor("blob"), 0);
        assert_eq!(anon_pkg.tensor_bytes("blob").unwrap().1, expected_slice);
    }
}
