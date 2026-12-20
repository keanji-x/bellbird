//! Shared zero-copy weight views, linear/embedding layers, PRNG, and safe tap helpers
//! used across VoxCPM 1.5 / VoxCPM2.

use crate::qtts_format::QttsContainer;
use voice_contract::TtsError;
use voice_hal::arena::StaticArena;
use voice_hal::kleidiai::{KleidiCpuBackend, RepackedQ4View};
use voice_hal::ops::matmul_q8_g32_view;
use voice_hal::quant::{bf16_to_f32, f16_to_f32, CanonicalQ8G32View, QuantDType};
use voice_hal::repack::RepackCache;
use voice_hal::thread_pool::ClusterThreadPool;

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for i8 {}
    impl Sealed for u16 {}
    impl Sealed for f32 {}
}

/// Primitive numeric types whose every bit pattern is valid and which contain no padding.
pub(crate) trait Pod: sealed::Sealed + Copy {}
impl Pod for u8 {}
impl Pod for i8 {}
impl Pod for u16 {}
impl Pod for f32 {}

/// Zero-copy view of `bytes` as `&[T]`, rejecting any misalignment or partial trailing bytes.
#[inline]
pub(crate) fn bytes_as_slice<T: Pod>(bytes: &[u8]) -> Option<&[T]> {
    // SAFETY: `T: Pod` is sealed to `u8`/`i8`/`u16`/`f32`, where every bit pattern is valid
    // with no padding; checking empty `head`/`tail` guarantees alignment and exact byte length.
    let (head, data, tail) = unsafe { bytes.align_to::<T>() };
    (head.is_empty() && tail.is_empty()).then_some(data)
}

/// Zero-copy byte view of an initialized `&[T]` slice (`T: Pod`).
#[cfg(test)]
#[inline]
fn slice_as_bytes<T: Pod>(slice: &[T]) -> &[u8] {
    // SAFETY: `T: Pod` has no padding bytes and `u8` has alignment 1, so `align_to::<u8>()`
    // always places all bytes in the middle slice.
    let (head, bytes, tail) = unsafe { slice.align_to::<u8>() };
    debug_assert!(head.is_empty() && tail.is_empty());
    bytes
}

/// Zero-copy borrowed float weight slice directly from an `mmap`'d `.qtts` container.
#[derive(Clone, Copy)]
pub(crate) struct FloatWeightView<'a> {
    pub(crate) dtype: QuantDType,
    pub(crate) bytes: &'a [u8],
    pub(crate) shape: [usize; 4],
    pub(crate) ndim: usize,
}

impl<'a> FloatWeightView<'a> {
    pub(crate) fn from_qtts(container: &'a QttsContainer, name: &str) -> Result<Self, TtsError> {
        let (entry, bytes) = container
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing float tensor: {name}")))?;
        match entry.dtype {
            QuantDType::F16 | QuantDType::F32 | QuantDType::Bf16 => {}
            other => {
                return Err(TtsError::InvalidModel(format!(
                    "tensor {name} expected F16/F32/BF16, got {other:?}"
                )));
            }
        }
        let view = Self {
            dtype: entry.dtype,
            bytes,
            shape: [
                entry.shape[0] as usize,
                entry.shape[1] as usize,
                entry.shape[2] as usize,
                entry.shape[3] as usize,
            ],
            ndim: entry.ndim as usize,
        };
        let width = if view.dtype == QuantDType::F32 { 4 } else { 2 };
        if view.checked_elements(width).is_none() {
            return Err(TtsError::InvalidModel(format!(
                "invalid float tensor extent for {name}"
            )));
        }
        Ok(view)
    }

    fn checked_elements(&self, width: usize) -> Option<usize> {
        let n = self
            .shape
            .get(..self.ndim)?
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))?;
        let bytes = n.checked_mul(width)?;
        (self.ndim > 0 && n != 0 && bytes <= isize::MAX as usize && bytes <= self.bytes.len())
            .then_some(n)
    }

    #[inline]
    pub(crate) fn num_elems(&self) -> usize {
        self.shape[..self.ndim.min(4)].iter().product()
    }

    #[inline]
    pub(crate) fn get_f32(&self, idx: usize) -> f32 {
        match self.dtype {
            QuantDType::F16 => {
                let off = idx * 2;
                f16_to_f32(u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]]))
            }
            QuantDType::F32 => {
                let off = idx * 4;
                f32::from_le_bytes([
                    self.bytes[off],
                    self.bytes[off + 1],
                    self.bytes[off + 2],
                    self.bytes[off + 3],
                ])
            }
            QuantDType::Bf16 => {
                let off = idx * 2;
                bf16_to_f32(u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]]))
            }
            _ => unreachable!(),
        }
    }

    /// Decode a contiguous range `[start .. start + dst.len()]` into `dst`.
    pub(crate) fn decode_range(&self, start: usize, dst: &mut [f32]) {
        let len = dst.len();
        match self.dtype {
            QuantDType::F16 => {
                let slice = &self.bytes[start * 2..(start + len) * 2];
                for (d, &ch) in dst.iter_mut().zip(slice.as_chunks::<2>().0) {
                    *d = f16_to_f32(u16::from_le_bytes(ch));
                }
            }
            QuantDType::F32 => {
                let slice = &self.bytes[start * 4..(start + len) * 4];
                for (d, &ch) in dst.iter_mut().zip(slice.as_chunks::<4>().0) {
                    *d = f32::from_le_bytes(ch);
                }
            }
            QuantDType::Bf16 => {
                let slice = &self.bytes[start * 2..(start + len) * 2];
                for (d, &ch) in dst.iter_mut().zip(slice.as_chunks::<2>().0) {
                    *d = bf16_to_f32(u16::from_le_bytes(ch));
                }
            }
            _ => unreachable!(),
        }
    }

    /// Zero-copy view as IEEE-754 `u16` FP16 slice when `dtype == F16` and 2-byte aligned.
    #[inline]
    pub(crate) fn as_f16_slice(&self) -> Option<&'a [u16]> {
        if self.dtype != QuantDType::F16 {
            return None;
        }
        let n = self.checked_elements(2)?;
        let data = bytes_as_slice::<u16>(self.bytes.get(..n.checked_mul(2)?)?)?;
        (data.len() == n).then_some(data)
    }

    /// Zero-copy view as `f32` slice when `dtype == F32` and 4-byte aligned.
    #[inline]
    pub(crate) fn as_f32_slice(&self) -> Option<&'a [f32]> {
        if self.dtype != QuantDType::F32 {
            return None;
        }
        let n = self.checked_elements(4)?;
        let data = bytes_as_slice::<f32>(self.bytes.get(..n.checked_mul(4)?)?)?;
        (data.len() == n).then_some(data)
    }
}

/// Zero-copy linear weight dispatch (`Q4_0_G32` from `.repack` or `Q8_0_G32` from `.qtts`).
#[derive(Clone, Copy)]
pub(crate) enum LinearWeight<'a> {
    Q4(RepackedQ4View<'a>),
    Q8(CanonicalQ8G32View<'a>),
}

impl<'a> LinearWeight<'a> {
    pub(crate) fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        name: &str,
    ) -> Result<Self, TtsError> {
        let (entry, _) = container
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing linear tensor: {name}")))?;
        match entry.dtype {
            QuantDType::Q4_0G32 => {
                let view = repack.get(name).ok_or_else(|| {
                    TtsError::InvalidModel(format!(
                        "missing repacked Q4 tensor in RepackCache: {name}"
                    ))
                })?;
                if entry.ndim != 2 || entry.shape[..2] != [view.n as u64, view.k as u64] {
                    return Err(TtsError::InvalidModel(format!(
                        "repacked dimensions differ for {name}"
                    )));
                }
                Ok(Self::Q4(view))
            }
            QuantDType::Q8_0G32 => Ok(Self::Q8(container.tensor_q8_view(name)?)),
            other => Err(TtsError::InvalidModel(format!(
                "unsupported linear weight dtype {other:?} for {name}"
            ))),
        }
    }

    pub(crate) fn matches(&self, rows: usize, cols: usize) -> bool {
        let k = match self {
            Self::Q4(v) => v.k,
            Self::Q8(v) => v.k,
        };
        self.n() == rows && k == cols && rows > 0 && cols > 0
    }

    #[inline]
    pub(crate) fn n(&self) -> usize {
        match self {
            Self::Q4(v) => v.n,
            Self::Q8(v) => v.n,
        }
    }

    #[inline]
    pub(crate) fn matmul(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        m: usize,
        lhs: &[f32],
        dst: &mut [f32],
    ) {
        match *self {
            Self::Q4(v) => backend.matmul_q4_g32(pool, arena, m, lhs, v, dst),
            Self::Q8(v) => matmul_q8_g32_view(pool, m, lhs, v, dst),
        }
    }
}

/// Zero-copy embedding table supporting `F16` and `Q8_0_G32` rows.
#[derive(Clone, Copy)]
pub(crate) enum EmbeddingTable<'a> {
    F16 {
        rows: usize,
        dim: usize,
        bytes: &'a [u8],
    },
    Q8(CanonicalQ8G32View<'a>),
}

impl<'a> EmbeddingTable<'a> {
    pub(crate) fn load(container: &'a QttsContainer, name: &str) -> Result<Self, TtsError> {
        let (entry, bytes) = container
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
            QuantDType::F16 => {
                if rows.checked_mul(dim).and_then(|n| n.checked_mul(2)) != Some(bytes.len()) {
                    return Err(TtsError::InvalidModel(format!(
                        "truncated F16 embedding {name}"
                    )));
                }
                Ok(Self::F16 { rows, dim, bytes })
            }
            QuantDType::Q8_0G32 => Ok(Self::Q8(container.tensor_q8_view(name)?)),
            other => Err(TtsError::InvalidModel(format!(
                "unsupported embedding dtype {other:?} for {name}"
            ))),
        }
    }

    #[inline]
    pub(crate) fn rows(&self) -> usize {
        match self {
            Self::F16 { rows, .. } => *rows,
            Self::Q8(v) => v.n,
        }
    }

    #[inline]
    pub(crate) fn dim(&self) -> usize {
        match self {
            Self::F16 { dim, .. } => *dim,
            Self::Q8(v) => v.k,
        }
    }

    #[inline]
    pub(crate) fn lookup_scaled(&self, idx: usize, scale: f32, dst: &mut [f32]) {
        let id = idx.min(self.rows().saturating_sub(1));
        assert_eq!(dst.len(), self.dim(), "embedding destination length mismatch");
        match *self {
            Self::F16 { dim, bytes, .. } => {
                let start = id * dim * 2;
                let row = &bytes[start..start + dim * 2];
                for (d, &ch) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
                    *d = f16_to_f32(u16::from_le_bytes(ch)) * scale;
                }
            }
            Self::Q8(v) => {
                v.dequantize_row(id, dst);
                for x in dst.iter_mut() {
                    *x *= scale;
                }
            }
        }
    }
}

pub(crate) const SPLITMIX64_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic SplitMix64 PRNG shared across sampling and Gaussian noise generation.
pub(crate) struct SplitMix64 {
    pub(crate) state: u64,
}

impl SplitMix64 {
    #[inline]
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(SPLITMIX64_GAMMA),
        }
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        self.state = self.state.wrapping_add(SPLITMIX64_GAMMA);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub(crate) fn next_uniform_open(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-12, 1.0 - 1e-12)
    }
}

/// Cache-tiled parallel transpose of tap `k` from PyTorch ConvTranspose1d `[c_in, c_out, k_size]`
/// FP16 weights into `[c_out, c_in]` raw `u16` (reads `oc` sequentially inside 32x32 tiles to
/// avoid strided TLB misses and eliminates scalar `f16_to_f32` conversions).
pub(crate) fn extract_trans_conv1d_tap_f16(
    pool: &ClusterThreadPool,
    w_all: &[u16],
    c_in: usize,
    c_out: usize,
    k_size: usize,
    k: usize,
    dst: &mut [u16],
) {
    const TILE: usize = 32;
    if c_in == 0 || c_out == 0 || k_size == 0 {
        return;
    }
    debug_assert!(w_all.len() >= c_in * c_out * k_size);
    debug_assert!(dst.len() >= c_out * c_in);
    let grain = ((c_out / pool.num_threads().max(1)) / TILE * TILE).max(TILE);

    pool.parallel_chunks_mut(
        &mut dst[..c_out * c_in],
        grain * c_in,
        |chunk_idx, dst_chunk| {
            let oc_range_start = chunk_idx * grain;
            let oc_count = dst_chunk.len() / c_in;
            let mut tile_buf = [0u16; TILE * TILE];

            let mut local_oc0 = 0usize;
            while local_oc0 < oc_count {
                let oc0 = oc_range_start + local_oc0;
                let oc_len = (oc_count - local_oc0).min(TILE);
                let mut ic0 = 0usize;
                while ic0 < c_in {
                    let ic_len = (c_in - ic0).min(TILE);
                    for di in 0..ic_len {
                        let row_base = ((ic0 + di) * c_out + oc0) * k_size + k;
                        for do_ in 0..oc_len {
                            tile_buf[do_ * TILE + di] = w_all[row_base + do_ * k_size];
                        }
                    }
                    for do_ in 0..oc_len {
                        let dst_off = (local_oc0 + do_) * c_in + ic0;
                        dst_chunk[dst_off..dst_off + ic_len]
                            .copy_from_slice(&tile_buf[do_ * TILE..do_ * TILE + ic_len]);
                    }
                    ic0 += TILE;
                }
                local_oc0 += TILE;
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_views_reject_dimension_and_byte_overflow() {
        for shape in [
            [usize::MAX, 2, 0, 0],
            [usize::MAX / 2 + 1, 1, 0, 0],
            [4, 4, 0, 0],
        ] {
            let mut view = FloatWeightView {
                dtype: QuantDType::F16,
                bytes: &[0; 8],
                shape,
                ndim: 2,
            };
            assert!(view.as_f16_slice().is_none());
            view.dtype = QuantDType::F32;
            assert!(view.as_f32_slice().is_none());
        }
    }

    #[test]
    fn float_views_slice_only_exact_elements_ignoring_padding() {
        let words = [0x3c00u16, 0x4000u16, 0x4200u16, 0x0000u16];
        let bytes = slice_as_bytes(&words);
        let view = FloatWeightView {
            dtype: QuantDType::F16,
            bytes,
            shape: [3, 0, 0, 0],
            ndim: 1,
        };
        assert_eq!(view.as_f16_slice(), Some(&words[..3]));
        // Misaligned subslice must be rejected cleanly.
        let unaligned = FloatWeightView {
            dtype: QuantDType::F16,
            bytes: &bytes[1..7],
            shape: [3, 0, 0, 0],
            ndim: 1,
        };
        assert!(unaligned.as_f16_slice().is_none());
    }
}
