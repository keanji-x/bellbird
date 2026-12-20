//! Zero-copy borrowed tensor/weight views and sealed plain-old-data (`Pod`) slice helpers.

use voice_contract::TtsError;
use voice_hal::quant::{bf16_to_f32, f16_to_f32, QuantDType};

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for i8 {}
    impl Sealed for u16 {}
    impl Sealed for f32 {}
}

/// Primitive numeric types whose every bit pattern is valid and which contain no padding.
pub trait Pod: sealed::Sealed + Copy {}
impl Pod for u8 {}
impl Pod for i8 {}
impl Pod for u16 {}
impl Pod for f32 {}

/// Zero-copy view of `bytes` as `&[T]`, rejecting any misalignment or partial trailing bytes.
#[inline]
pub fn bytes_as_slice<T: Pod>(bytes: &[u8]) -> Option<&[T]> {
    // SAFETY: `T: Pod` is sealed to `u8`/`i8`/`u16`/`f32`, where every bit pattern is valid
    // with no padding; checking empty `head`/`tail` guarantees alignment and exact byte length.
    let (head, data, tail) = unsafe { bytes.align_to::<T>() };
    (head.is_empty() && tail.is_empty()).then_some(data)
}

/// Zero-copy byte view of an initialized `&[T]` slice (`T: Pod`).
#[cfg(test)]
#[inline]
pub(crate) fn slice_as_bytes<T: Pod>(slice: &[T]) -> &[u8] {
    // SAFETY: `T: Pod` has no padding bytes and `u8` has alignment 1, so `align_to::<u8>()`
    // always places all bytes in the middle slice.
    let (head, bytes, tail) = unsafe { slice.align_to::<u8>() };
    debug_assert!(head.is_empty() && tail.is_empty());
    bytes
}

/// Zero-copy borrowed float weight slice (`F16` / `F32` / `Bf16`) independent of any container.
#[derive(Clone, Copy, Debug)]
pub struct FloatWeightView<'a> {
    pub dtype: QuantDType,
    pub bytes: &'a [u8],
    pub shape: [usize; 4],
    pub ndim: usize,
}

impl<'a> FloatWeightView<'a> {
    /// Construct and validate a float weight view from raw metadata and borrowed payload bytes.
    pub fn from_raw(
        name: &str,
        dtype: QuantDType,
        bytes: &'a [u8],
        shape: [usize; 4],
        ndim: usize,
    ) -> Result<Self, TtsError> {
        match dtype {
            QuantDType::F16 | QuantDType::F32 | QuantDType::Bf16 => {}
            other => {
                return Err(TtsError::InvalidModel(format!(
                    "tensor {name} expected F16/F32/BF16, got {other:?}"
                )));
            }
        }
        let view = Self {
            dtype,
            bytes,
            shape,
            ndim,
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
    pub fn num_elems(&self) -> usize {
        self.shape[..self.ndim.min(4)].iter().product()
    }

    #[inline]
    pub fn get_f32(&self, idx: usize) -> f32 {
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
            other => panic!("unsupported FloatWeightView dtype: {other:?}"),
        }
    }

    /// Decode a contiguous range `[start .. start + dst.len()]` into `dst`.
    pub fn decode_range(&self, start: usize, dst: &mut [f32]) {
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
            other => panic!("unsupported FloatWeightView dtype: {other:?}"),
        }
    }

    /// Zero-copy view as IEEE-754 `u16` FP16 slice when `dtype == F16` and 2-byte aligned.
    #[inline]
    pub fn as_f16_slice(&self) -> Option<&'a [u16]> {
        if self.dtype != QuantDType::F16 {
            return None;
        }
        let n = self.checked_elements(2)?;
        let data = bytes_as_slice::<u16>(self.bytes.get(..n.checked_mul(2)?)?)?;
        (data.len() == n).then_some(data)
    }

    /// Zero-copy view as `f32` slice when `dtype == F32` and 4-byte aligned.
    #[inline]
    pub fn as_f32_slice(&self) -> Option<&'a [f32]> {
        if self.dtype != QuantDType::F32 {
            return None;
        }
        let n = self.checked_elements(4)?;
        let data = bytes_as_slice::<f32>(self.bytes.get(..n.checked_mul(4)?)?)?;
        (data.len() == n).then_some(data)
    }
}
