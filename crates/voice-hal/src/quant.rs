//! Device-independent canonical quantization formats shared by `.qtts` and `voice-hal`.
//!
//! Key architectural invariant:
//! On-disk `.qtts` ALWAYS stores hardware-agnostic canonical tensors:
//! - `Q4_0_G32`: Symmetric 4-bit block quantization (block size = 32), stored in split
//!   `[scales_bf16: N*(K/32)*2B | quants_qsu4_s1s0: N*(K/2)*1B]` layout.
//!   This exact split layout feeds Arm KleidiAI `kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0`
//!   zero-copy during on-device online repack AND works directly on x86_64/Metal/Scalar!
//! - `Q8_0_G32`: Symmetric 8-bit block quantization (block size = 32), stored as
//!   `[scales_bf16: N*(K/32)*2B | quants_i8: N*K*1B]`.
//! - `F16` / `BF16` / `F32`: IEEE 754 standard little-endian row-major storage.

// Validate all dimensions before forming sub-slices or allocating buffers.
// The public infallible constructors retain their signatures and fail closed.
fn payload_offsets(
    n: usize,
    k: usize,
    group: usize,
    divisor: usize,
) -> Option<(usize, usize, usize)> {
    if n == 0 || k == 0 || group == 0 || !group.is_multiple_of(32) || !k.is_multiple_of(group) {
        return None;
    }
    let elements = n.checked_mul(k)?;
    let scales = n.checked_mul(k / group)?.checked_mul(2)?;
    let offset = scales.checked_add(63)? & !63;
    let total = offset.checked_add(elements / divisor)?;
    (total <= isize::MAX as usize).then_some((scales, offset, total))
}

pub const DEFAULT_GROUP_SIZE: usize = 32;

/// Canonical tensor data types supported in `.qtts` containers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum QuantDType {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
    Q8_0G32 = 3,
    Q4_0G32 = 4,
    /// Signed row-major bytes with one FP32 scale per output row.
    Q8Row = 5,
}

impl QuantDType {
    pub fn from_u16(v: u16) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Bf16),
            3 => Some(Self::Q8_0G32),
            4 => Some(Self::Q4_0G32),
            5 => Some(Self::Q8Row),
            _ => None,
        }
    }
}

/// Convert IEEE-754 `f32` to `bf16` (round-to-nearest-even).
#[inline]
pub fn bf16_from_f32(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFFu32 + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Convert `bf16` back to IEEE-754 `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert IEEE-754 `f32` to IEEE-754 `f16` (binary16).
#[inline]
pub fn f16_from_f32(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (mant as u16);
    }
    let rounded = frac + 0x1000;
    if rounded >= 0x0080_0000 {
        return sign | (((new_exp + 1) as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Convert IEEE-754 `f32` to IEEE-754 `f16` (binary16) with round-to-nearest-even for normal
/// and subnormal values, clamping finite overflow (`|v| >= 65520.0`) to max finite `f16`
/// (`±0x7BFF`) so serialized latents remain finite while preserving `±Inf` and quiet `NaN`.
#[inline]
pub fn f16_from_f32_finite(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Clamp finite overflow to max finite f16 instead of ±Inf so latents always stay finite.
        return sign | 0x7BFF;
    }
    if unbiased < -14 {
        // Subnormal or underflow to signed zero (round-to-nearest-even).
        // Smallest f16 subnormal is 2^-24; halfway is 2^-25 (unbiased = -25, shift = 11).
        let shift = (-14 - unbiased) as u32;
        if shift > 11 {
            return sign;
        }
        let total_shift = shift + 13; // 14..=24
        let mant = 0x0080_0000u32 | frac;
        let mut half = mant >> total_shift;
        let rem = mant & ((1u32 << total_shift) - 1);
        let halfway = 1u32 << (total_shift - 1);
        if rem > halfway || (rem == halfway && (half & 1) != 0) {
            half += 1;
        }
        return sign | (half as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_frac = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    let mut mag = h_exp | h_frac;
    if rem > 0x1000 || (rem == 0x1000 && (mag & 1) != 0) {
        mag = mag.wrapping_add(1);
    }
    if mag >= 0x7C00 {
        // Finite f32 in [65520.0, 65536.0) must clamp to max finite f16, never ±Inf.
        mag = 0x7BFF;
    }
    sign | mag
}

/// Convert IEEE-754 `f16` (binary16) back to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Canonical device-independent `Q4_0_G32` matrix in `N x K` row-major orientation.
#[derive(Debug, Clone)]
pub struct CanonicalQ4G32 {
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
    /// `[N, K / group_size]` BF16 block scales.
    pub scales_bf16: Vec<u16>,
    /// `[N, K / 2]` unsigned nibbles (`q_s4 + 8`, low nibble = k+0, high nibble = k+1).
    pub quants_qsu4: Vec<u8>,
}

impl CanonicalQ4G32 {
    /// Byte layout inside a `.qtts` tensor payload:
    /// `[scales_bf16 (aligned to 64B) | quants_qsu4]`.
    pub fn serialized_offsets(n: usize, k: usize, group_size: usize) -> (usize, usize, usize) {
        payload_offsets(n, k, group_size, 2).expect("invalid quantized matrix dimensions")
    }

    /// Borrow split `(scales_bf16_bytes, quants_qsu4_bytes)` directly from a `.qtts` payload slice.
    pub fn split_payload(
        payload: &[u8],
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Option<(&[u8], &[u8])> {
        let (scales_bytes, quants_offset, total) = payload_offsets(n, k, group_size, 2)?;
        if payload.len() < total {
            return None;
        }
        let scales = &payload[..scales_bytes];
        let quants = &payload[quants_offset..total];
        Some((scales, quants))
    }

    /// Quantize an `[N, K]` `f32` matrix into canonical `Q4_0_G32` (KleidiAI `qsu4c32s1s0` + `bf16` scales).
    pub fn quantize_from_f32(data: &[f32], n: usize, k: usize, group_size: usize) -> Self {
        let (scale_bytes, offset, total) = Self::serialized_offsets(n, k, group_size);
        assert_eq!(Some(data.len()), n.checked_mul(k));
        assert!(group_size >= 32 && group_size.is_multiple_of(32));
        assert_eq!(k % group_size, 0);

        let blocks_per_row = k / group_size;
        let mut scales_bf16 = vec![0u16; scale_bytes / 2];
        let mut quants_qsu4 = vec![0u8; total - offset];

        for row in 0..n {
            let src_row = &data[row * k..(row + 1) * k];
            let dst_q_row = &mut quants_qsu4[row * (k / 2)..(row + 1) * (k / 2)];
            for b in 0..blocks_per_row {
                let block = &src_row[b * group_size..(b + 1) * group_size];
                let mut amax = 0.0f32;
                let mut max_signed = 0.0f32;
                for &v in block {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                        max_signed = v;
                    }
                }
                // Match KleidiAI/GGML symmetric convention: scale = max_signed / -8.0
                let scale = max_signed / -8.0;
                let scale_bf16 = bf16_from_f32(scale);
                let scale_eff = bf16_to_f32(scale_bf16);
                let inv_scale = if scale_eff != 0.0 {
                    1.0 / scale_eff
                } else {
                    0.0
                };
                scales_bf16[row * blocks_per_row + b] = scale_bf16;

                let q_base = b * (group_size / 2);
                for i in (0..group_size).step_by(2) {
                    let q0 = (block[i] * inv_scale).round().clamp(-8.0, 7.0) as i32;
                    let q1 = (block[i + 1] * inv_scale).round().clamp(-8.0, 7.0) as i32;
                    let u0 = (q0 + 8) as u8;
                    let u1 = (q1 + 8) as u8;
                    dst_q_row[q_base + (i >> 1)] = u0 | (u1 << 4);
                }
            }
        }

        Self {
            n,
            k,
            group_size,
            scales_bf16,
            quants_qsu4,
        }
    }

    /// Serialize into canonical `.qtts` payload bytes (`[scales_bf16 | pad64 | quants_qsu4]`).
    pub fn to_payload_bytes(&self) -> Vec<u8> {
        let (scales, quants_offset, total) =
            Self::serialized_offsets(self.n, self.k, self.group_size);
        assert_eq!(self.scales_bf16.len(), scales / 2);
        let mut out = vec![0u8; total];
        for (idx, &sc) in self.scales_bf16.iter().enumerate() {
            let le = sc.to_le_bytes();
            out[idx * 2] = le[0];
            out[idx * 2 + 1] = le[1];
        }
        out[quants_offset..total].copy_from_slice(&self.quants_qsu4);
        out
    }

    /// Dequantize back to `[N, K]` `f32` (for numerical verification).
    pub fn dequantize_to_f32(&self) -> Vec<f32> {
        let (scales, offset, total) = Self::serialized_offsets(self.n, self.k, self.group_size);
        assert_eq!(self.scales_bf16.len(), scales / 2);
        assert_eq!(self.quants_qsu4.len(), total - offset);
        let blocks_per_row = self.k / self.group_size;
        let mut out = vec![0.0f32; self.n.checked_mul(self.k).unwrap()];
        for row in 0..self.n {
            let q_row = &self.quants_qsu4[row * (self.k / 2)..(row + 1) * (self.k / 2)];
            let dst_row = &mut out[row * self.k..(row + 1) * self.k];
            for b in 0..blocks_per_row {
                let scale = bf16_to_f32(self.scales_bf16[row * blocks_per_row + b]);
                let q_base = b * (self.group_size / 2);
                let d_base = b * self.group_size;
                for i in (0..self.group_size).step_by(2) {
                    let byte = q_row[q_base + (i >> 1)];
                    let w0 = (byte & 0x0F) as i32 - 8;
                    let w1 = (byte >> 4) as i32 - 8;
                    dst_row[d_base + i] = w0 as f32 * scale;
                    dst_row[d_base + i + 1] = w1 as f32 * scale;
                }
            }
        }
        out
    }
}

/// Canonical device-independent `Q8_0_G32` matrix in `N x K` row-major orientation
/// (used for Code Predictor's 15 `lm_head`s and sensitive projections).
#[derive(Debug, Clone)]
pub struct CanonicalQ8G32 {
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
    pub scales_bf16: Vec<u16>,
    pub quants_i8: Vec<i8>,
}

/// Borrowed zero-copy view over a canonical `Q8_0_G32` matrix inside an `mmap`'d `.qtts` file
/// or owned `CanonicalQ8G32`.
#[derive(Debug, Clone, Copy)]
pub struct CanonicalQ8G32View<'a> {
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
    pub scales_bf16: &'a [u16],
    pub quants_i8: &'a [i8],
}

impl<'a> CanonicalQ8G32View<'a> {
    /// Zero-copy borrow from a 64-byte aligned `.qtts` `Q8_0_G32` payload slice
    /// (`[scales_bf16 | pad64 | quants_i8]`).
    pub fn from_payload(payload: &'a [u8], n: usize, k: usize, group_size: usize) -> Option<Self> {
        if group_size == 0 || !k.is_multiple_of(group_size) {
            return None;
        }
        let (scales_bytes, quants_offset, total) = payload_offsets(n, k, group_size, 1)?;
        if payload.len() < total {
            return None;
        }
        // `.qtts` tensor payloads are 64-byte aligned; verify u16 alignment on little-endian hosts.
        if !(payload.as_ptr() as usize).is_multiple_of(std::mem::align_of::<u16>()) {
            return None;
        }
        #[cfg(target_endian = "little")]
        let scales_bf16 =
            unsafe { std::slice::from_raw_parts(payload.as_ptr() as *const u16, scales_bytes / 2) };
        #[cfg(not(target_endian = "little"))]
        {
            return None;
        }
        let quants_i8 = unsafe {
            std::slice::from_raw_parts(
                payload.as_ptr().add(quants_offset) as *const i8,
                total - quants_offset,
            )
        };
        Some(Self {
            n,
            k,
            group_size,
            scales_bf16,
            quants_i8,
        })
    }

    /// Zero-copy dequantization of a single row `row in 0..n` into `dst[0..k]` (embedding lookup).
    #[inline]
    pub fn dequantize_row(&self, row: usize, dst: &mut [f32]) {
        assert!(row < self.n);
        let (scales, offset, total) =
            CanonicalQ8G32::serialized_offsets(self.n, self.k, self.group_size);
        assert!(self.scales_bf16.len() >= scales / 2 && self.quants_i8.len() >= total - offset);
        assert_eq!(dst.len(), self.k);
        let blocks_per_row = self.k / self.group_size;
        let sc_row = &self.scales_bf16[row * blocks_per_row..(row + 1) * blocks_per_row];
        let q_row = &self.quants_i8[row * self.k..(row + 1) * self.k];
        for (b, &sc) in sc_row.iter().enumerate() {
            let scale = bf16_to_f32(sc);
            let base = b * self.group_size;
            for i in 0..self.group_size {
                dst[base + i] = q_row[base + i] as f32 * scale;
            }
        }
    }

    /// Zero-copy dequantization of a single row `row in 0..n`, adding directly into `dst[0..k]`.
    #[inline]
    pub fn add_dequantized_row(&self, row: usize, dst: &mut [f32]) {
        assert!(row < self.n);
        let (scales, offset, total) =
            CanonicalQ8G32::serialized_offsets(self.n, self.k, self.group_size);
        assert!(self.scales_bf16.len() >= scales / 2 && self.quants_i8.len() >= total - offset);
        assert_eq!(dst.len(), self.k);
        let blocks_per_row = self.k / self.group_size;
        let sc_row = &self.scales_bf16[row * blocks_per_row..(row + 1) * blocks_per_row];
        let q_row = &self.quants_i8[row * self.k..(row + 1) * self.k];
        for (b, &sc) in sc_row.iter().enumerate() {
            let scale = bf16_to_f32(sc);
            let base = b * self.group_size;
            for i in 0..self.group_size {
                dst[base + i] += q_row[base + i] as f32 * scale;
            }
        }
    }
}

impl CanonicalQ8G32 {
    pub fn as_view(&self) -> CanonicalQ8G32View<'_> {
        CanonicalQ8G32View {
            n: self.n,
            k: self.k,
            group_size: self.group_size,
            scales_bf16: &self.scales_bf16,
            quants_i8: &self.quants_i8,
        }
    }

    pub fn serialized_offsets(n: usize, k: usize, group_size: usize) -> (usize, usize, usize) {
        payload_offsets(n, k, group_size, 1).expect("invalid quantized matrix dimensions")
    }

    pub fn quantize_from_f32(data: &[f32], n: usize, k: usize, group_size: usize) -> Self {
        let (scale_bytes, offset, total) = Self::serialized_offsets(n, k, group_size);
        assert_eq!(Some(data.len()), n.checked_mul(k));
        assert!(group_size >= 32 && group_size.is_multiple_of(32));
        assert_eq!(k % group_size, 0);

        let blocks_per_row = k / group_size;
        let mut scales_bf16 = vec![0u16; scale_bytes / 2];
        let mut quants_i8 = vec![0i8; total - offset];

        for row in 0..n {
            let src = &data[row * k..(row + 1) * k];
            let dst = &mut quants_i8[row * k..(row + 1) * k];
            for b in 0..blocks_per_row {
                let block = &src[b * group_size..(b + 1) * group_size];
                let amax = block.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale = amax / 127.0;
                let sc_bf16 = bf16_from_f32(scale);
                let sc_eff = bf16_to_f32(sc_bf16);
                let inv = if sc_eff != 0.0 { 1.0 / sc_eff } else { 0.0 };
                scales_bf16[row * blocks_per_row + b] = sc_bf16;
                for i in 0..group_size {
                    dst[b * group_size + i] = (block[i] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }

        Self {
            n,
            k,
            group_size,
            scales_bf16,
            quants_i8,
        }
    }

    pub fn to_payload_bytes(&self) -> Vec<u8> {
        let (scales, quants_offset, total) =
            Self::serialized_offsets(self.n, self.k, self.group_size);
        assert_eq!(self.scales_bf16.len(), scales / 2);
        let mut out = vec![0u8; total];
        for (idx, &sc) in self.scales_bf16.iter().enumerate() {
            let le = sc.to_le_bytes();
            out[idx * 2] = le[0];
            out[idx * 2 + 1] = le[1];
        }
        let q_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.quants_i8.as_ptr() as *const u8, self.quants_i8.len())
        };
        out[quants_offset..total].copy_from_slice(q_bytes);
        out
    }

    pub fn dequantize_to_f32(&self) -> Vec<f32> {
        let (scales, offset, total) = Self::serialized_offsets(self.n, self.k, self.group_size);
        assert_eq!(self.scales_bf16.len(), scales / 2);
        assert_eq!(self.quants_i8.len(), total - offset);
        let blocks_per_row = self.k / self.group_size;
        let mut out = vec![0.0f32; self.n.checked_mul(self.k).unwrap()];
        for row in 0..self.n {
            for b in 0..blocks_per_row {
                let scale = bf16_to_f32(self.scales_bf16[row * blocks_per_row + b]);
                let base = row * self.k + b * self.group_size;
                for i in 0..self.group_size {
                    out[base + i] = self.quants_i8[base + i] as f32 * scale;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_g32_roundtrip_accuracy_and_payload_split() {
        let n = 16;
        let k = 64;
        let mut data = vec![0.0f32; n * k];
        for (i, v) in data.iter_mut().enumerate() {
            *v = ((i as f32 * 0.137).sin()) * 0.8;
        }
        let q4 = CanonicalQ4G32::quantize_from_f32(&data, n, k, 32);
        let payload = q4.to_payload_bytes();
        let (sc_bytes, q_bytes) = CanonicalQ4G32::split_payload(&payload, n, k, 32).unwrap();
        assert_eq!(sc_bytes.len(), n * 2 * 2);
        assert_eq!(q_bytes.len(), n * (k / 2));

        let deq = q4.dequantize_to_f32();
        let max_err = data
            .iter()
            .zip(deq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // Theoretical max error for 4-bit symmetric [-8, 7] with |x| <= 0.8 is ~0.8/8 = 0.10 (+ BF16 ULP)
        assert!(max_err < 0.11, "Q4_0_G32 max_err too high: {max_err}");
    }

    #[test]
    fn q8_0_g32_roundtrip_high_precision() {
        let n = 8;
        let k = 64;
        let data: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.21).cos()).collect();
        let q8 = CanonicalQ8G32::quantize_from_f32(&data, n, k, 32);
        let deq = q8.dequantize_to_f32();
        let max_err = data
            .iter()
            .zip(deq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.015, "Q8_0_G32 max_err too high: {max_err}");
    }

    #[test]
    fn malformed_quantized_payloads_are_rejected_before_slicing() {
        for (n, k, g) in [
            (0, 32, 32),
            (1, 0, 32),
            (1, 32, 0),
            (1, 33, 32),
            (usize::MAX / 32 + 1, 32, 32),
            (usize::MAX / 32, 32, 32),
            (1, usize::MAX - 31, 32),
        ] {
            assert!(CanonicalQ4G32::split_payload(&[0; 128], n, k, g).is_none());
            assert!(CanonicalQ8G32View::from_payload(&[0; 128], n, k, g).is_none());
        }
    }

    #[test]
    fn f16_from_f32_finite_clamps_overflow_and_rounds_to_even() {
        // Signed zeros preserved
        assert_eq!(f16_from_f32_finite(0.0), 0x0000);
        assert_eq!(f16_from_f32_finite(-0.0), 0x8000);

        // Non-finite inputs preserve ±Inf and quiet NaN
        assert_eq!(f16_from_f32_finite(f32::INFINITY), 0x7C00);
        assert_eq!(f16_from_f32_finite(f32::NEG_INFINITY), 0xFC00);
        let nan_bits = f16_from_f32_finite(f32::NAN);
        assert_eq!(nan_bits & 0x7FFF, 0x7E00);
        assert!(f16_to_f32(nan_bits).is_nan());

        // Finite overflow [65520.0, 1e5] clamps to max finite ±0x7BFF (65504.0), never ±Inf
        for pos in [65520.0f32, 65535.0, 65536.0, 1e5, f32::MAX] {
            assert_eq!(f16_from_f32_finite(pos), 0x7BFF, "pos={pos}");
            assert!(f16_to_f32(f16_from_f32_finite(pos)).is_finite());
            assert_eq!(f16_from_f32_finite(-pos), 0xFBFF, "neg=-{pos}");
            assert!(f16_to_f32(f16_from_f32_finite(-pos)).is_finite());
        }
        assert_eq!(f16_from_f32_finite(65504.0), 0x7BFF);

        // Normal round-to-nearest-even ties (ULP at [1.0, 2.0) is 2^-10, halfway is 2^-11)
        let half_ulp = 2.0f32.powi(-11);
        // 1.0 (0x3C00, even) + 0.5 ULP -> stays 0x3C00
        assert_eq!(f16_from_f32_finite(1.0 + half_ulp), 0x3C00);
        // 1.0 + 1 ULP (0x3C01, odd) + 0.5 ULP -> rounds up to 0x3C02
        assert_eq!(f16_from_f32_finite(1.0 + 3.0 * half_ulp), 0x3C02);
        // 1.0 + 2 ULP (0x3C02, even) + 0.5 ULP -> stays 0x3C02
        assert_eq!(f16_from_f32_finite(1.0 + 5.0 * half_ulp), 0x3C02);

        // Subnormal round-to-nearest-even and underflow
        let min_sub = 2.0f32.powi(-24); // 0x0001
        // Exact halfway between 0 (even) and 1 (odd) -> 0
        assert_eq!(f16_from_f32_finite(0.5 * min_sub), 0x0000);
        assert_eq!(f16_from_f32_finite(-0.5 * min_sub), 0x8000);
        // Slightly above halfway -> 0x0001
        assert_eq!(f16_from_f32_finite(0.5 * min_sub * 1.0001), 0x0001);
        assert_eq!(f16_from_f32_finite(-0.5 * min_sub * 1.0001), 0x8001);
        // Exact 1.5 * min_sub (odd=1 -> rounds to even=2)
        assert_eq!(f16_from_f32_finite(1.5 * min_sub), 0x0002);
        // Exact 2.5 * min_sub (even=2 -> stays 2)
        assert_eq!(f16_from_f32_finite(2.5 * min_sub), 0x0002);
        // Exact 3.5 * min_sub (odd=3 -> rounds to even=4)
        assert_eq!(f16_from_f32_finite(3.5 * min_sub), 0x0004);
        // Max subnormal rounding up into min normal (0x03FF + 0.5 ULP -> 0x0400 = 2^-14)
        assert_eq!(f16_from_f32_finite(1023.5 * min_sub), 0x0400);
        // Deep underflow preserves sign
        assert_eq!(f16_from_f32_finite(2.0f32.powi(-30)), 0x0000);
        assert_eq!(f16_from_f32_finite(-2.0f32.powi(-30)), 0x8000);
        assert_eq!(f16_from_f32_finite(f32::MIN_POSITIVE), 0x0000);
        assert_eq!(f16_from_f32_finite(-f32::MIN_POSITIVE), 0x8000);
    }
}
