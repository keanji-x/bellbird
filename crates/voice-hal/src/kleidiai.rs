//! Safe Rust bridge over the compiled Arm KleidiAI v1.34.0 C/ASM static library
//! (`DotProd`, `i8mm`, `SME2`) and portable x86_64/Scalar fallback.

use std::ffi::c_void;

use crate::arena::StaticArena;
use crate::quant::{CanonicalQ4G32, DEFAULT_GROUP_SIZE};
use crate::thread_pool::ClusterThreadPool;
use crate::topology::{runtime_features, IsaTier};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KaiLayoutInfo {
    pub packed_bytes: usize,
    pub nr: usize,
    pub kr: usize,
    pub sr: usize,
    pub n_step: usize,
    pub rhs_packed_stride: usize,
}

extern "C" {
    fn voice_kai_has_arm_kernels() -> u32;
    fn voice_kai_layout_info(
        isa_tag: u32,
        n: usize,
        k: usize,
        bl: usize,
        out_info: *mut KaiLayoutInfo,
    ) -> i32;
    fn voice_kai_repack_q4_g32(
        isa_tag: u32,
        n: usize,
        k: usize,
        bl: usize,
        rhs_qsu4_nxk: *const u8,
        scales_bf16: *const u16,
        bias_opt: *const f32,
        rhs_packed_out: *mut c_void,
        rhs_packed_capacity: usize,
    ) -> i32;
    fn voice_kai_lhs_packed_size(isa_tag: u32, m: usize, k: usize) -> usize;
    fn voice_kai_pack_lhs_f32(
        isa_tag: u32,
        m: usize,
        k: usize,
        lhs_f32: *const f32,
        lhs_packed_out: *mut c_void,
        lhs_packed_capacity: usize,
    ) -> i32;
    fn voice_kai_validate_portable_q4(
        n: usize,
        k: usize,
        bl: usize,
        rhs: *const c_void,
        bytes: usize,
        bias: i32,
    ) -> i32;
    fn voice_kai_matmul_q4_g32_slice(
        isa_tag: u32,
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        bl: usize,
        lhs_packed: *const c_void,
        rhs_packed: *const c_void,
        lhs_bytes: usize,
        rhs_bytes: usize,
        nr: usize,
        dst_f32: *mut f32,
        dst_stride_elems: usize,
    ) -> i32;
    pub(crate) fn voice_kai_quantize_lhs_q8_g32(
        m: usize,
        k: usize,
        bl: usize,
        lhs_f32: *const f32,
        lhs_q8_out: *mut i8,
        lhs_scales_out: *mut f32,
    ) -> i32;
    pub(crate) fn voice_kai_matmul_q8_g32_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        bl: usize,
        lhs_q8: *const i8,
        lhs_scales: *const f32,
        rhs_q8_nxk: *const i8,
        rhs_scales_bf16: *const u16,
        dst_f32: *mut f32,
        dst_stride_elems: usize,
    ) -> i32;
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn voice_kai_matmul_q8_g32_dotprod_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        bl: usize,
        lhs_q8: *const i8,
        lhs_scales: *const f32,
        rhs_q8_nxk: *const i8,
        rhs_scales_bf16: *const u16,
        dst_f32: *mut f32,
        dst_stride_elems: usize,
    ) -> i32;
    pub(crate) fn voice_kai_matmul_q8_g32_i8mm_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        bl: usize,
        lhs_q8: *const i8,
        lhs_scales: *const f32,
        rhs_q8_nxk: *const i8,
        rhs_scales_bf16: *const u16,
        dst_f32: *mut f32,
        dst_stride_elems: usize,
    ) -> i32;
    pub(crate) fn voice_kai_sgemm_nt_f32_f32_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        a: *const f32,
        a_stride: usize,
        b: *const f32,
        b_stride: usize,
        c: *mut f32,
        c_stride: usize,
        beta: f32,
    ) -> i32;
    pub(crate) fn voice_kai_sgemm_nt_f32_f32_bias_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        a: *const f32,
        a_stride: usize,
        b: *const f32,
        b_stride: usize,
        bias_opt: *const f32,
        c: *mut f32,
        c_stride: usize,
        beta: f32,
    ) -> i32;
    pub(crate) fn voice_kai_sgemm_nt_f32_f16_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        a: *const f32,
        a_stride: usize,
        b_f16: *const u16,
        b_stride: usize,
        c: *mut f32,
        c_stride: usize,
        beta: f32,
    ) -> i32;
    pub(crate) fn voice_kai_sgemm_nt_f32_f16_bias_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        a: *const f32,
        a_stride: usize,
        b_f16: *const u16,
        b_stride: usize,
        bias_opt: *const f32,
        c: *mut f32,
        c_stride: usize,
        beta: f32,
    ) -> i32;
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn voice_kai_sgemm_nt_f32_f16_native_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        a: *const f32,
        a_stride: usize,
        b_f16: *const u16,
        b_stride: usize,
        bias_opt: *const f32,
        c: *mut f32,
        c_stride: usize,
        beta: f32,
    ) -> i32;
    pub(crate) fn voice_kai_snake_beta_f32(
        src: *const f32,
        dst: *mut f32,
        frames: usize,
        channels: usize,
        alpha_exp: *const f32,
        inv_beta: *const f32,
    ) -> i32;
    pub(crate) fn voice_kai_quantize_rows_i8(
        m: usize,
        k: usize,
        a_f32: *const f32,
        a_q8_out: *mut i8,
        a_scales_out: *mut f32,
    ) -> i32;
    pub(crate) fn voice_kai_pack_b_w8_smmla(
        n: usize,
        k: usize,
        b_nxk: *const i8,
        b_packed_out: *mut i8,
    ) -> i32;
    pub(crate) fn voice_kai_sgemm_nt_w8a8_portable_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        a_q8: *const i8,
        a_scales: *const f32,
        b_packed: *const i8,
        b_scales: *const f32,
        bias_opt: *const f32,
        c: *mut f32,
        c_stride: usize,
        beta: f32,
    ) -> i32;
    pub(crate) fn voice_kai_sgemm_nt_w8a8_i8mm_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        a_q8: *const i8,
        a_scales: *const f32,
        b_packed: *const i8,
        b_scales: *const f32,
        bias_opt: *const f32,
        c: *mut f32,
        c_stride: usize,
        beta: f32,
    ) -> i32;
}

/// Returns `true` if this binary links real Arm KleidiAI AArch64 C/ASM microkernels.
pub fn has_arm_kleidiai_kernels() -> bool {
    unsafe { voice_kai_has_arm_kernels() != 0 }
}

/// Query exact repacked RHS tile parameters and byte size for `(isa, n, k, bl)`.
pub fn query_q4_layout(
    isa: IsaTier,
    n: usize,
    k: usize,
    bl: usize,
) -> Result<KaiLayoutInfo, String> {
    // Bound both row rounding (SME VL <= 256 bytes) and per-row metadata.
    if n == 0
        || k == 0
        || bl == 0
        || !bl.is_multiple_of(32)
        || !k.is_multiple_of(bl)
        || n.checked_add(256)
            .and_then(|rows| rows.checked_mul(k.checked_add(256)?))
            .is_none_or(|size| size > isize::MAX as usize)
    {
        return Err("invalid Q4 shape or group size".into());
    }
    let mut info = KaiLayoutInfo::default();
    let rc = unsafe { voice_kai_layout_info(runtime_features().q4_tag(isa), n, k, bl, &mut info) };
    if rc != 0 {
        return Err(format!(
            "voice_kai_layout_info failed (rc={rc}, n={n}, k={k}, bl={bl})"
        ));
    }
    Ok(info)
}

fn validate_q4_data(
    isa: IsaTier,
    n: usize,
    k: usize,
    bl: usize,
    layout: KaiLayoutInfo,
    data: &[u8],
    expected_bias: Option<bool>,
) -> Result<(), String> {
    if data.len() != layout.packed_bytes || !(data.as_ptr() as usize).is_multiple_of(8) {
        return Err("invalid Q4 data capacity or alignment".into());
    }
    if runtime_features().q4_tag(isa) == 0 {
        let rc = unsafe {
            voice_kai_validate_portable_q4(
                n,
                k,
                bl,
                data.as_ptr().cast(),
                data.len(),
                expected_bias.map_or(-1, i32::from),
            )
        };
        if rc != 0 {
            return Err(format!("invalid portable Q4 header (rc={rc})"));
        }
    }
    Ok(())
}

/// Repack canonical `Q4_0_G32` (`qsu4c32s1s0` nibbles + `bf16` scales) into `dst_buf`.
#[allow(clippy::too_many_arguments)]
pub fn repack_q4_g32_into(
    isa: IsaTier,
    n: usize,
    k: usize,
    bl: usize,
    rhs_qsu4_nxk: &[u8],
    scales_bf16: &[u16],
    bias_opt: Option<&[f32]>,
    dst_buf: &mut [u8],
) -> Result<KaiLayoutInfo, String> {
    let info = query_q4_layout(isa, n, k, bl)?;
    if rhs_qsu4_nxk.len() < n * (k / 2) {
        return Err("rhs_qsu4_nxk buffer too small".into());
    }
    if scales_bf16.len() < n * (k / bl) {
        return Err("scales_bf16 buffer too small".into());
    }
    if !(dst_buf.as_ptr() as usize).is_multiple_of(8) {
        return Err("misaligned Q4 output".into());
    }
    if dst_buf.len() < info.packed_bytes {
        return Err(format!(
            "dst_buf too small: {} < {}",
            dst_buf.len(),
            info.packed_bytes
        ));
    }
    let bias_ptr = match bias_opt {
        Some(b) => {
            if b.len() != n {
                return Err("bias length mismatch".into());
            }
            b.as_ptr()
        }
        None => std::ptr::null(),
    };
    let rc = unsafe {
        voice_kai_repack_q4_g32(
            runtime_features().q4_tag(isa),
            n,
            k,
            bl,
            rhs_qsu4_nxk.as_ptr(),
            scales_bf16.as_ptr(),
            bias_ptr,
            dst_buf.as_mut_ptr() as *mut c_void,
            dst_buf.len(),
        )
    };
    if rc != 0 {
        return Err(format!("voice_kai_repack_q4_g32 failed (rc={rc})"));
    }
    Ok(info)
}

/// 8-byte aligned owned byte buffer (`align_of::<u64>() == 8` on allocation and `Clone`).
#[derive(Debug, Clone)]
struct AlignedBytes8 {
    words: Vec<u64>,
    byte_len: usize,
}

impl AlignedBytes8 {
    fn zeroed(byte_len: usize) -> Self {
        Self {
            words: vec![0u64; byte_len.div_ceil(std::mem::size_of::<u64>())],
            byte_len,
        }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        // Safety: `self.words` is initialized `u64` storage covering at least `self.byte_len`
        // bytes and aligned to 8 bytes.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.byte_len) }
    }

    #[inline]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        // Safety: `self.words` is uniquely borrowed initialized `u64` storage covering at least
        // `self.byte_len` bytes and aligned to 8 bytes.
        unsafe {
            std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<u8>(), self.byte_len)
        }
    }
}

/// Owned repacked `Q4_0_G32` weight matrix ready for `KleidiCpuBackend` execution.
///
/// Fields are private and `data` is 8-byte aligned so layout, alignment, and portable-header
/// invariants hold by construction across moves and clones.
#[derive(Debug, Clone)]
pub struct RepackedQ4Matrix {
    isa: IsaTier,
    n: usize,
    k: usize,
    bl: usize,
    layout: KaiLayoutInfo,
    data: AlignedBytes8,
}

/// Borrowed view over a validated repacked `Q4_0_G32` matrix (e.g. inside an `mmap`'d `.repack`).
///
/// Fields are private so callers cannot construct or mutate an invalid layout or buffer slice.
#[derive(Debug, Clone, Copy)]
pub struct RepackedQ4View<'a> {
    isa: IsaTier,
    n: usize,
    k: usize,
    bl: usize,
    layout: KaiLayoutInfo,
    data: &'a [u8],
}

impl<'a> RepackedQ4View<'a> {
    /// Construct a validated view by checking both layout metadata and packed buffer contents.
    pub fn try_new(
        isa: IsaTier,
        n: usize,
        k: usize,
        bl: usize,
        layout: KaiLayoutInfo,
        data: &'a [u8],
        expected_bias: Option<bool>,
    ) -> Result<Self, String> {
        let expected = query_q4_layout(isa, n, k, bl)?;
        if layout != expected {
            return Err("incompatible Q4 layout".into());
        }
        Self::try_from_layout(isa, n, k, bl, layout, data, expected_bias)
    }

    /// Construct a view using a `layout` already obtained from [`query_q4_layout`].
    pub(crate) fn try_from_layout(
        isa: IsaTier,
        n: usize,
        k: usize,
        bl: usize,
        layout: KaiLayoutInfo,
        data: &'a [u8],
        expected_bias: Option<bool>,
    ) -> Result<Self, String> {
        validate_q4_data(isa, n, k, bl, layout, data, expected_bias)?;
        Ok(Self {
            isa,
            n,
            k,
            bl,
            layout,
            data,
        })
    }

    /// Wrap parts already validated against the same immutable backing storage (e.g. `RepackCache`).
    pub(crate) fn from_validated_parts(
        isa: IsaTier,
        n: usize,
        k: usize,
        bl: usize,
        layout: KaiLayoutInfo,
        data: &'a [u8],
    ) -> Self {
        debug_assert_eq!(data.len(), layout.packed_bytes);
        debug_assert!((data.as_ptr() as usize).is_multiple_of(8));
        Self {
            isa,
            n,
            k,
            bl,
            layout,
            data,
        }
    }

    #[inline]
    pub fn isa(&self) -> IsaTier {
        self.isa
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn k(&self) -> usize {
        self.k
    }

    #[inline]
    pub fn bl(&self) -> usize {
        self.bl
    }

    #[inline]
    pub fn layout(&self) -> KaiLayoutInfo {
        self.layout
    }

    #[inline]
    pub fn data(&self) -> &'a [u8] {
        self.data
    }
}

impl RepackedQ4Matrix {
    pub fn isa(&self) -> IsaTier {
        self.isa
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn bl(&self) -> usize {
        self.bl
    }

    pub fn layout(&self) -> KaiLayoutInfo {
        self.layout
    }

    pub fn data(&self) -> &[u8] {
        self.data.as_bytes()
    }
    pub fn from_canonical(
        isa: IsaTier,
        canonical: &CanonicalQ4G32,
        bias_opt: Option<&[f32]>,
    ) -> Result<Self, String> {
        let layout = query_q4_layout(isa, canonical.n, canonical.k, canonical.group_size)?;
        if canonical.quants_qsu4.len() != canonical.n * (canonical.k / 2)
            || canonical.scales_bf16.len() != canonical.n * (canonical.k / canonical.group_size)
            || bias_opt.is_some_and(|b| b.len() != canonical.n)
        {
            return Err("invalid canonical Q4 buffers".into());
        }
        let mut data = AlignedBytes8::zeroed(layout.packed_bytes);
        repack_q4_g32_into(
            isa,
            canonical.n,
            canonical.k,
            canonical.group_size,
            &canonical.quants_qsu4,
            &canonical.scales_bf16,
            bias_opt,
            data.as_bytes_mut(),
        )?;
        Ok(Self {
            isa,
            n: canonical.n,
            k: canonical.k,
            bl: canonical.group_size,
            layout,
            data,
        })
    }

    pub fn quantize_and_repack(
        isa: IsaTier,
        weights_nxk_f32: &[f32],
        n: usize,
        k: usize,
        bias_opt: Option<&[f32]>,
    ) -> Result<Self, String> {
        query_q4_layout(isa, n, k, DEFAULT_GROUP_SIZE)?;
        if n.checked_mul(k) != Some(weights_nxk_f32.len()) {
            return Err("invalid Q4 weight length".into());
        }
        let canonical =
            CanonicalQ4G32::quantize_from_f32(weights_nxk_f32, n, k, DEFAULT_GROUP_SIZE);
        Self::from_canonical(isa, &canonical, bias_opt)
    }

    pub fn as_view(&self) -> RepackedQ4View<'_> {
        RepackedQ4View {
            isa: self.isa,
            n: self.n,
            k: self.k,
            bl: self.bl,
            layout: self.layout,
            data: self.data.as_bytes(),
        }
    }
}

/// Primary CPU compute backend powered by Arm KleidiAI (`SME2 -> i8mm -> sdot`) with portable fallback.
#[derive(Debug, Clone, Copy)]
pub struct KleidiCpuBackend {
    isa_tier: IsaTier,
}

impl KleidiCpuBackend {
    pub fn new(isa_tier: IsaTier) -> Self {
        Self { isa_tier }
    }

    pub fn name(&self) -> &'static str {
        if has_arm_kleidiai_kernels() {
            match self.isa_tier {
                IsaTier::ArmSme2 => "kleidiai-arm64-sme2",
                IsaTier::ArmI8mm => "kleidiai-arm64-i8mm",
                IsaTier::ArmDotProd => "kleidiai-arm64-dotprod",
                _ => "kleidiai-portable",
            }
        } else {
            "kleidiai-portable-ref"
        }
    }

    pub fn isa_tier(&self) -> IsaTier {
        self.isa_tier
    }

    /// Execute `dst[M, N] = lhs[M, K] * rhs[N, K]^T` using a zero-allocation `StaticArena`
    /// for packed LHS and parallel N-column slicing across `pool`.
    pub fn matmul_q4_g32(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        m: usize,
        lhs_f32: &[f32],
        rhs: RepackedQ4View<'_>,
        dst_f32: &mut [f32],
    ) {
        assert_eq!(Some(lhs_f32.len()), m.checked_mul(rhs.k));
        assert_eq!(Some(dst_f32.len()), m.checked_mul(rhs.n));
        if m == 0 {
            return;
        }
        assert_eq!(rhs.isa, self.isa_tier);
        debug_assert_eq!(
            query_q4_layout(rhs.isa, rhs.n, rhs.k, rhs.bl),
            Ok(rhs.layout),
            "incompatible Q4 layout"
        );
        debug_assert!(
            validate_q4_data(
                rhs.isa, rhs.n, rhs.k, rhs.bl, rhs.layout, rhs.data, None
            )
            .is_ok(),
            "invalid Q4 packed view"
        );

        let isa_tag = runtime_features().q4_tag(self.isa_tier);
        let lhs_bytes = unsafe { voice_kai_lhs_packed_size(isa_tag, m, rhs.k) };

        assert!(lhs_bytes != 0, "invalid Q4 scratch size");
        arena.with_temp_bytes(lhs_bytes, |lhs_packed| {
            let rc = unsafe {
                voice_kai_pack_lhs_f32(
                    isa_tag,
                    m,
                    rhs.k,
                    lhs_f32.as_ptr(),
                    lhs_packed.as_mut_ptr() as *mut c_void,
                    lhs_packed.len(),
                )
            };
            assert_eq!(rc, 0, "voice_kai_pack_lhs_f32 failed");

            let lhs_ptr = lhs_packed.as_ptr() as usize;
            let rhs_ptr = rhs.data.as_ptr() as usize;
            let dst_ptr = dst_f32.as_mut_ptr() as usize;
            let n_step = rhs.layout.n_step.max(4);
            let grain = (n_step * 4).min(rhs.n.max(n_step));

            pool.parallel_for(rhs.n, grain, |n_start, n_end| {
                let n_count = n_end - n_start;
                // Safety: each worker writes disjoint columns `[n_start, n_end)` of every row in `dst_f32`.
                let rc_slice = unsafe {
                    voice_kai_matmul_q4_g32_slice(
                        isa_tag,
                        m,
                        n_start,
                        n_count,
                        rhs.k,
                        rhs.bl,
                        lhs_ptr as *const c_void,
                        rhs_ptr as *const c_void,
                        lhs_bytes,
                        rhs.layout.packed_bytes,
                        rhs.layout.nr,
                        dst_ptr as *mut f32,
                        rhs.n,
                    )
                };
                assert_eq!(rc_slice, 0, "voice_kai_matmul_q4_g32_slice failed");
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thread_pool::ClusterRole;
    use crate::topology::DeviceProfile;

    #[test]
    fn matmul_q4_matches_fp32_reference_for_b1_and_b4() {
        let profile = DeviceProfile::probe();
        let backend = KleidiCpuBackend::new(profile.isa_tier);
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));
        let arena = StaticArena::new(256 * 1024);

        let n = 64;
        let k = 128;
        let weights: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 101) as f32 / 50.0) - 1.0)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.3).collect();
        let canonical = CanonicalQ4G32::quantize_from_f32(&weights, n, k, 32);
        let deq_weights = canonical.dequantize_to_f32();
        let repacked = RepackedQ4Matrix::from_canonical(profile.isa_tier, &canonical, Some(&bias))
            .expect("repack ok");

        for m in [1usize, 4usize] {
            let lhs: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 3) % 97) as f32 / 48.0) - 1.0)
                .collect();
            let mut out = vec![0.0f32; m * n];
            backend.matmul_q4_g32(&pool, &arena, m, &lhs, repacked.as_view(), &mut out);

            // Compute both FP32 reference and dequantized-Q4 reference
            let mut ref_fp32 = vec![0.0f32; m * n];
            let mut ref_deq = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut s_fp32 = bias[col];
                    let mut s_deq = bias[col];
                    for kk in 0..k {
                        s_fp32 += lhs[row * k + kk] * weights[col * k + kk];
                        s_deq += lhs[row * k + kk] * deq_weights[col * k + kk];
                    }
                    ref_fp32[row * n + col] = s_fp32;
                    ref_deq[row * n + col] = s_deq;
                }
            }

            let cos_fp32 = cosine_sim(&ref_fp32, &out);
            let cos_deq = cosine_sim(&ref_deq, &out);
            assert!(
                cos_fp32 > 0.98,
                "m={m} cosine similarity vs FP32 too low: {cos_fp32}"
            );
            assert!(
                cos_deq > 0.9995,
                "m={m} cosine similarity vs dequantized Q4 too low: {cos_deq}"
            );
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    #[test]
    fn malformed_q4_views_rejected_at_construction() {
        let mut matrix =
            RepackedQ4Matrix::quantize_and_repack(IsaTier::Scalar, &[1.; 64], 2, 32, None).unwrap();
        assert!(query_q4_layout(IsaTier::Scalar, usize::MAX, 32, 32).is_err());
        assert!(query_q4_layout(IsaTier::Scalar, 2, 32, 0).is_err());

        // Valid layout & bytes succeed.
        assert!(RepackedQ4View::try_new(
            IsaTier::Scalar,
            matrix.n,
            matrix.k,
            matrix.bl,
            matrix.layout,
            matrix.data(),
            Some(false),
        )
        .is_ok());

        // Forged layout rejected.
        let mut bad_layout = matrix.layout;
        bad_layout.n_step = usize::MAX;
        assert!(RepackedQ4View::try_new(
            IsaTier::Scalar,
            matrix.n,
            matrix.k,
            matrix.bl,
            bad_layout,
            matrix.data(),
            None,
        )
        .is_err());

        // Truncated data rejected.
        assert!(RepackedQ4View::try_new(
            IsaTier::Scalar,
            matrix.n,
            matrix.k,
            matrix.bl,
            matrix.layout,
            &matrix.data()[..64],
            None,
        )
        .is_err());

        // Corrupted portable header rejected.
        matrix.data.as_bytes_mut()[40..48].fill(255);
        assert!(RepackedQ4View::try_new(
            IsaTier::Scalar,
            matrix.n,
            matrix.k,
            matrix.bl,
            matrix.layout,
            matrix.data(),
            None,
        )
        .is_err());
    }

    #[test]
    fn cloned_repacked_q4_matrix_preserves_8byte_alignment_and_matmul() {
        let backend = KleidiCpuBackend::new(IsaTier::Scalar);
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
        let arena = StaticArena::new(4096);
        let weights: Vec<f32> = (0..128).map(|i| (i as f32 * 0.13).sin()).collect();
        let original =
            RepackedQ4Matrix::quantize_and_repack(IsaTier::Scalar, &weights, 4, 32, None).unwrap();
        let cloned = original.clone();

        assert_eq!(original.as_view().data().as_ptr() as usize % 8, 0);
        assert_eq!(cloned.as_view().data().as_ptr() as usize % 8, 0);
        assert_eq!(original.data(), cloned.data());

        let lhs: Vec<f32> = (0..32).map(|i| (i as f32 * 0.21).cos()).collect();
        let mut out_orig = [0.0f32; 4];
        let mut out_clone = [0.0f32; 4];
        backend.matmul_q4_g32(&pool, &arena, 1, &lhs, original.as_view(), &mut out_orig);
        backend.matmul_q4_g32(&pool, &arena, 1, &lhs, cloned.as_view(), &mut out_clone);
        assert_eq!(out_orig, out_clone);
    }

    #[test]
    fn portable_pack_errors_propagate_and_release_scratch() {
        let backend = KleidiCpuBackend::new(IsaTier::Scalar);
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
        let arena = StaticArena::new(1024);
        let matrix =
            RepackedQ4Matrix::quantize_and_repack(IsaTier::Scalar, &[1.; 32], 1, 32, None).unwrap();
        let mut out = [7.];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            backend.matmul_q4_g32(
                &pool,
                &arena,
                1,
                &[f32::NAN; 32],
                matrix.as_view(),
                &mut out,
            )
        }));
        assert!(result.is_err());
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(out, [7.]);
    }
}
