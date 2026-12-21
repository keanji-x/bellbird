//! Operator-level compute backend abstractions (`ComputeBackend`, `Q4ComputeBackend`) and
//! zero-cost CPU implementations (`PoolCpuBackend`, `CpuBackend`).

use voice_hal::arena::StaticArena;
use voice_hal::kleidiai::{KleidiCpuBackend, RepackedQ4View};
use voice_hal::ops::{
    matmul_q8_g32_prequant, matmul_q8_g32_view, quantize_lhs_q8_g32, rmsnorm_batch,
    rmsnorm_inplace, sgemm_nt_f32_f16, sgemm_nt_f32_f32, silu_mul_parallel, Q8LhsScratch,
};
use voice_hal::quant::CanonicalQ8G32View;
use voice_hal::row_q8::RowQ8;
use voice_hal::thread_pool::ClusterThreadPool;

/// Operator-level compute backend for CPU / host execution of pool-only neural-network primitives
/// (`Q8_0_G32`, `RowQ8`, FP32/FP16, attention, RMSNorm, SwiGLU).
///
/// NPU / DSP execution intentionally lives at the coarser compiled-subgraph boundary rather than
/// per-operator dispatch so AOT fusion and on-chip VTCM residency are preserved.
pub trait ComputeBackend {
    fn gqa_single<const CAP: usize>(
        &self,
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        len: usize,
        head_dim: usize,
        out: &mut [f32],
    ) where
        Self: Sized;
    fn project_row_q8(&self, x: &[f32], weights: &RowQ8<'_>, y: &mut [f32], scratch: &mut [i8]);
    fn project_row_q8_batch(&self, m: usize, x: &[f32], weights: &RowQ8<'_>, y: &mut [f32]);
    fn matmul_q8_g32(&self, m: usize, lhs: &[f32], rhs: CanonicalQ8G32View<'_>, dst: &mut [f32]);
    fn quantize_lhs_q8_g32(
        &self,
        m: usize,
        k: usize,
        group_size: usize,
        lhs: &[f32],
        scratch: &mut Q8LhsScratch,
    );
    fn matmul_q8_g32_prequant(
        &self,
        lhs: &Q8LhsScratch,
        rhs: CanonicalQ8G32View<'_>,
        dst: &mut [f32],
    );
    fn rmsnorm_batch(&self, x: &[f32], weight: &[f32], hidden: usize, eps: f32, out: &mut [f32]);
    fn rmsnorm_inplace(&self, x: &mut [f32], weight: &[f32], eps: f32);
    fn silu_mul(&self, gate: &[f32], up: &[f32], out: &mut [f32]);
    fn sgemm_nt_f32(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]);
    fn sgemm_nt_f16(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[u16], c: &mut [f32]);
}

/// Extension of [`ComputeBackend`] for backends backed by Arm KleidiAI repacked `Q4_0_G32`
/// microkernels and a reusable [`StaticArena`].
pub trait Q4ComputeBackend: ComputeBackend {
    fn matmul_q4_g32(&self, m: usize, lhs: &[f32], rhs: RepackedQ4View<'_>, dst: &mut [f32]);
}

/// Lightweight pool-only CPU compute backend for Q8/FP engines (e.g. `voice-prosody`, `voice-ming`)
/// that require zero `KleidiCpuBackend` / `StaticArena`.
#[derive(Clone, Copy)]
pub struct PoolCpuBackend<'a> {
    pool: &'a ClusterThreadPool,
}

impl<'a> PoolCpuBackend<'a> {
    #[inline]
    pub fn new(pool: &'a ClusterThreadPool) -> Self {
        Self { pool }
    }

    /// Access the underlying CPU thread pool for custom host-side parallel loops.
    #[inline]
    pub fn pool(&self) -> &'a ClusterThreadPool {
        self.pool
    }
}

impl ComputeBackend for PoolCpuBackend<'_> {
    fn gqa_single<const CAP: usize>(
        &self,
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        len: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        crate::attention::gqa_parallel::<CAP>(self.pool, query, keys, values, len, head_dim, out);
    }

    fn project_row_q8(&self, x: &[f32], weights: &RowQ8<'_>, y: &mut [f32], scratch: &mut [i8]) {
        weights.project(self.pool, x, y, scratch);
    }

    fn project_row_q8_batch(&self, m: usize, x: &[f32], weights: &RowQ8<'_>, y: &mut [f32]) {
        weights.project_batch(self.pool, m, x, y);
    }

    #[inline]
    fn matmul_q8_g32(&self, m: usize, lhs: &[f32], rhs: CanonicalQ8G32View<'_>, dst: &mut [f32]) {
        matmul_q8_g32_view(self.pool, m, lhs, rhs, dst);
    }

    #[inline]
    fn quantize_lhs_q8_g32(
        &self,
        m: usize,
        k: usize,
        group_size: usize,
        lhs: &[f32],
        scratch: &mut Q8LhsScratch,
    ) {
        quantize_lhs_q8_g32(m, k, group_size, lhs, scratch);
    }

    #[inline]
    fn matmul_q8_g32_prequant(
        &self,
        lhs: &Q8LhsScratch,
        rhs: CanonicalQ8G32View<'_>,
        dst: &mut [f32],
    ) {
        matmul_q8_g32_prequant(self.pool, lhs, rhs, dst);
    }

    #[inline]
    fn rmsnorm_batch(&self, x: &[f32], weight: &[f32], hidden: usize, eps: f32, out: &mut [f32]) {
        rmsnorm_batch(x, weight, hidden, eps, out);
    }

    #[inline]
    fn rmsnorm_inplace(&self, x: &mut [f32], weight: &[f32], eps: f32) {
        rmsnorm_inplace(x, weight, eps);
    }

    #[inline]
    fn silu_mul(&self, gate: &[f32], up: &[f32], out: &mut [f32]) {
        silu_mul_parallel(self.pool, gate, up, out);
    }

    #[inline]
    fn sgemm_nt_f32(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
        sgemm_nt_f32_f32(self.pool, m, n, k, a, k, b, k, None, c, n, 0.0);
    }

    #[inline]
    fn sgemm_nt_f16(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[u16], c: &mut [f32]) {
        sgemm_nt_f32_f16(self.pool, m, n, k, a, k, b, k, None, c, n, 0.0);
    }
}

/// Zero-cost borrowed full CPU compute backend dispatching into `voice-hal` KleidiAI / NEON kernels.
#[derive(Clone, Copy)]
pub struct CpuBackend<'a> {
    kleidi: &'a KleidiCpuBackend,
    pool: &'a ClusterThreadPool,
    arena: &'a StaticArena,
}

impl<'a> CpuBackend<'a> {
    /// Construct a full CPU backend capable of both `Q4_0_G32` (KleidiAI + `StaticArena`)
    /// and `Q8_0_G32` / FP32 / FP16 operations.
    #[inline]
    pub fn new(
        kleidi: &'a KleidiCpuBackend,
        pool: &'a ClusterThreadPool,
        arena: &'a StaticArena,
    ) -> Self {
        Self {
            kleidi,
            pool,
            arena,
        }
    }

    /// Access the underlying CPU thread pool for custom host-side parallel loops.
    #[inline]
    pub fn pool(&self) -> &'a ClusterThreadPool {
        self.pool
    }
}

impl ComputeBackend for CpuBackend<'_> {
    #[inline]
    fn gqa_single<const CAP: usize>(
        &self,
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        len: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        PoolCpuBackend::new(self.pool).gqa_single::<CAP>(query, keys, values, len, head_dim, out);
    }

    #[inline]
    fn project_row_q8(&self, x: &[f32], weights: &RowQ8<'_>, y: &mut [f32], scratch: &mut [i8]) {
        PoolCpuBackend::new(self.pool).project_row_q8(x, weights, y, scratch);
    }

    #[inline]
    fn project_row_q8_batch(&self, m: usize, x: &[f32], weights: &RowQ8<'_>, y: &mut [f32]) {
        PoolCpuBackend::new(self.pool).project_row_q8_batch(m, x, weights, y);
    }

    #[inline]
    fn matmul_q8_g32(&self, m: usize, lhs: &[f32], rhs: CanonicalQ8G32View<'_>, dst: &mut [f32]) {
        PoolCpuBackend::new(self.pool).matmul_q8_g32(m, lhs, rhs, dst);
    }

    #[inline]
    fn quantize_lhs_q8_g32(
        &self,
        m: usize,
        k: usize,
        group_size: usize,
        lhs: &[f32],
        scratch: &mut Q8LhsScratch,
    ) {
        PoolCpuBackend::new(self.pool).quantize_lhs_q8_g32(m, k, group_size, lhs, scratch);
    }

    #[inline]
    fn matmul_q8_g32_prequant(
        &self,
        lhs: &Q8LhsScratch,
        rhs: CanonicalQ8G32View<'_>,
        dst: &mut [f32],
    ) {
        PoolCpuBackend::new(self.pool).matmul_q8_g32_prequant(lhs, rhs, dst);
    }

    #[inline]
    fn rmsnorm_batch(&self, x: &[f32], weight: &[f32], hidden: usize, eps: f32, out: &mut [f32]) {
        PoolCpuBackend::new(self.pool).rmsnorm_batch(x, weight, hidden, eps, out);
    }

    #[inline]
    fn rmsnorm_inplace(&self, x: &mut [f32], weight: &[f32], eps: f32) {
        PoolCpuBackend::new(self.pool).rmsnorm_inplace(x, weight, eps);
    }

    #[inline]
    fn silu_mul(&self, gate: &[f32], up: &[f32], out: &mut [f32]) {
        PoolCpuBackend::new(self.pool).silu_mul(gate, up, out);
    }

    #[inline]
    fn sgemm_nt_f32(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
        PoolCpuBackend::new(self.pool).sgemm_nt_f32(m, n, k, a, b, c);
    }

    #[inline]
    fn sgemm_nt_f16(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[u16], c: &mut [f32]) {
        PoolCpuBackend::new(self.pool).sgemm_nt_f16(m, n, k, a, b, c);
    }
}

impl Q4ComputeBackend for CpuBackend<'_> {
    #[inline]
    fn matmul_q4_g32(&self, m: usize, lhs: &[f32], rhs: RepackedQ4View<'_>, dst: &mut [f32]) {
        self.kleidi
            .matmul_q4_g32(self.pool, self.arena, m, lhs, rhs, dst);
    }
}
