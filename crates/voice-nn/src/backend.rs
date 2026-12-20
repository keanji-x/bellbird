//! Operator-level compute backend abstraction (`ComputeBackend`) and zero-cost CPU implementation.

use voice_hal::arena::StaticArena;
use voice_hal::kleidiai::{KleidiCpuBackend, RepackedQ4View};
use voice_hal::ops::{
    matmul_q8_g32_prequant, matmul_q8_g32_view, quantize_lhs_q8_g32, rmsnorm_batch,
    rmsnorm_inplace, sgemm_nt_f32_f16, sgemm_nt_f32_f32, silu_mul_parallel, Q8LhsScratch,
};
use voice_hal::quant::CanonicalQ8G32View;
use voice_hal::row_q8::RowQ8;
use voice_hal::thread_pool::ClusterThreadPool;

/// Operator-level compute backend for CPU / host execution of atomic neural-network primitives.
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
    fn cpu_pool(&self) -> Option<&ClusterThreadPool> {
        None
    }
    fn matmul_q4_g32(&self, m: usize, lhs: &[f32], rhs: RepackedQ4View<'_>, dst: &mut [f32]);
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

/// Zero-cost borrowed CPU compute backend dispatching into `voice-hal` KleidiAI / NEON kernels.
#[derive(Clone, Copy)]
pub struct CpuBackend<'a> {
    kleidi: Option<&'a KleidiCpuBackend>,
    pool: &'a ClusterThreadPool,
    arena: Option<&'a StaticArena>,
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
            kleidi: Some(kleidi),
            pool,
            arena: Some(arena),
        }
    }

    /// Construct a lightweight pool-only CPU backend for Q8/FP engines (e.g. `voice-prosody`)
    /// that require zero `RepackCache` / `StaticArena`.
    ///
    /// Calling `matmul_q4_g32` on a `pool_only` backend fails fast with an explicit panic.
    #[inline]
    pub fn pool_only(pool: &'a ClusterThreadPool) -> Self {
        Self {
            kleidi: None,
            pool,
            arena: None,
        }
    }

    /// Access the underlying CPU thread pool for custom host-side parallel loops.
    #[inline]
    pub fn pool(&self) -> &'a ClusterThreadPool {
        self.pool
    }
}

impl ComputeBackend for CpuBackend<'_> {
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
    fn cpu_pool(&self) -> Option<&ClusterThreadPool> {
        Some(self.pool)
    }

    #[inline]
    fn matmul_q4_g32(&self, m: usize, lhs: &[f32], rhs: RepackedQ4View<'_>, dst: &mut [f32]) {
        let (kleidi, arena) = match (self.kleidi, self.arena) {
            (Some(kleidi), Some(arena)) => (kleidi, arena),
            _ => panic!(
                "CpuBackend::matmul_q4_g32 requires KleidiCpuBackend and StaticArena (construct with CpuBackend::new)"
            ),
        };
        kleidi.matmul_q4_g32(self.pool, arena, m, lhs, rhs, dst);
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
