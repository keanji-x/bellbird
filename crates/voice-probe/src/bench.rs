//! Bounded KleidiAI Q4 GEMV (`M=1`) & TinyGEMM (`M=4`) CPU microbenchmark.

use std::time::{Duration, Instant};

use voice_hal::arena::StaticArena;
use voice_hal::kleidiai::{KleidiCpuBackend, RepackedQ4Matrix};
use voice_hal::quant::{CanonicalQ4G32, DEFAULT_GROUP_SIZE};
use voice_hal::thread_pool::{ClusterRole, ClusterThreadPool};
use voice_hal::topology::DeviceProfile;

use super::KleidiBenchReport;

/// Bounded KleidiAI Q4 GEMV (`M=1`) & TinyGEMM (`M=4`) microbenchmark (`N=2048, K=2048`).
///
/// Enforces a single absolute wall-clock deadline (`<= 2000 ms`) across weight prep, warmup,
/// M=1, and M=4 loops; returns `"partial"` or `"timeout"` if the budget expires early.
pub fn probe_kleidiai_microbench(budget_ms: u64) -> KleidiBenchReport {
    let t_start = Instant::now();
    let budget = Duration::from_millis(budget_ms.clamp(200, 2000));
    let deadline = t_start + budget;

    let profile = DeviceProfile::probe();
    let backend = KleidiCpuBackend::new(profile.isa_tier);
    let cores = profile.cooperative_mask(true);
    let threads = cores.len().clamp(1, 6);
    let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(threads));

    const N: usize = 2048;
    const K: usize = 2048;
    const BL: usize = DEFAULT_GROUP_SIZE;

    // Deterministic synthetic weights (small LCG, no heap bloat)
    let mut fp32_weights = vec![0.0f32; N * K];
    let mut state: u32 = 0x1234_5678;
    for v in &mut fp32_weights {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = ((state >> 16) as f32) * (1.0 / 32768.0) - 1.0;
        *v = u * 0.25;
    }
    if Instant::now() >= deadline {
        return KleidiBenchReport {
            status: "timeout".to_string(),
            isa_tier: profile.isa_tier.cache_tag().to_string(),
            has_arm_kernels: voice_hal::kleidiai::has_arm_kleidiai_kernels(),
            threads,
            n: N,
            k: K,
            duration_ms: t_start.elapsed().as_millis() as u64,
            ..KleidiBenchReport::skipped()
        };
    }

    let q4 = CanonicalQ4G32::quantize_from_f32(&fp32_weights, N, K, BL);
    drop(fp32_weights);
    if Instant::now() >= deadline {
        return KleidiBenchReport {
            status: "timeout".to_string(),
            isa_tier: profile.isa_tier.cache_tag().to_string(),
            has_arm_kernels: voice_hal::kleidiai::has_arm_kleidiai_kernels(),
            threads,
            n: N,
            k: K,
            duration_ms: t_start.elapsed().as_millis() as u64,
            ..KleidiBenchReport::skipped()
        };
    }

    let Ok(packed) = RepackedQ4Matrix::from_canonical(profile.isa_tier, &q4, None) else {
        return KleidiBenchReport::failed("repack_failed");
    };

    let arena = StaticArena::new(4 * 1024 * 1024);
    let lhs_m1 = vec![0.125f32; K];
    let lhs_m4 = vec![0.125f32; 4 * K];
    let mut dst_m1 = vec![0.0f32; N];
    let mut dst_m4 = vec![0.0f32; 4 * N];

    // Warmup 1 iteration each only while strictly inside absolute deadline.
    if Instant::now() < deadline {
        backend.matmul_q4_g32(&pool, &arena, 1, &lhs_m1, packed.as_view(), &mut dst_m1);
        std::hint::black_box(dst_m1[0]);
    }
    if Instant::now() < deadline {
        backend.matmul_q4_g32(&pool, &arena, 4, &lhs_m4, packed.as_view(), &mut dst_m4);
        std::hint::black_box(dst_m4[0]);
    }

    let now = Instant::now();
    let (m1_ms, m4_ms) = if now >= deadline {
        (None, None)
    } else {
        let rem = deadline.saturating_duration_since(now);
        let m1_deadline = now + rem / 2;
        let m1 = run_timed_until(m1_deadline, 500, || {
            backend.matmul_q4_g32(&pool, &arena, 1, &lhs_m1, packed.as_view(), &mut dst_m1);
            std::hint::black_box(dst_m1[0]);
        });
        let m4 = run_timed_until(deadline, 500, || {
            backend.matmul_q4_g32(&pool, &arena, 4, &lhs_m4, packed.as_view(), &mut dst_m4);
            std::hint::black_box(dst_m4[0]);
        });
        (m1, m4)
    };

    let elapsed_ms = t_start.elapsed().as_millis() as u64;
    let within_budget = Instant::now() <= deadline;
    let flops_m1 = 2.0 * (N as f64) * (K as f64);
    let flops_m4 = 2.0 * 4.0 * (N as f64) * (K as f64);
    let m1_gflops = m1_ms.filter(|&ms| ms > 0.0).map(|ms| flops_m1 / (ms * 1e6));
    let m4_gflops = m4_ms.filter(|&ms| ms > 0.0).map(|ms| flops_m4 / (ms * 1e6));
    let status = match (m1_ms.is_some(), m4_ms.is_some(), within_budget) {
        (true, true, true) => "ok",
        (true, _, _) | (_, true, _) => "partial",
        (false, false, _) => "timeout",
    }
    .to_string();

    KleidiBenchReport {
        status,
        isa_tier: profile.isa_tier.cache_tag().to_string(),
        has_arm_kernels: voice_hal::kleidiai::has_arm_kleidiai_kernels(),
        threads,
        n: N,
        k: K,
        duration_ms: elapsed_ms,
        m1_ms,
        m4_ms,
        m1_gflops,
        m4_gflops,
    }
}

fn run_timed_until<F: FnMut()>(deadline: Instant, max_iters: usize, mut f: F) -> Option<f64> {
    let t0 = Instant::now();
    if t0 >= deadline {
        return None;
    }
    let mut completed_iters = 0usize;
    let mut completed_elapsed = Duration::ZERO;
    for _ in 0..max_iters {
        f();
        let now = Instant::now();
        if now > deadline {
            // Do not accept a sample whose iteration overran the deadline.
            break;
        }
        completed_iters += 1;
        completed_elapsed = now.saturating_duration_since(t0);
        if now == deadline {
            break;
        }
    }
    if completed_iters == 0 {
        return None;
    }
    let avg_ms = completed_elapsed.as_secs_f64() * 1000.0 / (completed_iters as f64);
    avg_ms.is_finite().then_some(avg_ms)
}
