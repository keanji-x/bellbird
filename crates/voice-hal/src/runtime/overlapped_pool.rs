//! Asynchronous CPU||NPU overlap worker pool (`OverlappedWorkerPool`).
//!
//! Orthogonal contract with the sibling L0 pool:
//! - [`OverlappedWorkerPool`]: asynchronous CPU||NPU overlap pool (`dispatch` +
//!   `dispatch_overlapped`) for concurrent non-blocking stages (e.g. `voice-ace::dspark`).
//! - [`ClusterThreadPool`](crate::runtime::thread_pool::ClusterThreadPool): synchronous
//!   data-parallel compute pool (`parallel_for` / `parallel_chunks_mut`) for
//!   SIMD/KleidiAI/DSP kernels (`voice-hal::cpu`, `voice-dsp`, `voice-voxcpm`, `voice-ming`).
//!
//! Designed for heterogeneous CPU/NPU pipelines (for example overlapping CPU state rollback
//! or post-processing with an NPU subgraph dispatch on the calling thread):
//! - Avoids per-round `pthread_create` overhead by keeping persistent named worker threads.
//! - Uses fail-safe multi-core big-cluster affinity hints on Android ARM64 (never pinning
//!   a thread to a single core; every returned mask contains at least 2 cores).
//! - Guarantees unwind-safe joins before returning from `dispatch` or `dispatch_overlapped`.

use std::cell::RefCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

thread_local! {
    // Tracks `Arc::as_ptr(&PoolInner) as usize` for pools currently executing on this thread
    // (either as caller or as worker) so re-entrant calls into the same pool degrade cleanly
    // to inline execution instead of deadlocking on `dispatch_mu`.
    static ACTIVE_POOLS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn is_pool_active_on_current_thread(pool_id: usize) -> bool {
    ACTIVE_POOLS.with(|stack| stack.borrow().contains(&pool_id))
}

struct ReentrancyGuard(usize);

impl ReentrancyGuard {
    fn enter(pool_id: usize) -> Self {
        ACTIVE_POOLS.with(|stack| stack.borrow_mut().push(pool_id));
        Self(pool_id)
    }
}

impl Drop for ReentrancyGuard {
    fn drop(&mut self) {
        ACTIVE_POOLS.with(|stack| {
            let mut s = stack.borrow_mut();
            if let Some(pos) = s.iter().rposition(|&id| id == self.0) {
                s.remove(pos);
            }
        });
    }
}

use crate::runtime::thread_pool::{current_thread_qos, scoped_thread_qos, ThreadQosClass};
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
use crate::runtime::thread_pool::pin_current_thread_to_mask;
#[cfg(all(target_os = "android", target_arch = "aarch64"))]
use crate::runtime::topology::{ClusterKind, DeviceProfile};

struct DispatchState {
    /// Non-null only during an active `dispatch()` / `dispatch_overlapped()` call;
    /// cleared under lock before returning (including on unwind).
    job: Option<(*const (dyn Fn(usize) + Sync + 'static), usize)>,
    generation: u64,
    shutdown: bool,
    active_workers: usize,
}

// Safety: `job` is only dereferenced by workers that observed it under `PoolInner::state`
// and incremented `active_workers`. Callers clear `job` and wait until `active_workers == 0`
// under the same mutex via `JoinGuard` before returning or unwinding, so the pointed-to
// closure (and every reference it captures) always outlives worker execution.
unsafe impl Send for DispatchState {}

#[cfg(test)]
type PostRestoreHook = dyn Fn(ThreadQosClass) + Send + Sync;

struct PoolInner {
    state: Mutex<DispatchState>,
    work_cv: Condvar,
    done_cv: Condvar,
    next_idx: AtomicUsize,
    aborted: AtomicBool,
    panicked: AtomicBool,
    active_qos: AtomicU8,
    #[cfg(test)]
    post_restore_hook: Mutex<Option<Arc<PostRestoreHook>>>,
}

struct ActiveGuard<'a>(&'a PoolInner);

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        st.active_workers -= 1;
        if st.active_workers == 0 {
            self.0.done_cv.notify_all();
        }
    }
}

#[cfg(test)]
struct PostRestoreProbe<'a>(&'a PoolInner);

#[cfg(test)]
impl Drop for PostRestoreProbe<'_> {
    fn drop(&mut self) {
        let hook = self
            .0
            .post_restore_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(f) = hook {
            f(current_thread_qos());
        }
    }
}

struct JoinGuard<'a>(&'a PoolInner);

impl Drop for JoinGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        st.job = None;
        while st.active_workers > 0 {
            st = self.0.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }
}

fn dedup_cores(cores: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(cores.len());
    for &c in cores {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

fn sanitize_thread_name(thread_name: &str) -> String {
    let cleaned: String = thread_name.chars().filter(|&c| c != '\0').collect();
    if cleaned.is_empty() {
        "voice-hal-worker".to_string()
    } else {
        cleaned
    }
}

/// Plan fail-safe per-worker CPU affinity masks for big-core cooperative scheduling.
///
/// Deduplicates input core IDs and never pins threads to a single core: every returned
/// mask contains at least 2 distinct cores. Returns an empty list when no multi-core
/// cluster mask is safely available.
pub fn plan_big_core_worker_masks(
    non_little: &[usize],
    prime: &[usize],
    perf: &[usize],
    extra_workers: usize,
) -> Vec<Vec<usize>> {
    if extra_workers == 0 {
        return Vec::new();
    }
    let non_little = dedup_cores(non_little);
    if non_little.len() < 2 {
        return Vec::new();
    }
    let prime: Vec<usize> = dedup_cores(prime)
        .into_iter()
        .filter(|c| non_little.contains(c))
        .collect();
    let perf: Vec<usize> = dedup_cores(perf)
        .into_iter()
        .filter(|c| non_little.contains(c))
        .collect();
    let use_prime = prime.len() >= 2 && prime.len() < non_little.len();
    let perf_mask: &[usize] = if perf.len() >= 2 { &perf } else { &non_little };
    let mut masks = Vec::with_capacity(extra_workers);
    for idx in 0..extra_workers {
        if use_prime && idx < 2 {
            masks.push(prime.clone());
        } else {
            masks.push(perf_mask.to_vec());
        }
    }
    masks
}

#[cfg(all(target_os = "android", target_arch = "aarch64"))]
fn discover_big_core_worker_masks(extra_workers: usize) -> Vec<Vec<usize>> {
    if extra_workers == 0 {
        return Vec::new();
    }
    let profile = DeviceProfile::probe();
    // Require genuine multi-cluster cpufreq discovery before applying any affinity hint.
    let has_measured_prime = profile
        .clusters
        .iter()
        .any(|c| c.kind == ClusterKind::Prime && c.max_freq_khz > 0);
    if !has_measured_prime {
        return Vec::new();
    }
    let allowed = DeviceProfile::live_allowed_cpus();
    let non_little = profile.cooperative_mask_with_allowed(false, &allowed);
    if non_little.len() < 2 {
        return Vec::new();
    }
    let prime_raw = profile.prime_cores();
    let prime: Vec<usize> = non_little
        .iter()
        .copied()
        .filter(|c| prime_raw.contains(c))
        .collect();
    let perf_raw = profile.steady_perf_cores();
    let perf: Vec<usize> = non_little
        .iter()
        .copied()
        .filter(|c| perf_raw.contains(c))
        .collect();
    plan_big_core_worker_masks(&non_little, &prime, &perf, extra_workers)
}

#[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
fn discover_big_core_worker_masks(_extra_workers: usize) -> Vec<Vec<usize>> {
    Vec::new()
}

/// Generation-scoped persistent CPU worker pool avoiding per-round `pthread_create` overhead.
pub struct OverlappedWorkerPool {
    dispatch_mu: Mutex<()>,
    inner: Arc<PoolInner>,
    workers: Vec<JoinHandle<()>>,
}

impl OverlappedWorkerPool {
    /// Spawn up to `extra_workers` persistent threads named `thread_name`.
    /// Thread creation failures (e.g. `RLIMIT_NPROC`/OOM) degrade gracefully to fewer/0 workers.
    pub fn new(thread_name: &str, extra_workers: usize) -> Self {
        let inner = Arc::new(PoolInner {
            state: Mutex::new(DispatchState {
                job: None,
                generation: 0,
                shutdown: false,
                active_workers: 0,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            next_idx: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            active_qos: AtomicU8::new(ThreadQosClass::Foreground as u8),
            #[cfg(test)]
            post_restore_hook: Mutex::new(None),
        });
        let safe_name = sanitize_thread_name(thread_name);
        let masks = discover_big_core_worker_masks(extra_workers);
        let mut workers = Vec::with_capacity(extra_workers);
        for worker_idx in 0..extra_workers {
            let shared = Arc::clone(&inner);
            #[cfg(all(target_os = "android", target_arch = "aarch64"))]
            let mask = masks.get(worker_idx).cloned();
            #[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
            let _ = (&masks, worker_idx);
            match std::thread::Builder::new()
                .name(safe_name.clone())
                .spawn(move || {
                    #[cfg(all(target_os = "android", target_arch = "aarch64"))]
                    if let Some(ref core_mask) = mask {
                        // Fail-safe affinity hint: silently fall back to OS default scheduling.
                        let _ = pin_current_thread_to_mask(core_mask);
                    }
                    Self::worker_loop(shared);
                }) {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        Self {
            dispatch_mu: Mutex::new(()),
            inner,
            workers,
        }
    }

    /// Return the number of live persistent worker threads owned by this pool.
    pub fn num_extra_workers(&self) -> usize {
        self.workers.len()
    }

    fn pool_id(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    fn worker_loop(inner: Arc<PoolInner>) {
        let pool_id = Arc::as_ptr(&inner) as usize;
        let _reentry = ReentrancyGuard::enter(pool_id);
        let mut seen_gen = 0u64;
        loop {
            let (job_ptr, total, desired_qos) = {
                let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if st.shutdown {
                        return;
                    }
                    if st.generation != seen_gen {
                        if let Some((ptr, total)) = st.job {
                            seen_gen = st.generation;
                            st.active_workers += 1;
                            let q =
                                ThreadQosClass::from_u8(inner.active_qos.load(Ordering::Acquire));
                            break (ptr, total, q);
                        }
                    }
                    st = inner.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            };
            let _active_guard = ActiveGuard(&inner);
            // Drop order (reverse): `_qos_guard` restores TLS + Apple native QoS first,
            // `_post_restore_probe` observes the restored state, and `_active_guard` publishes completion.
            #[cfg(test)]
            let _post_restore_probe = PostRestoreProbe(&inner);
            let _qos_guard = (desired_qos != ThreadQosClass::Foreground)
                .then(|| scoped_thread_qos(desired_qos));
            // Safety: `JoinGuard` holds `dispatch_mu` and waits for `active_workers == 0`
            // before clearing the caller's stack frame.
            let f_ref: &(dyn Fn(usize) + Sync) = unsafe { &*job_ptr };
            let res = catch_unwind(AssertUnwindSafe(|| loop {
                if inner.aborted.load(Ordering::Relaxed) {
                    break;
                }
                let idx = inner.next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                f_ref(idx);
            }));
            if res.is_err() {
                inner.aborted.store(true, Ordering::Release);
                inner.panicked.store(true, Ordering::Release);
            }
        }
    }

    fn start_job<'a>(
        &'a self,
        total_items: usize,
        f: &(dyn Fn(usize) + Sync),
    ) -> JoinGuard<'a> {
        let f_raw: *const (dyn Fn(usize) + Sync) = f;
        // Safety: the returned `JoinGuard` clears `st.job` and waits for `active_workers == 0`
        // before the caller returns (normal or unwinding).
        let f_static: *const (dyn Fn(usize) + Sync + 'static) =
            unsafe {
                std::mem::transmute::<
                    *const (dyn Fn(usize) + Sync + '_),
                    *const (dyn Fn(usize) + Sync + 'static),
                >(f_raw)
            };

        self.inner.next_idx.store(0, Ordering::Relaxed);
        self.inner.aborted.store(false, Ordering::Relaxed);
        self.inner.panicked.store(false, Ordering::Relaxed);

        let caller_qos = current_thread_qos();
        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            self.inner
                .active_qos
                .store(caller_qos as u8, Ordering::Release);
            st.job = Some((f_static, total_items));
            st.generation = st.generation.wrapping_add(1);
            self.inner.work_cv.notify_all();
        }
        JoinGuard(&self.inner)
    }

    /// Execute `f(0..total_items)` across the calling thread and persistent workers.
    /// Blocks until every participating worker exits `f` before returning (including on panic).
    pub fn dispatch(&self, total_items: usize, f: &(dyn Fn(usize) + Sync)) {
        if total_items == 0 {
            return;
        }
        if self.workers.is_empty()
            || total_items == 1
            || is_pool_active_on_current_thread(self.pool_id())
        {
            for idx in 0..total_items {
                f(idx);
            }
            return;
        }
        let _dispatch_guard = self.dispatch_mu.lock().unwrap_or_else(|e| e.into_inner());
        let _reentry = ReentrancyGuard::enter(self.pool_id());
        let join_guard = self.start_job(total_items, f);

        let caller_res = catch_unwind(AssertUnwindSafe(|| loop {
            if self.inner.aborted.load(Ordering::Relaxed) {
                break;
            }
            let idx = self.inner.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= total_items {
                break;
            }
            f(idx);
        }));
        if caller_res.is_err() {
            self.inner.aborted.store(true, Ordering::Release);
            self.inner.panicked.store(true, Ordering::Release);
        }

        drop(join_guard);

        if let Err(payload) = caller_res {
            resume_unwind(payload);
        }
        if self.inner.panicked.load(Ordering::Acquire) {
            panic!("OverlappedWorkerPool worker panicked during dispatch");
        }
    }

    /// Execute `f(0..total_items)` on persistent workers concurrently with `caller_task()` on
    /// the calling thread (e.g. CPU state update overlapped with an NPU subgraph dispatch).
    ///
    /// - When no workers are available, runs `f` inline first and skips `caller_task()` if
    ///   `has_worker_error()` becomes true (matching strict serial order).
    /// - When workers are active, runs `caller_task()` concurrently; if `caller_task()` returns
    ///   `Ok`, the caller helps drain remaining items; if it returns `Err` or panics, workers
    ///   abort early.
    /// - Always waits for every active worker to exit `f` before returning or unwinding.
    pub fn dispatch_overlapped<R, E>(
        &self,
        total_items: usize,
        f: &(dyn Fn(usize) + Sync),
        has_worker_error: &(dyn Fn() -> bool + Sync),
        caller_task: impl FnOnce() -> Result<R, E>,
    ) -> Option<Result<R, E>> {
        if total_items == 0 {
            return Some(caller_task());
        }
        if self.workers.is_empty() || is_pool_active_on_current_thread(self.pool_id()) {
            for idx in 0..total_items {
                if has_worker_error() {
                    return None;
                }
                f(idx);
            }
            if has_worker_error() {
                return None;
            }
            return Some(caller_task());
        }
        let _dispatch_guard = self.dispatch_mu.lock().unwrap_or_else(|e| e.into_inner());
        let _reentry = ReentrancyGuard::enter(self.pool_id());
        let join_guard = self.start_job(total_items, f);

        let caller_res = catch_unwind(AssertUnwindSafe(caller_task));
        let help_res = match &caller_res {
            Ok(Ok(_)) => catch_unwind(AssertUnwindSafe(|| loop {
                if self.inner.aborted.load(Ordering::Relaxed) || has_worker_error() {
                    break;
                }
                let idx = self.inner.next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= total_items {
                    break;
                }
                f(idx);
            })),
            Ok(Err(_)) | Err(_) => {
                self.inner.aborted.store(true, Ordering::Release);
                Ok(())
            }
        };
        if help_res.is_err() {
            self.inner.aborted.store(true, Ordering::Release);
            self.inner.panicked.store(true, Ordering::Release);
        }

        drop(join_guard);

        match caller_res {
            Err(payload) => resume_unwind(payload),
            Ok(res) => {
                if let Err(payload) = help_res {
                    resume_unwind(payload);
                }
                if self.inner.panicked.load(Ordering::Acquire) {
                    panic!("OverlappedWorkerPool worker panicked during dispatch");
                }
                Some(res)
            }
        }
    }
}

impl Drop for OverlappedWorkerPool {
    fn drop(&mut self) {
        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.job = None;
            st.shutdown = true;
            self.inner.work_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn plan_big_core_worker_masks_respects_cluster_safety() {
        // SM8750: 2 Prime [6,7] + 6 Perf [0..=5] -> workers 0,1 steer to Prime, worker 2 to Perf.
        let sm8750_masks =
            plan_big_core_worker_masks(&[0, 1, 2, 3, 4, 5, 6, 7], &[6, 7], &[0, 1, 2, 3, 4, 5], 3);
        assert_eq!(sm8750_masks, vec![vec![6, 7], vec![6, 7], vec![0, 1, 2, 3, 4, 5]]);
        assert!(sm8750_masks.iter().all(|m| m.len() >= 2));

        // Tri-cluster with single Prime [7]: never pins multiple threads onto one core.
        let sm8650_masks =
            plan_big_core_worker_masks(&[2, 3, 4, 5, 6, 7], &[7], &[2, 3, 4, 5, 6], 3);
        assert_eq!(sm8650_masks, vec![vec![2, 3, 4, 5, 6]; 3]);

        // Single-core, duplicate single-core, or empty non_little or 0 workers -> empty masks.
        assert!(plan_big_core_worker_masks(&[0], &[0], &[], 3).is_empty());
        assert!(plan_big_core_worker_masks(&[7, 7], &[7, 7], &[7, 7], 3).is_empty());
        assert!(plan_big_core_worker_masks(&[], &[], &[], 3).is_empty());
        assert!(plan_big_core_worker_masks(&[0, 1, 2, 3], &[2, 3], &[0, 1], 0).is_empty());

        // Duplicate prime cores collapse to a single core so workers fall back to deduplicated perf.
        let dup_prime = plan_big_core_worker_masks(&[2, 2, 3, 4, 7, 7], &[7, 7], &[2, 3, 3, 4], 2);
        assert_eq!(dup_prime, vec![vec![2, 3, 4], vec![2, 3, 4]]);
    }

    #[test]
    fn thread_name_with_nul_or_empty_is_sanitized_without_panic() {
        let p_nul = OverlappedWorkerPool::new("bad\0name", 1);
        assert_eq!(p_nul.num_extra_workers(), 1);
        let p_empty = OverlappedWorkerPool::new("\0\0", 1);
        assert_eq!(p_empty.num_extra_workers(), 1);
        let sum = AtomicUsize::new(0);
        p_nul.dispatch(4, &|i| {
            sum.fetch_add(i + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn reentrant_dispatch_and_overlapped_degrade_inline_without_deadlock() {
        let pool = OverlappedWorkerPool::new("hal-reentry-test", 2);
        let total = AtomicUsize::new(0);
        pool.dispatch(4, &|outer| {
            pool.dispatch(3, &|inner| {
                total.fetch_add((outer + 1) * (inner + 1), Ordering::Relaxed);
            });
        });
        assert_eq!(total.load(Ordering::Relaxed), (1 + 2 + 3 + 4) * (1 + 2 + 3));

        let nested_total = AtomicUsize::new(0);
        let res: Option<Result<usize, &'static str>> = pool.dispatch_overlapped(
            3,
            &|outer| {
                let inner_res: Option<Result<usize, &'static str>> = pool.dispatch_overlapped(
                    2,
                    &|inner| {
                        nested_total.fetch_add(outer + inner + 1, Ordering::Relaxed);
                    },
                    &|| false,
                    || Ok(1usize),
                );
                assert_eq!(inner_res, Some(Ok(1)));
            },
            &|| false,
            || {
                pool.dispatch(2, &|k| {
                    nested_total.fetch_add(100 + k, Ordering::Relaxed);
                });
                Ok(99usize)
            },
        );
        assert_eq!(res, Some(Ok(99)));
        // Worker outer in 0..3, inner in 0..2: sum (outer + inner + 1) = (1+2)+(2+3)+(3+4) = 15.
        // Caller nested dispatch: 100 + 101 = 201.
        assert_eq!(nested_total.load(Ordering::Relaxed), 216);
    }

    #[test]
    fn dispatch_concurrent_reduction_and_zero_worker_fallback() {
        for extra in [0usize, 3usize] {
            let pool = OverlappedWorkerPool::new("hal-test", extra);
            assert_eq!(pool.num_extra_workers(), extra);
            for iter in 0..200usize {
                let n = (iter % 17) + 1;
                let sums: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                pool.dispatch(n, &|idx| {
                    sums[idx].fetch_add(idx + iter + 1, Ordering::Relaxed);
                });
                for (i, s) in sums.iter().enumerate() {
                    assert_eq!(s.load(Ordering::Relaxed), i + iter + 1);
                }
            }
            pool.dispatch(0, &|_| panic!("must not run on empty dispatch"));
        }
    }

    #[test]
    fn dispatch_overlapped_overlap_error_and_panic_safety() {
        let pool = OverlappedWorkerPool::new("hal-overlap-test", 3);
        assert!(pool.num_extra_workers() > 0);

        // 1. Concurrent overlap between worker items and caller_task.
        let worker_started = AtomicBool::new(false);
        let caller_entered = AtomicBool::new(false);
        let overlapped = AtomicBool::new(false);
        let done_count = AtomicUsize::new(0);
        let res: Option<Result<usize, &'static str>> = pool.dispatch_overlapped(
            6,
            &|_| {
                worker_started.store(true, Ordering::Release);
                let deadline = Instant::now() + Duration::from_millis(500);
                while !caller_entered.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                if caller_entered.load(Ordering::Acquire) {
                    overlapped.store(true, Ordering::Release);
                }
                done_count.fetch_add(1, Ordering::Relaxed);
            },
            &|| false,
            || {
                caller_entered.store(true, Ordering::Release);
                let deadline = Instant::now() + Duration::from_millis(500);
                while !worker_started.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                Ok(42usize)
            },
        );
        assert_eq!(res, Some(Ok(42)));
        assert_eq!(done_count.load(Ordering::Relaxed), 6);
        assert!(overlapped.load(Ordering::Acquire), "expected worker and caller to overlap");

        // 2. Empty work runs caller_task directly.
        let empty_res: Option<Result<usize, &'static str>> = pool.dispatch_overlapped(
            0,
            &|_| panic!("must not execute worker item when total_items == 0"),
            &|| true,
            || Ok(7usize),
        );
        assert_eq!(empty_res, Some(Ok(7)));

        // 3. Caller Err aborts early and still returns Err after joining workers.
        let aborted_res: Option<Result<(), &'static str>> = pool.dispatch_overlapped(
            4,
            &|_| {
                done_count.fetch_add(1, Ordering::Relaxed);
            },
            &|| false,
            || Err("caller err"),
        );
        assert_eq!(aborted_res, Some(Err("caller err")));

        // 4. Caller panic joins all active workers before unwinding (synchronized deterministically).
        let worker_entered = Arc::new(AtomicBool::new(false));
        let worker_finished = Arc::new(AtomicBool::new(false));
        let we = Arc::clone(&worker_entered);
        let wf = Arc::clone(&worker_finished);
        let caught = catch_unwind(AssertUnwindSafe(|| {
            let _: Option<Result<(), &'static str>> = pool.dispatch_overlapped(
                2,
                &|_| {
                    we.store(true, Ordering::Release);
                    std::thread::sleep(Duration::from_millis(15));
                    wf.store(true, Ordering::Release);
                },
                &|| false,
                || -> Result<(), &'static str> {
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while !worker_entered.load(Ordering::Acquire) && Instant::now() < deadline {
                        std::thread::yield_now();
                    }
                    assert!(
                        worker_entered.load(Ordering::Acquire),
                        "expected worker to enter job before caller panic"
                    );
                    panic!("caller boom")
                },
            );
        }));
        assert!(caught.is_err());
        assert!(
            worker_finished.load(Ordering::Acquire),
            "JoinGuard must wait for active workers before unwinding"
        );

        // 5. Worker panic propagates safely and leaves pool reusable.
        let worker_panic = catch_unwind(AssertUnwindSafe(|| {
            let _: Option<Result<(), &'static str>> = pool.dispatch_overlapped(
                4,
                &|idx| {
                    if idx == 0 {
                        panic!("worker boom");
                    }
                },
                &|| false,
                || Ok(()),
            );
        }));
        assert!(worker_panic.is_err());

        let after_sum = AtomicUsize::new(0);
        pool.dispatch(5, &|idx| {
            after_sum.fetch_add(idx + 1, Ordering::Relaxed);
        });
        assert_eq!(after_sum.load(Ordering::Relaxed), 15);

        // 6. Zero-worker fallback enforces strict serial order (skips caller on worker error).
        let serial_pool = OverlappedWorkerPool::new("hal-serial-test", 0);
        assert_eq!(serial_pool.num_extra_workers(), 0);
        let err_flag = AtomicBool::new(false);
        let caller_ran = AtomicBool::new(false);
        let skipped: Option<Result<(), &'static str>> = serial_pool.dispatch_overlapped(
            3,
            &|idx| {
                if idx == 1 {
                    err_flag.store(true, Ordering::Release);
                }
            },
            &|| err_flag.load(Ordering::Acquire),
            || {
                caller_ran.store(true, Ordering::Release);
                Ok(())
            },
        );
        assert!(skipped.is_none());
        assert!(!caller_ran.load(Ordering::Acquire));
    }

    #[test]
    fn dispatch_worker_panic_propagates_and_pool_recovers() {
        let pool = OverlappedWorkerPool::new("hal-panic-test", 2);
        let caught = catch_unwind(AssertUnwindSafe(|| {
            pool.dispatch(8, &|idx| {
                if idx == 3 {
                    panic!("dispatch worker boom");
                }
            });
        }));
        assert!(caught.is_err());

        let count = AtomicUsize::new(0);
        pool.dispatch(4, &|_| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn overlapped_pool_restores_qos_before_completion_across_normal_cancel_and_panic() {
        use crate::runtime::thread_pool::qos_test_normal_guard;
        use std::sync::Barrier;

        let _normal = qos_test_normal_guard();
        let pool = OverlappedWorkerPool::new("hal-qos-test", 2);
        assert_eq!(pool.num_extra_workers(), 2);
        assert_eq!(current_thread_qos(), ThreadQosClass::Foreground);

        let install_hook = |p: &OverlappedWorkerPool| {
            let log = Arc::new(Mutex::new(Vec::new()));
            let log_cb = Arc::clone(&log);
            *p.inner
                .post_restore_hook
                .lock()
                .unwrap_or_else(|e| e.into_inner()) =
                Some(Arc::new(move |qos| log_cb.lock().unwrap_or_else(|e| e.into_inner()).push(qos)));
            log
        };

        // 1. Normal completion (dispatch_overlapped under Utility), NO follow-up foreground dispatch.
        let post_ov = install_hook(&pool);
        let b_ov = Barrier::new(3);
        let worker_obs = Mutex::new(Vec::new());
        let mut caller_obs = None;
        {
            let _bg = scoped_thread_qos(ThreadQosClass::Utility);
            let res: Option<Result<(), &'static str>> = pool.dispatch_overlapped(
                2,
                &|_| {
                    worker_obs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(current_thread_qos());
                    b_ov.wait();
                },
                &|| false,
                || {
                    caller_obs = Some(current_thread_qos());
                    b_ov.wait();
                    Ok(())
                },
            );
            assert_eq!(res, Some(Ok(())));
        }
        assert_eq!(caller_obs, Some(ThreadQosClass::Utility));
        assert_eq!(
            worker_obs.into_inner().unwrap_or_else(|e| e.into_inner()),
            vec![ThreadQosClass::Utility; 2]
        );
        assert_eq!(
            post_ov.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            vec![ThreadQosClass::Foreground; 2]
        );

        // 2. Normal completion (plain dispatch under Utility), NO follow-up foreground dispatch.
        let post_d = install_hook(&pool);
        let b_d = Barrier::new(3);
        let obs_d = Mutex::new(Vec::new());
        {
            let _bg = scoped_thread_qos(ThreadQosClass::Utility);
            pool.dispatch(3, &|_| {
                obs_d
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(current_thread_qos());
                b_d.wait();
            });
        }
        assert_eq!(
            obs_d.into_inner().unwrap_or_else(|e| e.into_inner()),
            vec![ThreadQosClass::Utility; 3]
        );
        assert_eq!(
            post_d.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            vec![ThreadQosClass::Foreground; 2]
        );

        // 3. Cancellation / early-exit path (caller returns Err -> aborted = true).
        //    Only items 0..2 synchronize on the 3-party barrier so a fast worker grabbing
        //    items 2..4 before observing `aborted` can never re-enter `b_cancel`.
        let post_cancel = install_hook(&pool);
        let b_cancel = Barrier::new(3);
        let cancel_obs = Mutex::new(Vec::new());
        {
            let _bg = scoped_thread_qos(ThreadQosClass::Utility);
            let res: Option<Result<(), &'static str>> = pool.dispatch_overlapped(
                4,
                &|idx| {
                    if idx < 2 {
                        cancel_obs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(current_thread_qos());
                        b_cancel.wait();
                    }
                },
                &|| false,
                || {
                    b_cancel.wait();
                    Err("cancelled")
                },
            );
            assert_eq!(res, Some(Err("cancelled")));
        }
        assert_eq!(
            cancel_obs.into_inner().unwrap_or_else(|e| e.into_inner()),
            vec![ThreadQosClass::Utility; 2]
        );
        assert_eq!(
            post_cancel.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            vec![ThreadQosClass::Foreground; 2]
        );

        // 4. Panic inside worker task: both workers restore Foreground before ActiveGuard drops.
        let post_panic = install_hook(&pool);
        let b_panic = Barrier::new(3);
        let caught = catch_unwind(AssertUnwindSafe(|| {
            let _bg = scoped_thread_qos(ThreadQosClass::Utility);
            let _: Option<Result<(), &'static str>> = pool.dispatch_overlapped(
                2,
                &|idx| {
                    b_panic.wait();
                    if idx == 0 {
                        panic!("qos overlapped worker boom");
                    }
                },
                &|| false,
                || {
                    b_panic.wait();
                    Ok(())
                },
            );
        }));
        assert!(caught.is_err());
        assert_eq!(current_thread_qos(), ThreadQosClass::Foreground);
        assert_eq!(
            post_panic.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            vec![ThreadQosClass::Foreground; 2]
        );
    }

    #[test]
    fn overlapped_pool_baseline_query_failure_skips_native_mutation_and_restores_tls() {
        use crate::runtime::thread_pool::ScopedQosBaselineFailGuard;
        use std::sync::Barrier;

        let pool = OverlappedWorkerPool::new("hal-qos-fail-test", 2);
        assert_eq!(pool.num_extra_workers(), 2);

        #[cfg(target_vendor = "apple")]
        let orig_native = {
            use crate::runtime::thread_pool::{qos_test_normal_guard, query_apple_thread_qos};
            use std::collections::HashMap;
            let _normal = qos_test_normal_guard();
            let mu = Mutex::new(HashMap::new());
            let b = Barrier::new(3);
            let _ = pool.dispatch_overlapped(
                2,
                &|_| {
                    mu.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(std::thread::current().id(), query_apple_thread_qos());
                    b.wait();
                },
                &|| false,
                || -> Result<(), ()> {
                    b.wait();
                    Ok(())
                },
            );
            let map = mu.into_inner().unwrap_or_else(|e| e.into_inner());
            assert_eq!(map.len(), 2);
            map
        };

        let fail = ScopedQosBaselineFailGuard::inject_failure();
        let post_tls = Arc::new(Mutex::new(Vec::new()));
        let post_tls_cb = Arc::clone(&post_tls);
        #[cfg(target_vendor = "apple")]
        let post_native = Arc::new(Mutex::new(std::collections::HashMap::new()));
        #[cfg(target_vendor = "apple")]
        let post_native_cb = Arc::clone(&post_native);
        *pool
            .inner
            .post_restore_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(move |qos| {
            post_tls_cb
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(qos);
            #[cfg(target_vendor = "apple")]
            post_native_cb
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(
                    std::thread::current().id(),
                    crate::runtime::thread_pool::query_apple_thread_qos(),
                );
        }));

        let in_task_tls = Mutex::new(Vec::new());
        let in_task_writes = Mutex::new(Vec::new());
        #[cfg(target_vendor = "apple")]
        let in_task_native = Mutex::new(std::collections::HashMap::new());
        let b = Barrier::new(3);
        {
            let _bg = scoped_thread_qos(ThreadQosClass::Utility);
            let res: Option<Result<(), ()>> = pool.dispatch_overlapped(
                2,
                &|_| {
                    in_task_tls
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(current_thread_qos());
                    in_task_writes
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(fail.native_writes());
                    #[cfg(target_vendor = "apple")]
                    in_task_native
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(
                            std::thread::current().id(),
                            crate::runtime::thread_pool::query_apple_thread_qos(),
                        );
                    b.wait();
                },
                &|| false,
                || {
                    b.wait();
                    Ok(())
                },
            );
            assert_eq!(res, Some(Ok(())));
        }

        assert_eq!(fail.native_writes(), 0);
        assert_eq!(current_thread_qos(), ThreadQosClass::Foreground);
        assert_eq!(
            in_task_tls.into_inner().unwrap_or_else(|e| e.into_inner()),
            vec![ThreadQosClass::Utility; 2]
        );
        assert_eq!(
            in_task_writes
                .into_inner()
                .unwrap_or_else(|e| e.into_inner()),
            vec![0usize; 2]
        );
        assert_eq!(
            post_tls.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            vec![ThreadQosClass::Foreground; 2]
        );

        #[cfg(target_vendor = "apple")]
        {
            let in_map = in_task_native
                .into_inner()
                .unwrap_or_else(|e| e.into_inner());
            let post_map = post_native.lock().unwrap_or_else(|e| e.into_inner()).clone();
            assert_eq!(in_map.len(), 2);
            assert_eq!(post_map.len(), 2);
            for (tid, orig_opt) in &orig_native {
                let (oq, orel) = orig_opt.expect("orig worker native qos ok");
                let (iq, irel) = in_map[tid].expect("in-task worker native qos ok");
                assert_eq!(iq as u32, oq as u32);
                assert_eq!(irel, orel);
                let (rq, rrel) = post_map[tid].expect("post-restore worker native qos ok");
                assert_eq!(rq as u32, oq as u32);
                assert_eq!(rrel, orel);
            }
        }
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn apple_overlapped_worker_restores_own_baseline_before_completion() {
        use crate::runtime::thread_pool::{qos_test_normal_guard, query_apple_thread_qos};
        use std::collections::HashMap;
        use std::sync::Barrier;

        type QosMap = HashMap<std::thread::ThreadId, Option<(libc::qos_class_t, libc::c_int)>>;

        let _normal = qos_test_normal_guard();
        let pool = OverlappedWorkerPool::new("hal-apple-qos-test", 2);
        assert_eq!(pool.num_extra_workers(), 2);

        let install_native_hook = |p: &OverlappedWorkerPool| {
            let map: Arc<Mutex<QosMap>> = Arc::new(Mutex::new(HashMap::new()));
            let map_cb = Arc::clone(&map);
            *p.inner
                .post_restore_hook
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(move |_| {
                map_cb
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(std::thread::current().id(), query_apple_thread_qos());
            }));
            map
        };

        let assert_switched_and_restored =
            |label: &str, orig_map: &QosMap, util_map: &QosMap, restored_map: &QosMap| {
                assert_eq!(util_map.len(), 2, "{label}: util_map len");
                assert_eq!(restored_map.len(), 2, "{label}: restored_map len");
                for (tid, orig_opt) in orig_map {
                    let (orig_q, orig_rel) =
                        orig_opt.expect("orig pthread_get_qos_class_np ok");
                    let (util_q, util_rel) = util_map
                        .get(tid)
                        .copied()
                        .flatten()
                        .expect("util pthread_get_qos_class_np ok");
                    assert_eq!(
                        util_q as u32,
                        libc::qos_class_t::QOS_CLASS_UTILITY as u32,
                        "{label}: worker must switch to UTILITY"
                    );
                    assert_eq!(util_rel, 0, "{label}: UTILITY rel_prio");
                    let (rest_q, rest_rel) = restored_map
                        .get(tid)
                        .copied()
                        .flatten()
                        .expect("restored pthread_get_qos_class_np ok");
                    assert_eq!(
                        rest_q as u32, orig_q as u32,
                        "{label}: worker must restore own baseline class"
                    );
                    assert_eq!(
                        rest_rel, orig_rel,
                        "{label}: worker must restore own baseline rel_prio"
                    );
                }
            };

        // Capture each worker's initial native baseline before any Utility dispatch.
        let orig_mu: Mutex<QosMap> = Mutex::new(HashMap::new());
        let b1 = Barrier::new(3);
        let _ = pool.dispatch_overlapped(
            2,
            &|_| {
                orig_mu
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(std::thread::current().id(), query_apple_thread_qos());
                b1.wait();
            },
            &|| false,
            || -> Result<(), ()> {
                b1.wait();
                Ok(())
            },
        );
        let orig_map = orig_mu.into_inner().unwrap_or_else(|e| e.into_inner());
        assert_eq!(orig_map.len(), 2);

        // 1. Normal completion under Utility, NO subsequent foreground dispatch.
        let restored_normal = install_native_hook(&pool);
        let util_normal: Mutex<QosMap> = Mutex::new(HashMap::new());
        let b2 = Barrier::new(3);
        {
            let _u = scoped_thread_qos(ThreadQosClass::Utility);
            let _ = pool.dispatch_overlapped(
                2,
                &|_| {
                    util_normal
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(std::thread::current().id(), query_apple_thread_qos());
                    b2.wait();
                },
                &|| false,
                || -> Result<(), ()> {
                    b2.wait();
                    Ok(())
                },
            );
        }
        assert_switched_and_restored(
            "normal",
            &orig_map,
            &util_normal.into_inner().unwrap_or_else(|e| e.into_inner()),
            &restored_normal
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        );

        // 2. Cancellation / early-exit path (caller returns Err -> aborted = true).
        let restored_cancel = install_native_hook(&pool);
        let util_cancel: Mutex<QosMap> = Mutex::new(HashMap::new());
        let b_cancel = Barrier::new(3);
        {
            let _u = scoped_thread_qos(ThreadQosClass::Utility);
            let res: Option<Result<(), &'static str>> = pool.dispatch_overlapped(
                4,
                &|idx| {
                    if idx < 2 {
                        util_cancel
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(std::thread::current().id(), query_apple_thread_qos());
                        b_cancel.wait();
                    }
                },
                &|| false,
                || {
                    b_cancel.wait();
                    Err("cancelled")
                },
            );
            assert_eq!(res, Some(Err("cancelled")));
        }
        assert_switched_and_restored(
            "cancel",
            &orig_map,
            &util_cancel.into_inner().unwrap_or_else(|e| e.into_inner()),
            &restored_cancel
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        );

        // 3. Panic inside worker task: panicking worker switches to UTILITY(0), then restores own baseline.
        let restored_panic = install_native_hook(&pool);
        let util_panic: Mutex<QosMap> = Mutex::new(HashMap::new());
        let b_panic = Barrier::new(3);
        let caught = catch_unwind(AssertUnwindSafe(|| {
            let _u = scoped_thread_qos(ThreadQosClass::Utility);
            let _: Option<Result<(), &'static str>> = pool.dispatch_overlapped(
                2,
                &|idx| {
                    util_panic
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(std::thread::current().id(), query_apple_thread_qos());
                    b_panic.wait();
                    if idx == 0 {
                        panic!("apple overlapped qos worker boom");
                    }
                },
                &|| false,
                || {
                    b_panic.wait();
                    Ok(())
                },
            );
        }));
        assert!(caught.is_err());
        assert_switched_and_restored(
            "panic",
            &orig_map,
            &util_panic.into_inner().unwrap_or_else(|e| e.into_inner()),
            &restored_panic
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        );
    }
}
