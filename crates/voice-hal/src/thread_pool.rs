//! Cluster-aware affinity-pinned low-latency thread pool (`ClusterThreadPool`).
//!
//! Designed for Voice inference hot loops (e.g. 5-layer Code Predictor 15 steps/frame):
//! - Pins each worker thread to a specific physical core in the selected CPU cluster via
//!   `sched_setaffinity` (automatically excluding little efficiency cores).
//! - Uses a lightweight atomic epoch + bounded spin-then-condvar wakeup to minimize
//!   barrier latency on short GEMV / TinyGEMM dispatches while sleeping cleanly between
//!   utterances for audiobook battery life.

use std::cell::{Cell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::topology::DeviceProfile;

thread_local! {
    // Identity only. The pointer is never dereferenced.
    static ACTIVE_POOL: Cell<*const SharedPool> = const { Cell::new(std::ptr::null()) };
}

fn in_callback(pool: &SharedPool, f: impl FnOnce()) {
    struct Reset(*const SharedPool);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE_POOL.set(self.0);
        }
    }
    let _reset = Reset(ACTIVE_POOL.replace(pool));
    f();
}

/// Default active spin iterations (~12k pause cycles ≈ 25–50 µs on mobile ARM64 CPUs)
/// keeping intra-layer matmul barriers lock-free while still parking rapidly when idle.
/// Can be tuned per-pool programmatically via `set_spin_iters(...)`.
const DEFAULT_SPIN_ITERS: usize = 12_000;

#[inline]
fn pack_dispatch_state(epoch: u64, active_workers: usize) -> u64 {
    (epoch << 16) | ((active_workers as u64) & 0xFFFF)
}

#[inline]
fn unpack_dispatch_state(state: u64) -> (u64, usize) {
    (state >> 16, (state & 0xFFFF) as usize)
}

/// Execution cluster role for worker affinity selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterRole {
    /// Steady-state Perf cluster (e.g. 6×Perf on SM8750) for cool Batch=4 AR decoding.
    PerfSteady,
    /// Prime cluster (e.g. 2×Prime on SM8750) for burst Prefill / TTFA.
    PrimeBurst,
    /// Dedicated cores for asynchronous Code2Wav Vocoder overlapping AR.
    VocoderAsync,
    /// All non-little cores (e.g. Prime + Perf combined).
    AllNonLittle,
}

/// Attempt to pin the current OS thread to a single logical CPU core ID.
/// Returns `true` if `sched_setaffinity` succeeded.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn pin_current_thread_to_core(core_id: usize) -> bool {
    // Safety: standard Linux/Android `cpu_set_t` and `sched_setaffinity(0, ...)` call.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        if core_id >= libc::CPU_SETSIZE as usize {
            return false;
        }
        libc::CPU_SET(core_id, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn pin_current_thread_to_core(_core_id: usize) -> bool {
    false
}

/// Attempt to pin the current OS thread to a cluster bitmask of CPU IDs (cooperative with
/// Linux EAS / Qualcomm WALT / `core_ctl`, letting the OS migrate within the allowed big cluster).
/// Returns `true` if `sched_setaffinity` succeeded.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn pin_current_thread_to_mask(core_ids: &[usize]) -> bool {
    if core_ids.is_empty() {
        return false;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        let mut count = 0usize;
        for &core_id in core_ids {
            if core_id >= libc::CPU_SETSIZE as usize {
                return false;
            }
            libc::CPU_SET(core_id, &mut set);
            count += 1;
        }
        if count == 0 {
            return false;
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn pin_current_thread_to_mask(_core_ids: &[usize]) -> bool {
    false
}

/// Return current thread's OS TID (for Android ADPF `APerformanceHint_createSession`).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn current_thread_tid() -> i32 {
    unsafe { libc::syscall(libc::SYS_gettid) as i32 }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn current_thread_tid() -> i32 {
    0
}

/// Read back the current thread's CPU affinity mask on Linux/Android (for verification).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn current_thread_affinity() -> Vec<usize> {
    let mut out = Vec::new();
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
            for cpu in 0..(libc::CPU_SETSIZE as usize) {
                if libc::CPU_ISSET(cpu, &set) {
                    out.push(cpu);
                }
            }
        }
    }
    out
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn current_thread_affinity() -> Vec<usize> {
    Vec::new()
}

type JobFn = unsafe fn(*const (), usize, usize);

#[repr(align(64))]
struct CachePadded<T>(T);

struct JobDesc {
    func: Option<JobFn>,
    ctx: *const (),
    total_items: usize,
    grain: usize,
    active_workers: usize,
}

struct SharedPool {
    /// Packed `(epoch << 16) | active_workers` published atomically by caller.
    /// Inactive workers (`worker_id >= active_workers`) skip `job` completely and park at 0% CPU.
    dispatch_state: CachePadded<AtomicU64>,
    /// Set to `true` by `Drop` prior to bumping `dispatch_state`.
    shutdown: CachePadded<AtomicBool>,
    /// Count of active background workers that have completed the current epoch.
    done_count: CachePadded<AtomicUsize>,
    /// Count of background workers currently parked (or entering park) on `wake_cv`.
    parked_workers: CachePadded<AtomicUsize>,
    /// Bitmask of parked background workers (`bit w` set iff worker `w` is parked; avoids waking
    /// inactive capped workers when `active_workers < n_threads`).
    parked_mask: CachePadded<AtomicU64>,
    /// Diagnostic counter of cold-path `Mutex+Condvar` wakeups performed by callers.
    cold_wakeups: CachePadded<AtomicUsize>,
    /// Lock-free job descriptor synchronized by `dispatch_state` (caller->active workers) and `done_count` (active workers->caller).
    job: UnsafeCell<JobDesc>,
    affinity_failures: AtomicUsize,
    failed: AtomicBool,
    panic_payloads: Mutex<Vec<Box<dyn std::any::Any + Send>>>,
    /// Cold-path sleep lock/condvar; untouched during active bursts when no active worker is parked.
    park_lock: Mutex<()>,
    wake_cv: Condvar,
    /// Dynamic spin-loop pause iterations before parking (`0` for Eco zero-spin sleep).
    spin_iters: AtomicUsize,
    /// Dynamic cap on active workers per `parallel_for` (0 or >= total = uncapped).
    max_active_workers: AtomicUsize,
    /// Number of physical CPUs in the current cooperative `affinity_mask`.
    /// Enforced in `parallel_for` so `active_threads <= mask_core_count` ALWAYS (zero oversubscription!).
    mask_core_count: AtomicUsize,
    /// Cooperative cluster affinity mask + version epoch (allows live Full <-> PerfEco switch).
    affinity_mask: Mutex<Vec<usize>>,
    mask_epoch: AtomicUsize,
    /// Registered OS thread IDs (for Android ADPF `APerformanceHintManager`).
    worker_tids: Mutex<Vec<i32>>,
}

// Safety: `job` is mutated exclusively by the serialized caller while all background workers
// have acknowledged the previous epoch (`done_count == num_bg`) and before publishing the next
// `epoch` (`SeqCst`). Workers only read `job` after observing the new `epoch` (`Acquire`/`SeqCst`)
// and before incrementing `done_count` (`Release`).
unsafe impl Send for SharedPool {}
unsafe impl Sync for SharedPool {}

struct DispatchGuard<'a>(&'a AtomicBool);

impl Drop for DispatchGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct EpochWaitGuard<'a> {
    shared: &'a SharedPool,
    expected_done: usize,
}

impl Drop for EpochWaitGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        let mut spins = 0usize;
        let max_spins = self.shared.spin_iters.load(Ordering::Relaxed);
        while self.shared.done_count.0.load(Ordering::Acquire) < self.expected_done {
            if spins < max_spins {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
    }
}

/// RAII guard temporarily capping active workers on a unified `ClusterThreadPool`
/// (e.g., capping `Batch=4` Q4 TinyGEMM to 4 workers while letting `Code2Wav` use all workers).
pub struct WorkerCapGuard<'a> {
    shared: &'a SharedPool,
    prev: usize,
}

impl Drop for WorkerCapGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.shared
            .max_active_workers
            .store(self.prev, Ordering::Release);
    }
}

struct WorkerDoneGuard<'a>(&'a AtomicUsize);

impl Drop for WorkerDoneGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

/// Short lock-free spin budget for [`TeamBarrier::wait`] (~8–15 µs) covering uncontended
/// per-layer serial phases (RMSNorm/RoPE/quantize) with zero syscall overhead before falling
/// back to a genuine kernel `Condvar` sleep (avoiding infinite `yield_now()` busy-burn on
/// exclusively pinned cores when a sibling is OS-preempted).
const TEAM_BARRIER_SPIN_ITERS: usize = 1_024;

/// Reusable generation barrier (lock-free spin fast path with `Condvar` slow-path parking) for
/// [`ClusterThreadPool::run_team`].
///
/// Allows multi-layer CPU loops to synchronize across phases inside a single team dispatch
/// without re-entering the pool dispatcher between operators. Automatically wakes all waiting
/// siblings if any worker panics so unwinding never deadlocks.
pub struct TeamBarrier {
    parties: usize,
    arrived: CachePadded<AtomicUsize>,
    generation: CachePadded<AtomicUsize>,
    poisoned: CachePadded<AtomicBool>,
    waiters: CachePadded<AtomicUsize>,
    park_lock: Mutex<()>,
    park_cv: Condvar,
}

impl TeamBarrier {
    fn new(parties: usize) -> Self {
        Self {
            parties: parties.max(1),
            arrived: CachePadded(AtomicUsize::new(0)),
            generation: CachePadded(AtomicUsize::new(0)),
            poisoned: CachePadded(AtomicBool::new(false)),
            waiters: CachePadded(AtomicUsize::new(0)),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
        }
    }

    fn poison(&self) {
        self.poisoned.0.store(true, Ordering::SeqCst);
        if self.waiters.0.load(Ordering::SeqCst) > 0 {
            let _guard = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.park_cv.notify_all();
        }
    }

    /// Wait for all team members to reach this barrier. Returns `false` if a sibling panicked.
    #[inline]
    pub fn wait(&self) -> bool {
        if self.parties <= 1 {
            return !self.poisoned.0.load(Ordering::Acquire);
        }
        let gen = self.generation.0.load(Ordering::Acquire);
        if self.arrived.0.fetch_add(1, Ordering::AcqRel) + 1 == self.parties {
            self.arrived.0.store(0, Ordering::Relaxed);
            self.generation
                .0
                .store(gen.wrapping_add(1), Ordering::SeqCst);
            if self.waiters.0.load(Ordering::SeqCst) > 0 {
                let _guard = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
                self.park_cv.notify_all();
            }
            return !self.poisoned.0.load(Ordering::Acquire);
        }
        for _ in 0..TEAM_BARRIER_SPIN_ITERS {
            if self.generation.0.load(Ordering::Acquire) != gen {
                return !self.poisoned.0.load(Ordering::Acquire);
            }
            if self.poisoned.0.load(Ordering::Acquire) {
                return false;
            }
            std::hint::spin_loop();
        }
        // Slow path: park in the kernel instead of burning 100% CPU in an infinite `yield_now()`
        // loop on exclusively pinned cores. Uses SeqCst Dekker pairing with `generation`/`poisoned`
        // so no wakeup can be missed.
        let mut guard = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters.0.fetch_add(1, Ordering::SeqCst);
        while self.generation.0.load(Ordering::SeqCst) == gen
            && !self.poisoned.0.load(Ordering::SeqCst)
        {
            guard = self.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        self.waiters.0.fetch_sub(1, Ordering::SeqCst);
        !self.poisoned.0.load(Ordering::Acquire)
    }
}

/// Persistent affinity-pinned worker pool for a specific CPU cluster.
pub struct ClusterThreadPool {
    role: ClusterRole,
    core_ids: Vec<usize>,
    shared: Arc<SharedPool>,
    workers: Vec<JoinHandle<()>>,
    /// Lock-free atomic caller serialization flag so concurrent callers never race.
    dispatch_busy: CachePadded<AtomicBool>,
}

/// Assigns `worker_id` (0 = caller, 1.. = background workers) a distinct physical core slot
/// within `mask` (`mask[worker_id % mask.len()]`) to prevent Android EAS from energy-packing
/// multiple barrier-synchronized spin workers onto the same CPU core (which causes 5-6x
/// lock-holder preemption stalls). Falls back to the full `mask` if single-core pinning fails.
fn pin_worker_slot_in_mask(worker_id: usize, mask: &[usize]) -> bool {
    if mask.is_empty() {
        return false;
    }
    let slot = mask[worker_id % mask.len()];
    if pin_current_thread_to_mask(&[slot]) {
        return true;
    }
    pin_current_thread_to_mask(mask)
}

impl ClusterThreadPool {
    /// Build a pool sized and masked according to `DeviceProfile` and `ClusterRole`.
    /// Uses cooperative cluster-bitmask affinity intersected with live `Cpus_allowed` so the
    /// OS scheduler can migrate across healthy cores inside the allowed big cluster.
    pub fn for_role(
        profile: &DeviceProfile,
        role: ClusterRole,
        max_threads: Option<usize>,
    ) -> Self {
        let mut cores = match role {
            ClusterRole::PerfSteady => profile.cooperative_mask(true),
            ClusterRole::PrimeBurst => {
                let allowed = DeviceProfile::live_allowed_cpus();
                let prime = profile.prime_cores();
                if allowed.is_empty() {
                    prime
                } else {
                    let f: Vec<usize> = prime.into_iter().filter(|c| allowed.contains(c)).collect();
                    if f.is_empty() {
                        profile.cooperative_mask_with_allowed(false, &allowed)
                    } else {
                        f
                    }
                }
            }
            ClusterRole::VocoderAsync => {
                let allowed = DeviceProfile::live_allowed_cpus();
                let voc = profile.vocoder_worker_cores();
                if allowed.is_empty() {
                    voc
                } else {
                    let f: Vec<usize> = voc.into_iter().filter(|c| allowed.contains(c)).collect();
                    if f.is_empty() {
                        profile.cooperative_mask_with_allowed(false, &allowed)
                    } else {
                        f
                    }
                }
            }
            ClusterRole::AllNonLittle => profile.cooperative_mask(false),
        };
        if let Some(limit) = max_threads {
            cores.truncate(limit.max(1));
        }
        if cores.is_empty() {
            cores.push(0);
        }
        Self::with_cores(role, cores)
    }

    /// Build a unified pool with `num_threads` workers sharing a cooperative cluster bitmask
    /// `affinity_mask` (all workers can run on any core in `affinity_mask`).
    pub fn with_cluster_mask(
        role: ClusterRole,
        num_threads: usize,
        affinity_mask: Vec<usize>,
        spin_iters: usize,
    ) -> Self {
        let mask = if affinity_mask.is_empty() {
            vec![0]
        } else {
            affinity_mask
        };
        let count = num_threads.max(1);
        let core_ids: Vec<usize> = (0..count).map(|i| mask[i % mask.len()]).collect();
        Self::with_mask_and_spin(role, core_ids, mask, spin_iters)
    }

    /// Build a pool whose workers share the cluster bitmask of `core_ids`.
    pub fn with_cores(role: ClusterRole, core_ids: Vec<usize>) -> Self {
        Self::with_cores_and_spin(role, core_ids, DEFAULT_SPIN_ITERS)
    }

    fn with_cores_and_spin(role: ClusterRole, core_ids: Vec<usize>, spin_iters: usize) -> Self {
        let core_ids = if core_ids.is_empty() {
            vec![0]
        } else {
            core_ids
        };
        let mask = core_ids.clone();
        Self::with_mask_and_spin(role, core_ids, mask, spin_iters)
    }

    fn with_mask_and_spin(
        role: ClusterRole,
        core_ids: Vec<usize>,
        affinity_mask: Vec<usize>,
        spin_iters: usize,
    ) -> Self {
        assert!(
            core_ids.len() <= u16::MAX as usize,
            "ClusterThreadPool worker count {} exceeds 16-bit dispatch_state capacity",
            core_ids.len()
        );
        let num_bg = core_ids.len().saturating_sub(1);

        let mask_len = affinity_mask.len().max(1);
        let shared = Arc::new(SharedPool {
            dispatch_state: CachePadded(AtomicU64::new(0)),
            shutdown: CachePadded(AtomicBool::new(false)),
            done_count: CachePadded(AtomicUsize::new(0)),
            parked_workers: CachePadded(AtomicUsize::new(0)),
            parked_mask: CachePadded(AtomicU64::new(0)),
            cold_wakeups: CachePadded(AtomicUsize::new(0)),
            affinity_failures: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            panic_payloads: Mutex::new(Vec::new()),
            job: UnsafeCell::new(JobDesc {
                func: None,
                ctx: std::ptr::null(),
                total_items: 0,
                grain: 1,
                active_workers: 0,
            }),
            park_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
            spin_iters: AtomicUsize::new(spin_iters),
            max_active_workers: AtomicUsize::new(core_ids.len()),
            mask_core_count: AtomicUsize::new(mask_len),
            affinity_mask: Mutex::new(affinity_mask),
            mask_epoch: AtomicUsize::new(1),
            worker_tids: Mutex::new(Vec::with_capacity(num_bg)),
        });

        let mut workers = Vec::with_capacity(num_bg);
        for worker_idx in 0..num_bg {
            let core_id = core_ids[worker_idx + 1];
            let pool = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("voice-{role:?}-w{}", worker_idx + 1))
                .spawn(move || worker_loop(worker_idx + 1, core_id, pool))
                .expect("spawn voice worker thread");
            workers.push(handle);
        }

        Self {
            role,
            core_ids,
            shared,
            workers,
            dispatch_busy: CachePadded(AtomicBool::new(false)),
        }
    }

    pub fn role(&self) -> ClusterRole {
        self.role
    }

    pub fn num_threads(&self) -> usize {
        self.core_ids.len()
    }

    pub fn core_ids(&self) -> &[usize] {
        &self.core_ids
    }

    /// Snapshot of the live cooperative core mask (reflecting any `update_affinity_mask` calls).
    pub fn active_core_ids(&self) -> Vec<usize> {
        self.shared
            .affinity_mask
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Workers that could not pin and retained their inherited OS affinity.
    pub fn affinity_failures(&self) -> usize {
        self.shared.affinity_failures.load(Ordering::Relaxed)
    }

    fn check_health(&self) {
        assert!(
            !self.shared.failed.load(Ordering::Acquire),
            "voice worker pool poisoned by callback panic"
        );
    }

    /// Number of background workers currently parked in idle sleep.
    pub fn parked_workers(&self) -> usize {
        self.shared.parked_workers.0.load(Ordering::Acquire)
    }

    /// Total cold-path `Mutex+Condvar` wakeups issued by this pool (0 during active bursts).
    pub fn cold_wakeups(&self) -> usize {
        self.shared.cold_wakeups.0.load(Ordering::Relaxed)
    }

    /// Dynamically adjust spin iterations (`0` = zero busy-spin Eco mode for screen-off battery).
    pub fn set_spin_iters(&self, spin_iters: usize) {
        self.shared.spin_iters.store(spin_iters, Ordering::Release);
    }

    /// Pin the calling thread (worker 0) to its reserved exclusive slot `mask[0]`
    /// (falling back to the full cooperative cluster mask if slot 0 is temporarily unschedulable),
    /// matching background workers `1..N-1` on `mask[1..N-1]` so Android EAS cannot pack worker 0
    /// onto the same core as a spinning worker.
    pub fn pin_caller_slot(&self) -> bool {
        let mask = self
            .shared
            .affinity_mask
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        pin_worker_slot_in_mask(0, &mask)
    }

    /// Temporarily cap the number of active workers used by `parallel_for` (e.g., cap `Batch=4`
    /// Q4 TinyGEMM to 4 workers on a single 6–8 core unified pool without respawning threads).
    pub fn scoped_worker_cap(&self, max_workers: usize) -> WorkerCapGuard<'_> {
        let clamped = max_workers.clamp(1, self.core_ids.len());
        let prev = self
            .shared
            .max_active_workers
            .swap(clamped, Ordering::AcqRel);
        WorkerCapGuard {
            shared: &self.shared,
            prev,
        }
    }

    /// Live-update the cooperative cluster bitmask applied to all background workers (and caller)
    /// without destroying or respawning threads (e.g., Full Big `0-7` <-> Perf Eco `0-5`).
    pub fn update_affinity_mask(&self, new_mask: &[usize]) {
        if new_mask.is_empty() {
            return;
        }
        {
            let mut guard = self
                .shared
                .affinity_mask
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if *guard == new_mask {
                return;
            }
            guard.clear();
            guard.extend_from_slice(new_mask);
        }
        self.shared
            .mask_core_count
            .store(new_mask.len().max(1), Ordering::Release);
        self.shared.mask_epoch.fetch_add(1, Ordering::Release);
        let _ = pin_worker_slot_in_mask(0, new_mask);
    }

    /// Snapshot OS thread IDs of background workers (plus optionally the caller) for Android ADPF.
    pub fn worker_tids_with_caller(&self) -> Vec<i32> {
        let mut out = self
            .shared
            .worker_tids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let caller = current_thread_tid();
        if caller > 0 && !out.contains(&caller) {
            out.push(caller);
        }
        out
    }

    #[inline]
    fn acquire_dispatch_lock(&self) -> DispatchGuard<'_> {
        let mut spins = 0usize;
        while self
            .dispatch_busy
            .0
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            if spins < 1024 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
        DispatchGuard(&self.dispatch_busy.0)
    }

    /// Execute `f(start, end)` in parallel across `[0, total_items)` in multiples of `grain`.
    /// Same-pool recursion runs locally. A worker panic is resumed on the caller
    /// after the barrier, and subsequent dispatches panic before publishing work.
    /// Every chunk `[start, end)` satisfies `start % grain == 0` (ideal for KleidiAI `n_step` tiles!).
    pub fn parallel_for<F>(&self, total_items: usize, grain: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.check_health();
        if total_items == 0 {
            return;
        }
        let grain = grain.max(1);
        let n_threads = self.core_ids.len();
        let mask_cap = self.shared.mask_core_count.load(Ordering::Acquire).max(1);
        let worker_cap = self
            .shared
            .max_active_workers
            .load(Ordering::Acquire)
            .min(mask_cap)
            .clamp(1, n_threads);
        let total_tiles = total_items.div_ceil(grain);
        let active = ACTIVE_POOL.get();
        if std::ptr::eq(active, Arc::as_ptr(&self.shared))
            || n_threads <= 1
            || worker_cap <= 1
            || total_tiles <= 1
        {
            in_callback(&self.shared, || f(0, total_items));
            return;
        }

        let _dispatch_guard = if active.is_null() {
            self.acquire_dispatch_lock()
        } else if self
            .dispatch_busy
            .0
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            DispatchGuard(&self.dispatch_busy.0)
        } else {
            // A nested call must never block on an ancestor or a cross-pool cycle.
            in_callback(&self.shared, || f(0, total_items));
            return;
        };
        self.check_health(); // another caller may have failed while we waited
        let active_threads = worker_cap.min(total_tiles);

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
            let func = &*(ctx as *const F);
            func(start, end);
        }

        self.dispatch_epoch(
            trampoline::<F>,
            (&f as *const F) as *const (),
            total_items,
            grain,
            active_threads,
            || {
                if let Some((start, end)) = compute_slice(0, active_threads, total_items, grain) {
                    in_callback(&self.shared, || f(start, end));
                }
            },
        );
    }

    /// Shared lock-free epoch dispatch used by both [`parallel_for`] and [`run_team`].
    /// Caller MUST hold `dispatch_busy` and ensure `active_threads >= 2`.
    fn dispatch_epoch(
        &self,
        func: JobFn,
        ctx_ptr: *const (),
        total_items: usize,
        grain: usize,
        active_threads: usize,
        run_caller: impl FnOnce(),
    ) {
        let active_bg = active_threads - 1;
        // Safety: caller holds `_dispatch_guard`, and the previous epoch joined all active
        // background workers before returning. Inactive workers (`>= active_threads`) never read `job`.
        unsafe {
            let job = &mut *self.shared.job.get();
            job.func = Some(func);
            job.ctx = ctx_ptr;
            job.total_items = total_items;
            job.grain = grain;
            job.active_workers = active_threads;
        }

        self.shared.done_count.0.store(0, Ordering::Relaxed);
        let prev_epoch =
            unpack_dispatch_state(self.shared.dispatch_state.0.load(Ordering::Relaxed)).0;
        let next_epoch = prev_epoch.wrapping_add(1) & 0x0000_FFFF_FFFF_FFFF;
        let next_epoch = if next_epoch == 0 { 1 } else { next_epoch };
        // SeqCst pairs with worker's `parked_mask.fetch_or(..., SeqCst)` + `dispatch_state.load(SeqCst)`
        // to eliminate missed wakeups without taking any lock on the active hot path.
        self.shared
            .dispatch_state
            .0
            .store(pack_dispatch_state(next_epoch, active_threads), Ordering::SeqCst);

        // Cold-path wakeup ONLY if at least one ACTIVE worker (`1..active_threads`) is parked!
        // Inactive workers (`>= active_threads`) stay peacefully parked at 0% CPU.
        let need_wake = if active_threads <= 64 {
            let active_mask = if active_threads == 64 {
                !1u64
            } else {
                ((1u64 << active_threads) - 1) & !1u64
            };
            (self.shared.parked_mask.0.load(Ordering::SeqCst) & active_mask) != 0
        } else {
            self.shared.parked_workers.0.load(Ordering::SeqCst) > 0
        };
        if need_wake {
            self.shared.cold_wakeups.0.fetch_add(1, Ordering::Relaxed);
            let _guard = self.shared.park_lock.lock().expect("pool park lock");
            self.shared.wake_cv.notify_all();
        }

        // Wait guard guarantees all active background workers finish reading `ctx_ptr` before return/unwind.
        let _wait_guard = EpochWaitGuard {
            shared: &self.shared,
            expected_done: active_bg,
        };

        run_caller();
        drop(_wait_guard);
        if self.shared.failed.load(Ordering::Acquire) {
            let payload = self.shared.panic_payloads.lock().unwrap().remove(0);
            resume_unwind(payload);
        }
    }

    /// Execute `f(worker_id, num_workers, barrier)` once on each active worker inside a single
    /// persistent parallel region, avoiding per-operator pool dispatch overhead across multi-layer
    /// inference loops.
    ///
    /// # Barrier Contract
    /// All active workers MUST arrive at the exact same sequence of `barrier.wait()` calls.
    /// To exit early (e.g., on cancellation), have worker 0 publish a shared stop flag before a
    /// barrier and have every worker check that flag immediately after `barrier.wait()` returns.
    /// Returning from a subset of workers before a barrier will deadlock the remaining siblings
    /// (only panics automatically poison the barrier).
    ///
    /// Respects live `mask_core_count`, `max_active_workers`, and nested recursion safety.
    pub fn run_team<F>(&self, f: F)
    where
        F: Fn(usize, usize, &TeamBarrier) + Sync,
    {
        self.check_health();
        let active = ACTIVE_POOL.get();
        let n_threads = self.core_ids.len();
        if !active.is_null() || n_threads <= 1 {
            let barrier = TeamBarrier::new(1);
            in_callback(&self.shared, || f(0, 1, &barrier));
            return;
        }

        let _dispatch_guard = self.acquire_dispatch_lock();
        self.check_health();
        let mask_cap = self.shared.mask_core_count.load(Ordering::Acquire).max(1);
        let active_threads = self
            .shared
            .max_active_workers
            .load(Ordering::Acquire)
            .min(mask_cap)
            .clamp(1, n_threads);
        if active_threads <= 1 {
            let barrier = TeamBarrier::new(1);
            in_callback(&self.shared, || f(0, 1, &barrier));
            return;
        }

        let barrier = TeamBarrier::new(active_threads);

        struct TeamCtx<'a, F> {
            func: &'a F,
            barrier: &'a TeamBarrier,
            active_threads: usize,
        }
        struct PoisonOnPanic<'a>(&'a TeamBarrier, bool);
        impl Drop for PoisonOnPanic<'_> {
            fn drop(&mut self) {
                if !self.1 {
                    self.0.poison();
                }
            }
        }
        unsafe fn team_trampoline<F: Fn(usize, usize, &TeamBarrier) + Sync>(
            ctx: *const (),
            start: usize,
            _end: usize,
        ) {
            let c = &*(ctx as *const TeamCtx<'_, F>);
            let mut guard = PoisonOnPanic(c.barrier, false);
            (c.func)(start, c.active_threads, c.barrier);
            guard.1 = true;
        }

        let ctx = TeamCtx {
            func: &f,
            barrier: &barrier,
            active_threads,
        };
        self.dispatch_epoch(
            team_trampoline::<F>,
            (&ctx as *const TeamCtx<'_, F>) as *const (),
            active_threads,
            1,
            active_threads,
            || {
                let mut guard = PoisonOnPanic(&barrier, false);
                in_callback(&self.shared, || f(0, active_threads, &barrier));
                guard.1 = true;
            },
        );
    }

    /// Execute `f(chunk_start, subslice)` in parallel over disjoint mutable chunks of `slice`.
    ///
    /// Logical chunks have length `chunk_len` elements (e.g., `c_out` or `head_dim`), with
    /// `num_chunks = slice.len().div_ceil(chunk_len)`. Each worker receives a contiguous,
    /// non-overlapping `&mut [T]` covering `chunk_start..chunk_end` (`chunk_start * chunk_len`
    /// through `(chunk_end * chunk_len).min(slice.len())`), so a non-divisible trailing chunk
    /// is passed intact at the end of the final worker's subslice.
    ///
    /// Returns immediately without invoking `f` when `slice.is_empty()` or `chunk_len == 0`.
    pub fn parallel_chunks_mut<T: Send>(
        &self,
        slice: &mut [T],
        chunk_len: usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        self.check_health();
        if slice.is_empty() || chunk_len == 0 {
            return;
        }
        struct SendMutPtr<T>(*mut T);
        // Safety: `parallel_for` assigns strictly disjoint `[chunk_start, chunk_end)` ranges
        // across active workers and joins all workers before returning or unwinding.
        unsafe impl<T: Send> Sync for SendMutPtr<T> {}
        impl<T> SendMutPtr<T> {
            #[inline]
            fn as_ptr(&self) -> *mut T {
                self.0
            }
        }

        let len = slice.len();
        let num_chunks = len.div_ceil(chunk_len);
        let base = SendMutPtr(slice.as_mut_ptr());

        self.parallel_for(num_chunks, 1, |chunk_start, chunk_end| {
            let elem_start = chunk_start.saturating_mul(chunk_len);
            let elem_end = chunk_end.saturating_mul(chunk_len).min(len);
            let subslice = unsafe {
                // Safety: `chunk_start < chunk_end <= num_chunks` implies
                // `elem_start < elem_end <= len`, and each worker's range is disjoint.
                std::slice::from_raw_parts_mut(base.as_ptr().add(elem_start), elem_end - elem_start)
            };
            f(chunk_start, subslice);
        });
    }
}

impl Drop for ClusterThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.0.store(true, Ordering::SeqCst);
        let prev_epoch = unpack_dispatch_state(self.shared.dispatch_state.0.load(Ordering::Relaxed)).0;
        let next_epoch = prev_epoch.wrapping_add(1) & 0x0000_FFFF_FFFF_FFFF;
        self.shared.dispatch_state.0.store(
            pack_dispatch_state(next_epoch, self.core_ids.len()),
            Ordering::SeqCst,
        );
        {
            let _guard = self.shared.park_lock.lock().expect("pool shutdown lock");
            self.shared.wake_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[inline]
fn compute_slice(
    worker_id: usize,
    active_workers: usize,
    total_items: usize,
    grain: usize,
) -> Option<(usize, usize)> {
    if worker_id >= active_workers {
        return None;
    }
    let total_tiles = total_items.div_ceil(grain);
    let base_tiles = total_tiles / active_workers;
    let rem_tiles = total_tiles % active_workers;
    let start_tile = worker_id * base_tiles + worker_id.min(rem_tiles);
    let my_tiles = base_tiles + usize::from(worker_id < rem_tiles);
    if my_tiles == 0 {
        return None;
    }
    let start = start_tile * grain;
    let end = (start_tile + my_tiles)
        .saturating_mul(grain)
        .min(total_items);
    if start < end {
        Some((start, end))
    } else {
        None
    }
}

fn worker_loop(worker_id: usize, _core_id: usize, shared: Arc<SharedPool>) {
    let tid = current_thread_tid();
    if tid > 0 {
        let mut tids = shared
            .worker_tids
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tids.push(tid);
    }
    let mut applied_mask_epoch = shared.mask_epoch.load(Ordering::Acquire);
    {
        let mask = shared
            .affinity_mask
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if !pin_worker_slot_in_mask(worker_id, &mask) {
            shared.affinity_failures.fetch_add(1, Ordering::Relaxed);
        }
    }
    let my_bit: u64 = if worker_id < 64 { 1u64 << worker_id } else { 0 };
    let mut seen_epoch = 0u64;

    loop {
        // 1. Hot lock-free spin phase (dynamically configurable; 0 in Eco/sleep mode)
        let mut state = shared.dispatch_state.0.load(Ordering::Acquire);
        let (mut obs_epoch, mut obs_active) = unpack_dispatch_state(state);
        let mut need_work = obs_epoch != seen_epoch && worker_id < obs_active;

        if !need_work && obs_epoch == seen_epoch {
            let max_spins = shared.spin_iters.load(Ordering::Relaxed);
            for _ in 0..max_spins {
                std::hint::spin_loop();
                state = shared.dispatch_state.0.load(Ordering::Acquire);
                let (e, a) = unpack_dispatch_state(state);
                obs_epoch = e;
                obs_active = a;
                if obs_epoch != seen_epoch {
                    need_work = worker_id < obs_active;
                    break;
                }
            }
        }

        // 2. Cold park phase: either spin expired (idle) OR this worker is capped out
        // (`worker_id >= obs_active`, e.g., Eco 3-core mask on a 4-thread pool).
        // Capped workers immediately park at 0% CPU without touching `job` or `done_count`!
        if !need_work {
            seen_epoch = obs_epoch;
            let mut guard = shared.park_lock.lock().expect("worker park lock");
            if my_bit != 0 {
                shared.parked_mask.0.fetch_or(my_bit, Ordering::SeqCst);
            }
            shared.parked_workers.0.fetch_add(1, Ordering::SeqCst);
            loop {
                if shared.shutdown.0.load(Ordering::Acquire) {
                    break;
                }
                state = shared.dispatch_state.0.load(Ordering::SeqCst);
                let (e, a) = unpack_dispatch_state(state);
                obs_epoch = e;
                obs_active = a;
                if obs_epoch != seen_epoch {
                    if worker_id < obs_active {
                        break;
                    }
                    seen_epoch = obs_epoch;
                }
                guard = shared.wake_cv.wait(guard).expect("worker cv wait");
            }
            shared.parked_workers.0.fetch_sub(1, Ordering::Release);
            if my_bit != 0 {
                shared.parked_mask.0.fetch_and(!my_bit, Ordering::Release);
            }
            drop(guard);
        }

        if shared.shutdown.0.load(Ordering::Acquire) {
            return;
        }

        // Refresh distinct physical core slot if caller switched Full <-> PerfEco
        let cur_mask_epoch = shared.mask_epoch.load(Ordering::Acquire);
        if cur_mask_epoch != applied_mask_epoch {
            let mask = shared
                .affinity_mask
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let _ = pin_worker_slot_in_mask(worker_id, &mask);
            applied_mask_epoch = cur_mask_epoch;
        }

        seen_epoch = obs_epoch;
        let _done_guard = WorkerDoneGuard(&shared.done_count.0);

        // Safety: `dispatch_state` Acquire/SeqCst load synchronizes-with caller's SeqCst store after writing `job`.
        // Caller stays blocked in `EpochWaitGuard` until all `obs_active - 1` active workers drop `_done_guard`.
        let (func, ctx, total_items, grain, active_workers) = unsafe {
            let job = &*shared.job.get();
            (
                job.func,
                job.ctx,
                job.total_items,
                job.grain,
                job.active_workers,
            )
        };

        if worker_id < active_workers {
            if let (Some(f), Some((start, end))) = (
                func,
                compute_slice(worker_id, active_workers, total_items, grain),
            ) {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    in_callback(&shared, || unsafe { f(ctx, start, end) });
                }));
                if let Err(payload) = result {
                    // Publish before WorkerDoneGuard acknowledges this epoch. Never
                    // drop arbitrary user panic payloads on a persistent worker.
                    shared.panic_payloads.lock().unwrap().push(payload);
                    shared.failed.store(true, Ordering::Release);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn parallel_for_preserves_grain_alignment_and_exact_coverage() {
        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));
        let n = 1024usize;
        let grain = 16usize;
        let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();

        pool.parallel_for(n, grain, |start, end| {
            assert_eq!(start % grain, 0);
            assert!(end <= n);
            for hit in &hits[start..end] {
                hit.fetch_add(1, Ordering::Relaxed);
            }
        });

        for h in &hits {
            assert_eq!(h.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn worker_affinity_pinning_runs_cleanly_on_linux() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
        let observed = AtomicUsize::new(0);
        pool.parallel_for(64, 16, |start, end| {
            observed.fetch_add(end - start, Ordering::Relaxed);
        });
        assert_eq!(observed.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn hot_burst_uses_zero_mutex_wakeups_and_parks_cleanly_on_idle() {
        // Use a generous spin window here so parallel `cargo test` OS scheduling jitter cannot
        // spuriously expire the spin timer mid-burst; production default is `DEFAULT_SPIN_ITERS` (60k).
        let pool = ClusterThreadPool::with_cores_and_spin(
            ClusterRole::PerfSteady,
            vec![0, 1, 2, 3],
            500_000,
        );
        // Warmup dispatch so all background workers are active and spinning.
        pool.parallel_for(128, 16, |_, _| {});
        let wakeups_after_warmup = pool.cold_wakeups();

        // Simulate 240 consecutive Code Predictor matmuls (2 full frames) in a tight hot burst.
        let total = AtomicUsize::new(0);
        for _ in 0..240 {
            pool.parallel_for(256, 16, |start, end| {
                total.fetch_add(end - start, Ordering::Relaxed);
            });
        }
        assert_eq!(total.load(Ordering::Relaxed), 240 * 256);
        assert_eq!(
            pool.cold_wakeups(),
            wakeups_after_warmup,
            "hot burst must incur zero Mutex/Condvar wakeups"
        );

        // Now test idle parking with a short-spin pool.
        let idle_pool =
            ClusterThreadPool::with_cores_and_spin(ClusterRole::PerfSteady, vec![0, 1, 2, 3], 64);
        idle_pool.parallel_for(128, 16, |_, _| {});
        // Wait briefly for all 3 background workers to exhaust 64 spins and park on Condvar.
        for _ in 0..100 {
            if idle_pool.parked_workers() == 3 {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            idle_pool.parked_workers(),
            3,
            "all background workers must park cleanly when idle"
        );

        // Dispatch after parking must cleanly wake all workers and compute exact coverage.
        let after_wake = AtomicUsize::new(0);
        idle_pool.parallel_for(256, 16, |start, end| {
            after_wake.fetch_add(end - start, Ordering::Relaxed);
        });
        assert_eq!(after_wake.load(Ordering::Relaxed), 256);
        assert!(idle_pool.cold_wakeups() >= 1);
    }

    #[test]
    fn concurrent_callers_partial_tiles_and_rapid_drop_never_deadlock() {
        let pool = Arc::new(ClusterThreadPool::with_cores_and_spin(
            ClusterRole::PerfSteady,
            vec![0, 1, 2, 3, 4, 5],
            128,
        ));
        let mut callers = Vec::new();
        for t in 0..4usize {
            let p = Arc::clone(&pool);
            callers.push(thread::spawn(move || {
                for iter in 0..80usize {
                    // Mix partial-worker tile counts (2 tiles on 6 threads) and full dispatches.
                    let n = if iter % 3 == 0 { 32 } else { 192 };
                    let sum = AtomicUsize::new(0);
                    p.parallel_for(n, 16, |start, end| {
                        sum.fetch_add((end - start) * (t + 1), Ordering::Relaxed);
                    });
                    assert_eq!(sum.load(Ordering::Relaxed), n * (t + 1));
                }
            }));
        }
        for c in callers {
            c.join().expect("caller thread ok");
        }
        drop(pool);

        // Rapid create -> park/spin -> drop lifecycle stress test.
        for spin in [0usize, 16, 1024] {
            let p = ClusterThreadPool::with_cores_and_spin(
                ClusterRole::PerfSteady,
                vec![0, 1, 2, 3],
                spin,
            );
            p.parallel_for(64, 16, |_, _| {});
            drop(p);
        }
    }

    #[test]
    fn worker_panic_propagates_and_poison_rejects_waiters() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, usize::MAX]);
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.parallel_for(2, 1, |start, _| {
                if start != 0 {
                    panic!("worker sentinel");
                }
            })
        }));
        assert_eq!(
            result.unwrap_err().downcast_ref::<&str>(),
            Some(&"worker sentinel")
        );
        assert_eq!(pool.affinity_failures(), 1);
        for n in [1, 2] {
            assert!(catch_unwind(AssertUnwindSafe(|| pool.parallel_for(n, 1, |_, _| {}))).is_err());
        }
    }

    #[test]
    fn same_pool_recursion_runs_on_caller_and_worker_locally() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
        let hits = AtomicUsize::new(0);
        pool.parallel_for(2, 1, |_, _| {
            let tid = thread::current().id();
            pool.parallel_for(64, 8, |start, end| {
                assert_eq!(tid, thread::current().id());
                assert_eq!((start, end), (0, 64));
                hits.fetch_add(1, Ordering::Relaxed);
            });
        });
        assert_eq!(hits.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn queued_caller_observes_worker_failure_before_dispatch() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
        let barrier = std::sync::Barrier::new(2);
        let ran = AtomicBool::new(false);
        thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                barrier.wait();
                catch_unwind(AssertUnwindSafe(|| {
                    pool.parallel_for(2, 1, |_, _| {
                        ran.store(true, Ordering::Relaxed);
                    })
                }))
                .is_err()
            });
            let dispatch = catch_unwind(AssertUnwindSafe(|| {
                pool.parallel_for(2, 1, |start, _| {
                    if start != 0 {
                        barrier.wait();
                        // Allow the other caller to contend for this dispatch.
                        thread::sleep(Duration::from_millis(5));
                        panic!("background failure");
                    }
                })
            }));
            assert!(dispatch.is_err());
            assert!(waiter.join().unwrap());
        });
        assert!(!ran.load(Ordering::Relaxed));
    }

    #[test]
    fn unified_pool_scoped_cap_zero_spin_and_mask_update_work() {
        let pool = ClusterThreadPool::with_cluster_mask(
            ClusterRole::AllNonLittle,
            4,
            vec![0, 1, 2, 3],
            64,
        );
        // Uncapped dispatch covers all 64 elements cleanly
        let sum = AtomicUsize::new(0);
        pool.parallel_for(64, 8, |s, e| {
            sum.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 64);

        // Scoped worker cap (e.g. cap=2, then cap=1) still covers 100% of range and restores
        {
            let _cap2 = pool.scoped_worker_cap(2);
            let s2 = AtomicUsize::new(0);
            pool.parallel_for(64, 8, |s, e| {
                s2.fetch_add(e - s, Ordering::Relaxed);
            });
            assert_eq!(s2.load(Ordering::Relaxed), 64);
        }
        {
            let _cap1 = pool.scoped_worker_cap(1);
            let s1 = AtomicUsize::new(0);
            pool.parallel_for(64, 8, |s, e| {
                s1.fetch_add(e - s, Ordering::Relaxed);
            });
            assert_eq!(s1.load(Ordering::Relaxed), 64);
        }

        // Zero-spin Eco mode + dynamic cluster mask switch works without respawning threads
        pool.set_spin_iters(0);
        pool.update_affinity_mask(&[0, 1]);
        let s3 = AtomicUsize::new(0);
        pool.parallel_for(64, 8, |s, e| {
            s3.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(s3.load(Ordering::Relaxed), 64);
        #[cfg(any(target_os = "linux", target_os = "android"))]
        assert!(!pool.worker_tids_with_caller().is_empty());
    }

    #[test]
    fn parallel_chunks_mut_handles_empty_zero_chunk_and_single_thread() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
        let calls = AtomicUsize::new(0);

        let mut empty: Vec<u32> = Vec::new();
        pool.parallel_chunks_mut(&mut empty, 4, |_, _| {
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        let mut non_empty = vec![1u32, 2, 3, 4];
        pool.parallel_chunks_mut(&mut non_empty, 0, |_, _| {
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(non_empty, vec![1, 2, 3, 4]);

        let single = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
        let mut data = vec![0usize; 12];
        single.parallel_chunks_mut(&mut data, 3, |chunk_start, sub| {
            assert_eq!(chunk_start, 0);
            assert_eq!(sub.len(), 12);
            for (ci, row) in sub.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = (chunk_start + ci) * 10 + j;
                }
            }
        });
        let expected: Vec<usize> = (0..4).flat_map(|c| (0..3).map(move |j| c * 10 + j)).collect();
        assert_eq!(data, expected);
    }

    #[test]
    fn parallel_chunks_mut_disjoint_multi_thread_and_non_divisible_remainder() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);

        // Divisible multi-thread writes (64 chunks of 8 elements).
        let stride = 8usize;
        let num_chunks = 64usize;
        let mut grid = vec![0usize; num_chunks * stride];
        let visits = AtomicUsize::new(0);
        pool.parallel_chunks_mut(&mut grid, stride, |chunk_start, sub| {
            assert_eq!(sub.len() % stride, 0);
            for (local_chunk, row) in sub.chunks_exact_mut(stride).enumerate() {
                let c = chunk_start + local_chunk;
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = c * 100 + j + 1;
                }
                visits.fetch_add(1, Ordering::Relaxed);
            }
        });
        assert_eq!(visits.load(Ordering::Relaxed), num_chunks);
        for c in 0..num_chunks {
            for j in 0..stride {
                assert_eq!(grid[c * stride + j], c * 100 + j + 1);
            }
        }

        // Non-divisible remainder (25 elements, chunk_len = 4 -> 6 full + 1 trailing of len 1).
        for threads in [2usize, 4usize] {
            let p = ClusterThreadPool::with_cores(
                ClusterRole::PerfSteady,
                (0..threads).collect(),
            );
            let mut buf = vec![0usize; 25];
            p.parallel_chunks_mut(&mut buf, 4, |chunk_start, sub| {
                let elem_base = chunk_start * 4;
                for (offset, slot) in sub.iter_mut().enumerate() {
                    *slot = elem_base + offset + 1;
                }
            });
            let expected: Vec<usize> = (1..=25).collect();
            assert_eq!(buf, expected);
        }

        // Single partial chunk where chunk_len > slice.len().
        let mut small = vec![0usize; 3];
        pool.parallel_chunks_mut(&mut small, 10, |chunk_start, sub| {
            assert_eq!(chunk_start, 0);
            assert_eq!(sub.len(), 3);
            for (i, slot) in sub.iter_mut().enumerate() {
                *slot = i + 7;
            }
        });
        assert_eq!(small, vec![7, 8, 9]);
    }

    #[test]
    fn parallel_chunks_mut_nested_reentrancy_and_send_not_sync() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
        // `Cell<usize>` is `Send` and `!Sync`, proving only `T: Send` is required.
        let mut cells: Vec<Cell<usize>> = (0..48).map(|_| Cell::new(0)).collect();
        pool.parallel_chunks_mut(&mut cells, 12, |outer_start, outer_sub| {
            let outer_tid = thread::current().id();
            pool.parallel_chunks_mut(outer_sub, 4, |inner_start, inner_sub| {
                assert_eq!(thread::current().id(), outer_tid);
                assert_eq!(inner_start, 0);
                let base = outer_start * 12;
                for (i, cell) in inner_sub.iter().enumerate() {
                    cell.set(base + i + 1);
                }
            });
        });
        let got: Vec<usize> = cells.into_iter().map(Cell::into_inner).collect();
        let expected: Vec<usize> = (1..=48).collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn run_team_synchronizes_multi_phase_work_and_propagates_panic_without_deadlock() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
        let phase_a: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
        let phase_b = AtomicUsize::new(0);
        pool.run_team(|tid, n, barrier| {
            assert_eq!(n, 4);
            phase_a[tid].store(tid + 1, Ordering::Release);
            assert!(barrier.wait());
            let sum: usize = phase_a.iter().map(|v| v.load(Ordering::Acquire)).sum();
            assert_eq!(sum, 10);
            assert!(barrier.wait());
            phase_b.fetch_add(sum, Ordering::Relaxed);
        });
        assert_eq!(phase_b.load(Ordering::Relaxed), 40);

        let panic_pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
        let res = catch_unwind(AssertUnwindSafe(|| {
            panic_pool.run_team(|tid, _, barrier| {
                if tid == 2 {
                    panic!("team boom");
                }
                let _ = barrier.wait();
            });
        }));
        assert_eq!(res.unwrap_err().downcast_ref::<&str>(), Some(&"team boom"));
    }

    #[test]
    fn run_team_slow_path_parks_and_wakes_and_handles_delayed_panic() {
        let wait_until_all_parked = |barrier: &TeamBarrier, expected: usize| {
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while barrier.waiters.0.load(Ordering::SeqCst) < expected {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for {expected} sibling workers to enter Condvar park"
                );
                thread::yield_now();
            }
        };

        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
        let done = AtomicUsize::new(0);
        pool.run_team(|tid, _, barrier| {
            if tid == 0 {
                wait_until_all_parked(barrier, 3);
            }
            assert!(barrier.wait());
            done.fetch_add(1, Ordering::Relaxed);
            assert!(barrier.wait());
        });
        assert_eq!(done.load(Ordering::Relaxed), 4);

        let panic_pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
        let res = catch_unwind(AssertUnwindSafe(|| {
            panic_pool.run_team(|tid, _, barrier| {
                if tid == 0 {
                    wait_until_all_parked(barrier, 3);
                    panic!("delayed team boom");
                }
                let _ = barrier.wait();
            });
        }));
        assert_eq!(
            res.unwrap_err().downcast_ref::<&str>(),
            Some(&"delayed team boom")
        );
    }
}
