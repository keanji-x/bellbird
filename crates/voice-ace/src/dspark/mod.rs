//! Lossless DSpark speculative decoding helpers for ACE Music Flash.
//!
//! Matches `tools/ace-flash/npu/export_dspark.py` (`mlx-dspark==0.21.3` semantics:
//! raw draft block embeddings without `hidden_norm`, full bidirectional block
//! attention, `ACMK0001` FP16 Markov head) and `cache_graph.py` / `tower.py`
//! WY Gated DeltaNet + causal conv1d rollback trace layout.

use std::path::Path;
use voice_contract::{CancelToken, TtsError};
use voice_hal::f16_kernels::{
    all_f32_finite, copy_roundtrip_f16_slice as hal_copy_roundtrip_f16_slice,
    gdn_rollback_head_update, markov_add_bias_f16_packed,
    roundtrip_f16_slice as hal_roundtrip_f16_slice,
};
use crate::{config::dspark_ctrl_width, invalid, music::SampleParams};

pub const MARKOV_MAGIC: &[u8; 8] = b"ACMK0001";
pub const MARKOV_HEADER_BYTES: usize = 16;
pub const DSPARK_BLOCK_SIZE: usize = 8;
pub const DSPARK_ROPE_HALF: usize = 128;
pub const DSPARK_HEAD_DIM: usize = 256;
pub const DSPARK_GDN_LAYERS_PER_SHARD: usize = 3;
pub const DSPARK_GDN_HEADS: usize = 16;
pub const DSPARK_GDN_HEAD_DIM: usize = 128;
pub const DSPARK_CONV_KERN_TAPS: usize = 3;
pub const DSPARK_CONV_WIDTH: usize = 6144;
pub const DSPARK_CONV_ROWS_PER_LAYER: usize = DSPARK_CONV_KERN_TAPS * (DSPARK_CONV_WIDTH / DSPARK_GDN_HEAD_DIM);
pub const DSPARK_GDN_STATE_ROWS_PER_LAYER: usize = DSPARK_GDN_HEADS * DSPARK_GDN_HEAD_DIM;
pub const DSPARK_GDN_ROWS_PER_LAYER: usize = DSPARK_CONV_ROWS_PER_LAYER + DSPARK_GDN_STATE_ROWS_PER_LAYER;
pub const DSPARK_GDN_ROWS_PER_SHARD: usize = DSPARK_GDN_LAYERS_PER_SHARD * DSPARK_GDN_ROWS_PER_LAYER;
pub const DSPARK_TRACE_CONV_ROWS: usize = DSPARK_BLOCK_SIZE * (DSPARK_CONV_WIDTH / DSPARK_GDN_HEAD_DIM);
pub const DSPARK_TRACE_ROWS_PER_LAYER: usize = DSPARK_TRACE_CONV_ROWS + DSPARK_GDN_HEADS * DSPARK_BLOCK_SIZE * 2 + 1 + DSPARK_BLOCK_SIZE;
pub const DSPARK_TRACE_ROWS_PER_SHARD: usize = DSPARK_GDN_LAYERS_PER_SHARD * DSPARK_TRACE_ROWS_PER_LAYER;
const GDN_LAYER_ELEMS: usize = DSPARK_GDN_ROWS_PER_LAYER * DSPARK_GDN_HEAD_DIM;
const TRACE_LAYER_ELEMS: usize = DSPARK_TRACE_ROWS_PER_LAYER * DSPARK_GDN_HEAD_DIM;
const CONV_ELEMS: usize = DSPARK_CONV_KERN_TAPS * DSPARK_CONV_WIDTH;
const P8_ELEMS: usize = DSPARK_BLOCK_SIZE * DSPARK_CONV_WIDTH;
const KU_ELEMS: usize = DSPARK_GDN_HEADS * DSPARK_BLOCK_SIZE * DSPARK_GDN_HEAD_DIM;
const D_ELEMS: usize = DSPARK_GDN_HEADS * DSPARK_BLOCK_SIZE;

/// Low-rank FP16 bigram Markov head (`ACMK0001`: `logits += w2 @ w1[prev_token]`).
#[derive(Debug, Clone)]
pub struct MarkovHead { vocab: usize, dim: usize, w1_f16: Vec<u16>, w2_f16: Vec<u16> }

#[inline]
fn is_f16_finite(bits: u16) -> bool { (bits & 0x7C00) != 0x7C00 }

struct DispatchState {
    /// Non-null only during an active `dispatch()` call; cleared under lock before returning.
    job: Option<(*const (dyn Fn(usize) + Sync + 'static), usize)>,
    generation: u64,
    shutdown: bool,
    active_workers: usize,
}

// Safety: `job` is only dereferenced by workers that observed it under `PoolInner::state`
// and incremented `active_workers`. `dispatch()` clears `job` and waits until
// `active_workers == 0` under the same mutex before returning, so the pointed-to closure
// (and every reference it captures) always outlives worker execution.
unsafe impl Send for DispatchState {}

struct PoolInner {
    state: std::sync::Mutex<DispatchState>,
    work_cv: std::sync::Condvar,
    done_cv: std::sync::Condvar,
    next_idx: std::sync::atomic::AtomicUsize,
    aborted: std::sync::atomic::AtomicBool,
    panicked: std::sync::atomic::AtomicBool,
}

/// Plan fail-safe per-worker CPU affinity masks for `DsparkWorkerPool`.
///
/// Never pins threads to a single core: every returned mask contains at least 2 cores.
/// Returns an empty list when no multi-core cluster mask is safely available.
#[cfg(any(test, all(target_os = "android", target_arch = "aarch64")))]
pub(crate) fn plan_dspark_worker_masks(
    non_little: &[usize],
    prime: &[usize],
    perf: &[usize],
    extra_workers: usize,
) -> Vec<Vec<usize>> {
    if extra_workers == 0 || non_little.len() < 2 {
        return Vec::new();
    }
    let use_prime = prime.len() >= 2 && prime.len() < non_little.len();
    let perf_mask: &[usize] = if perf.len() >= 2 { perf } else { non_little };
    let mut masks = Vec::with_capacity(extra_workers);
    for idx in 0..extra_workers {
        if use_prime && idx < 2 {
            masks.push(prime.to_vec());
        } else {
            masks.push(perf_mask.to_vec());
        }
    }
    masks
}

#[cfg(all(target_os = "android", target_arch = "aarch64"))]
fn discover_dspark_worker_masks(extra_workers: usize) -> Vec<Vec<usize>> {
    if extra_workers == 0 {
        return Vec::new();
    }
    let profile = voice_hal::DeviceProfile::probe();
    // Require genuine multi-cluster cpufreq discovery before applying any affinity hint.
    let has_measured_prime = profile
        .clusters
        .iter()
        .any(|c| c.kind == voice_hal::ClusterKind::Prime && c.max_freq_khz > 0);
    if !has_measured_prime {
        return Vec::new();
    }
    let allowed = voice_hal::DeviceProfile::live_allowed_cpus();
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
    plan_dspark_worker_masks(&non_little, &prime, &perf, extra_workers)
}

#[cfg(not(all(target_os = "android", target_arch = "aarch64")))]
fn discover_dspark_worker_masks(_extra_workers: usize) -> Vec<Vec<usize>> {
    Vec::new()
}

/// Generation-scoped persistent CPU worker pool avoiding per-round `pthread_create` overhead.
pub(crate) struct DsparkWorkerPool {
    dispatch_mu: std::sync::Mutex<()>,
    inner: std::sync::Arc<PoolInner>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl DsparkWorkerPool {
    /// Spawn up to `extra_workers` persistent threads named `"dspark-cpu"`.
    /// Thread creation failures (e.g. `RLIMIT_NPROC`/OOM) degrade gracefully to fewer/0 workers.
    pub(crate) fn new(extra_workers: usize) -> Self {
        let inner = std::sync::Arc::new(PoolInner {
            state: std::sync::Mutex::new(DispatchState {
                job: None,
                generation: 0,
                shutdown: false,
                active_workers: 0,
            }),
            work_cv: std::sync::Condvar::new(),
            done_cv: std::sync::Condvar::new(),
            next_idx: std::sync::atomic::AtomicUsize::new(0),
            aborted: std::sync::atomic::AtomicBool::new(false),
            panicked: std::sync::atomic::AtomicBool::new(false),
        });
        let masks = discover_dspark_worker_masks(extra_workers);
        let mut workers = Vec::with_capacity(extra_workers);
        for worker_idx in 0..extra_workers {
            let shared = std::sync::Arc::clone(&inner);
            let mask = masks.get(worker_idx).cloned();
            match std::thread::Builder::new()
                .name("dspark-cpu".to_string())
                .spawn(move || {
                    if let Some(ref core_mask) = mask {
                        // Fail-safe affinity hint: silently fall back to OS default scheduling.
                        let _ = voice_hal::pin_current_thread_to_mask(core_mask);
                    }
                    Self::worker_loop(shared);
                })
            {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        Self {
            dispatch_mu: std::sync::Mutex::new(()),
            inner,
            workers,
        }
    }

    fn worker_loop(inner: std::sync::Arc<PoolInner>) {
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
        let mut seen_gen = 0u64;
        loop {
            let (job_ptr, total) = {
                let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if st.shutdown {
                        return;
                    }
                    if st.generation != seen_gen {
                        if let Some((ptr, total)) = st.job {
                            seen_gen = st.generation;
                            st.active_workers += 1;
                            break (ptr, total);
                        }
                    }
                    st = inner.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            };
            let _active_guard = ActiveGuard(&inner);
            let f_ref: &(dyn Fn(usize) + Sync) = unsafe { &*job_ptr };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
                if inner.aborted.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let idx = inner.next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                f_ref(idx);
            }));
            if res.is_err() {
                inner.aborted.store(true, std::sync::atomic::Ordering::Release);
                inner.panicked.store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Execute `f(0..total_items)` across the calling thread and persistent workers.
    /// Blocks until every participating worker exits `f` before returning (including on panic).
    pub(crate) fn dispatch(&self, total_items: usize, f: &(dyn Fn(usize) + Sync)) {
        if total_items == 0 {
            return;
        }
        if self.workers.is_empty() || total_items == 1 {
            for idx in 0..total_items {
                f(idx);
            }
            return;
        }
        let _dispatch_guard = self.dispatch_mu.lock().unwrap_or_else(|e| e.into_inner());
        let f_raw: *const (dyn Fn(usize) + Sync) = f;
        // Safety: `_join_guard` clears `st.job` and waits for `active_workers == 0`
        // before `dispatch()` returns (normal or unwinding).
        let f_static: *const (dyn Fn(usize) + Sync + 'static) =
            unsafe { std::mem::transmute(f_raw) };

        self.inner.next_idx.store(0, std::sync::atomic::Ordering::Relaxed);
        self.inner.aborted.store(false, std::sync::atomic::Ordering::Relaxed);
        self.inner.panicked.store(false, std::sync::atomic::Ordering::Relaxed);

        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.job = Some((f_static, total_items));
            st.generation = st.generation.wrapping_add(1);
            self.inner.work_cv.notify_all();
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
        let _join_guard = JoinGuard(&self.inner);

        let caller_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
            if self.inner.aborted.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            let idx = self.inner.next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if idx >= total_items {
                break;
            }
            f(idx);
        }));
        if caller_res.is_err() {
            self.inner.aborted.store(true, std::sync::atomic::Ordering::Release);
            self.inner.panicked.store(true, std::sync::atomic::Ordering::Release);
        }

        drop(_join_guard);

        if let Err(payload) = caller_res {
            std::panic::resume_unwind(payload);
        }
        if self.inner.panicked.load(std::sync::atomic::Ordering::Acquire) {
            panic!("DsparkWorkerPool worker panicked during dispatch");
        }
    }

    /// Execute `f(0..total_items)` on persistent workers concurrently with `caller_task()` on
    /// the calling thread (e.g. CPU GDN rollback overlapped with NPU `dspark_append`).
    ///
    /// - When no workers are available, runs `f` inline first and skips `caller_task()` if
    ///   `has_worker_error()` becomes true (matching strict serial order).
    /// - When workers are active, runs `caller_task()` concurrently; if `caller_task()` returns
    ///   `Ok`, the caller helps drain remaining items; if it returns `Err` or panics, workers
    ///   abort early.
    /// - Always waits for every active worker to exit `f` before returning or unwinding.
    pub(crate) fn dispatch_overlapped<R, E>(
        &self,
        total_items: usize,
        f: &(dyn Fn(usize) + Sync),
        has_worker_error: &(dyn Fn() -> bool + Sync),
        caller_task: impl FnOnce() -> Result<R, E>,
    ) -> Option<Result<R, E>> {
        if total_items == 0 {
            return Some(caller_task());
        }
        if self.workers.is_empty() {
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
        let f_raw: *const (dyn Fn(usize) + Sync) = f;
        // Safety: `_join_guard` clears `st.job` and waits for `active_workers == 0`
        // before `dispatch_overlapped()` returns (normal or unwinding).
        let f_static: *const (dyn Fn(usize) + Sync + 'static) =
            unsafe { std::mem::transmute(f_raw) };

        self.inner.next_idx.store(0, std::sync::atomic::Ordering::Relaxed);
        self.inner.aborted.store(false, std::sync::atomic::Ordering::Relaxed);
        self.inner.panicked.store(false, std::sync::atomic::Ordering::Relaxed);

        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.job = Some((f_static, total_items));
            st.generation = st.generation.wrapping_add(1);
            self.inner.work_cv.notify_all();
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
        let _join_guard = JoinGuard(&self.inner);

        let caller_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(caller_task));
        let help_res = match &caller_res {
            Ok(Ok(_)) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
                if self.inner.aborted.load(std::sync::atomic::Ordering::Relaxed) || has_worker_error() {
                    break;
                }
                let idx = self.inner.next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= total_items {
                    break;
                }
                f(idx);
            })),
            Ok(Err(_)) | Err(_) => {
                self.inner.aborted.store(true, std::sync::atomic::Ordering::Release);
                Ok(())
            }
        };
        if help_res.is_err() {
            self.inner.aborted.store(true, std::sync::atomic::Ordering::Release);
            self.inner.panicked.store(true, std::sync::atomic::Ordering::Release);
        }

        drop(_join_guard);

        match caller_res {
            Err(payload) => std::panic::resume_unwind(payload),
            Ok(res) => {
                if let Err(payload) = help_res {
                    std::panic::resume_unwind(payload);
                }
                if self.inner.panicked.load(std::sync::atomic::Ordering::Acquire) {
                    panic!("DsparkWorkerPool worker panicked during dispatch");
                }
                Some(res)
            }
        }
    }
}

impl Drop for DsparkWorkerPool {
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

#[inline]
fn roundtrip_f16_slice(vals: &mut [f32]) -> Result<(), TtsError> {
    if hal_roundtrip_f16_slice(vals) {
        Ok(())
    } else {
        Err(invalid("GDN state non-finite or overflows FP16"))
    }
}

#[inline]
fn copy_roundtrip_f16_slice(src: &[f32], dst: &mut [f32]) -> Result<(), TtsError> {
    if src.len() != dst.len() {
        return Err(invalid("copy_roundtrip_f16_slice length mismatch"));
    }
    if hal_copy_roundtrip_f16_slice(src, dst) {
        Ok(())
    } else {
        Err(invalid("GDN state non-finite or overflows FP16"))
    }
}

/// Round-trip every element through binary16, rejecting non-finite values and FP16 overflow
/// (`|v| >= 65520.0`, matching `voice_plugin_qnn.cpp::convert_f32_to_f16_checked`).
pub(crate) fn roundtrip_f16_vec(vals: &mut [f32]) -> Result<(), TtsError> {
    roundtrip_f16_slice(vals)
}

pub(crate) fn copy_roundtrip_f16_parallel(
    src: &[Vec<f32>],
    dst: &mut [Vec<f32>],
    pool: Option<&DsparkWorkerPool>,
) -> Result<(), TtsError> {
    if src.len() != dst.len() {
        return Err(invalid("copy_roundtrip_f16_parallel count mismatch"));
    }
    let n = src.len();
    let Some(pool) = pool.filter(|_| n > 1 && src.first().is_some_and(|v| v.len() >= 65_536)) else {
        for (d, s) in dst.iter_mut().zip(src) {
            copy_roundtrip_f16_slice(s, d)?;
        }
        return Ok(());
    };
    let work: Vec<_> = dst.iter_mut().zip(src.iter()).collect();
    let count = work.len();
    let queue = std::sync::Mutex::new(work);
    let has_err = std::sync::atomic::AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<TtsError>> = std::sync::Mutex::new(None);
    pool.dispatch(count, &|_| {
        if has_err.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let Some((d, s)) = queue.lock().unwrap_or_else(|e| e.into_inner()).pop() else { return; };
        if let Err(e) = copy_roundtrip_f16_slice(s, d) {
            has_err.store(true, std::sync::atomic::Ordering::Release);
            let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() { *g = Some(e); }
        }
    });
    if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) { Err(e) } else { Ok(()) }
}

fn copy_roundtrip_f16_overlapped<R, E>(
    src: &[Vec<f32>],
    dst: &mut [Vec<f32>],
    pool: &DsparkWorkerPool,
    caller_task: impl FnOnce() -> Result<R, E>,
) -> (Result<(), TtsError>, Option<Result<R, E>>) {
    if src.len() != dst.len() {
        return (Err(invalid("copy_roundtrip_f16_parallel count mismatch")), None);
    }
    let n = src.len();
    if !(n > 1 && src.first().is_some_and(|v| v.len() >= 65_536)) {
        for (d, s) in dst.iter_mut().zip(src) {
            if let Err(e) = copy_roundtrip_f16_slice(s, d) {
                return (Err(e), None);
            }
        }
        return (Ok(()), Some(caller_task()));
    }
    let work: Vec<_> = dst.iter_mut().zip(src.iter()).collect();
    let count = work.len();
    let queue = std::sync::Mutex::new(work);
    let has_err = std::sync::atomic::AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<TtsError>> = std::sync::Mutex::new(None);
    let caller_out = pool.dispatch_overlapped(
        count,
        &|_| {
            if has_err.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            let Some((d, s)) = queue.lock().unwrap_or_else(|e| e.into_inner()).pop() else { return; };
            if let Err(e) = copy_roundtrip_f16_slice(s, d) {
                has_err.store(true, std::sync::atomic::Ordering::Release);
                let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                if g.is_none() { *g = Some(e); }
            }
        },
        &|| has_err.load(std::sync::atomic::Ordering::Acquire),
        caller_task,
    );
    let cpu_res = match first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
    };
    (cpu_res, caller_out)
}

fn ensure_finite(label: &str, vals: &[f32]) -> Result<(), TtsError> {
    if all_f32_finite(vals) {
        Ok(())
    } else {
        Err(invalid(format!("non-finite {label}")))
    }
}

fn ensure_all_finite_parallel(
    label: &str,
    slices: &[Vec<f32>],
    pool: Option<&DsparkWorkerPool>,
) -> Result<(), TtsError> {
    let Some(pool) = pool.filter(|_| slices.len() > 1 && slices.first().is_some_and(|v| v.len() >= 65_536)) else {
        for s in slices { ensure_finite(label, s)?; }
        return Ok(());
    };
    let chunk = slices.len().div_ceil(4);
    let groups: Vec<&[Vec<f32>]> = slices.chunks(chunk).collect();
    let bad = std::sync::atomic::AtomicBool::new(false);
    pool.dispatch(groups.len(), &|idx| {
        for s in groups[idx] {
            if bad.load(std::sync::atomic::Ordering::Relaxed) { return; }
            if !all_f32_finite(s) {
                bad.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
        }
    });
    if bad.load(std::sync::atomic::Ordering::Relaxed) {
        Err(invalid(format!("non-finite {label}")))
    } else {
        Ok(())
    }
}

impl MarkovHead {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TtsError> {
        if bytes.len() < MARKOV_HEADER_BYTES || &bytes[..8] != MARKOV_MAGIC {
            return Err(invalid("invalid ACMK0001 Markov header or magic"));
        }
        let vocab = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if vocab == 0 || dim == 0 { return Err(invalid("Markov vocab and dim must be > 0")); }
        let elems = vocab.checked_mul(dim).ok_or_else(|| invalid("Markov size overflow"))?;
        let tbytes = elems.checked_mul(2).ok_or_else(|| invalid("Markov byte overflow"))?;
        let expected = MARKOV_HEADER_BYTES.checked_add(tbytes.checked_mul(2).ok_or_else(|| invalid("Markov overflow"))?).ok_or_else(|| invalid("Markov overflow"))?;
        if bytes.len() != expected {
            return Err(invalid(format!("Markov byte len {} != expected {expected}", bytes.len())));
        }
        let parse = |s: &[u8]| -> Result<Vec<u16>, TtsError> {
            s.as_chunks::<2>().0.iter().map(|&p| {
                let h = u16::from_le_bytes(p);
                if is_f16_finite(h) { Ok(h) } else { Err(invalid("non-finite FP16 weight in Markov table")) }
            }).collect()
        };
        Ok(Self { vocab, dim, w1_f16: parse(&bytes[16..16 + tbytes])?, w2_f16: parse(&bytes[16 + tbytes..expected])? })
    }

    pub fn from_file(path: &Path) -> Result<Self, TtsError> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| invalid(format!("read {}: {e}", path.display())))?)
    }
    pub fn vocab(&self) -> usize { self.vocab }
    pub fn dim(&self) -> usize { self.dim }

    /// Add `dot(w1[prev_token], w2[v])` into `out[v]` for all `v in 0..vocab`.
    ///
    /// Note: `MarkovHead` biases **only** the speculative draft distribution `q` (which
    /// rejection sampling corrects to the exact target distribution `p`). On `aarch64` with
    /// `FEAT_FP16`, executes packed FP16 `fmla .8h` accumulation with per-row finite fallback.
    pub fn add_bias(&self, prev_token: usize, out: &mut [f32]) -> Result<(), TtsError> {
        self.add_bias_with_pool(prev_token, out, None)
    }

    pub(crate) fn add_bias_with_pool(
        &self,
        prev_token: usize,
        out: &mut [f32],
        pool: Option<&DsparkWorkerPool>,
    ) -> Result<(), TtsError> {
        if prev_token >= self.vocab || out.len() != self.vocab {
            return Err(invalid(format!("Markov add_bias mismatch: prev_token={prev_token}, out_len={}, vocab={}", out.len(), self.vocab)));
        }
        let dim = self.dim;
        let w1_src = &self.w1_f16[prev_token * dim..(prev_token + 1) * dim];
        if let Some(pool) = pool.filter(|_| self.vocab >= 2048) {
            let rows_per_chunk = self.vocab.div_ceil(4);
            let w2_chunk_elems = rows_per_chunk * dim;
            let work: Vec<_> = out.chunks_mut(rows_per_chunk).zip(self.w2_f16.chunks(w2_chunk_elems)).collect();
            let count = work.len();
            let queue = std::sync::Mutex::new(work);
            pool.dispatch(count, &|_| {
                let Some((oc, wc)) = queue.lock().unwrap_or_else(|e| e.into_inner()).pop() else { return; };
                markov_add_bias_f16_packed(w1_src, wc, oc, dim);
            });
        } else {
            markov_add_bias_f16_packed(w1_src, &self.w2_f16, out, dim);
        }
        Ok(())
    }
}

/// Compute DSpark RoPE `(cos, sin)` tables (`[n, 128]` each, `theta = 1e7`) matching `export_dspark.py`.
pub fn dspark_rope_factors(start: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut cos, mut sin) = (vec![0.0f32; n * DSPARK_ROPE_HALF], vec![0.0f32; n * DSPARK_ROPE_HALF]);
    for r in 0..n {
        let pos = (start + r) as f64;
        for j in 0..DSPARK_ROPE_HALF {
            let ang = pos * 1e7_f64.powf(-((2 * j) as f64) / (DSPARK_HEAD_DIM as f64));
            (cos[r * DSPARK_ROPE_HALF + j], sin[r * DSPARK_ROPE_HALF + j]) = (ang.cos() as f32, ang.sin() as f32);
        }
    }
    (cos, sin)
}

/// Build `[n, ctrl_w]` FP32 control matrix for `dspark_draft` (full bidirectional block attention).
pub fn dspark_draft_ctrl(ctx: usize, capacity: usize, n: usize) -> Result<Vec<f32>, TtsError> {
    if ctx > capacity { return Err(invalid(format!("dspark ctx ({ctx}) > capacity ({capacity})"))); }
    let cw = dspark_ctrl_width(capacity, n)?;
    let mut out = vec![0.0f32; n.checked_mul(cw).ok_or_else(|| invalid("dspark_draft_ctrl overflow"))?];
    let (cos, sin) = dspark_rope_factors(ctx, n);
    for r in 0..n {
        let row = &mut out[r * cw..(r + 1) * cw];
        row[..DSPARK_ROPE_HALF].copy_from_slice(&cos[r * DSPARK_ROPE_HALF..(r + 1) * DSPARK_ROPE_HALF]);
        row[DSPARK_ROPE_HALF..DSPARK_HEAD_DIM].copy_from_slice(&sin[r * DSPARK_ROPE_HALF..(r + 1) * DSPARK_ROPE_HALF]);
        if ctx < capacity { row[DSPARK_HEAD_DIM + ctx..DSPARK_HEAD_DIM + capacity].fill(-10000.0); }
    }
    Ok(out)
}

/// Build `[n, 256]` FP32 `[cos, sin]` input rows for `dspark_append`.
pub fn dspark_append_rope(start: usize, n: usize) -> Result<Vec<f32>, TtsError> {
    let (cos, sin) = dspark_rope_factors(start, n);
    let mut out = vec![0.0f32; n.checked_mul(DSPARK_HEAD_DIM).ok_or_else(|| invalid("dspark_append_rope overflow"))?];
    for r in 0..n {
        let row = &mut out[r * DSPARK_HEAD_DIM..(r + 1) * DSPARK_HEAD_DIM];
        row[..DSPARK_ROPE_HALF].copy_from_slice(&cos[r * DSPARK_ROPE_HALF..(r + 1) * DSPARK_ROPE_HALF]);
        row[DSPARK_ROPE_HALF..].copy_from_slice(&sin[r * DSPARK_ROPE_HALF..(r + 1) * DSPARK_ROPE_HALF]);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn rollback_gdn_state_inner(
    prev_gdn: &[f32],
    gdn_trace: &[f32],
    accepted_m: usize,
    gdn_layers: usize,
    out_gdn: &mut [f32],
    fuse_roundtrip_f16: bool,
    validate_inputs: bool,
) -> Result<(), TtsError> {
    if !(1..=DSPARK_BLOCK_SIZE).contains(&accepted_m) || gdn_layers == 0 {
        return Err(invalid(format!("invalid rollback args: m={accepted_m}, layers={gdn_layers}")));
    }
    let exp_gdn = gdn_layers.checked_mul(GDN_LAYER_ELEMS).ok_or_else(|| invalid("gdn size overflow"))?;
    let exp_tr = gdn_layers.checked_mul(TRACE_LAYER_ELEMS).ok_or_else(|| invalid("trace size overflow"))?;
    if prev_gdn.len() != exp_gdn || out_gdn.len() != exp_gdn || gdn_trace.len() != exp_tr {
        return Err(invalid(format!("rollback buffer mismatch: gdn={}/{} (exp {exp_gdn}), trace={} (exp {exp_tr})", prev_gdn.len(), out_gdn.len(), gdn_trace.len())));
    }
    if validate_inputs {
        ensure_finite("prev_gdn", prev_gdn)?;
        ensure_finite("gdn_trace", gdn_trace)?;
    }
    const H: usize = DSPARK_GDN_HEADS;
    const D: usize = DSPARK_GDN_HEAD_DIM;
    const B: usize = DSPARK_BLOCK_SIZE;
    const C: usize = DSPARK_CONV_WIDTH;
    let p_idx = accepted_m - 1;
    let mut kw = [0.0f32; B * D];

    for layer in 0..gdn_layers {
        let (gb, tb) = (layer * GDN_LAYER_ELEMS, layer * TRACE_LAYER_ELEMS);
        let (prev_conv, prev_state) = prev_gdn[gb..gb + GDN_LAYER_ELEMS].split_at(CONV_ELEMS);
        let (out_conv, out_state) = out_gdn[gb..gb + GDN_LAYER_ELEMS].split_at_mut(CONV_ELEMS);
        let p8 = &gdn_trace[tb..tb + P8_ELEMS];
        let k_t = &gdn_trace[tb + P8_ELEMS..tb + P8_ELEMS + KU_ELEMS];
        let u_t = &gdn_trace[tb + P8_ELEMS + KU_ELEMS..tb + P8_ELEMS + 2 * KU_ELEMS];
        let d_t = &gdn_trace[tb + P8_ELEMS + 2 * KU_ELEMS..tb + P8_ELEMS + 2 * KU_ELEMS + D_ELEMS];
        let w_t = &gdn_trace[tb + P8_ELEMS + 2 * KU_ELEMS + D_ELEMS..tb + TRACE_LAYER_ELEMS];
        for r in 0..DSPARK_CONV_KERN_TAPS {
            let si = accepted_m + r;
            let src = if si < DSPARK_CONV_KERN_TAPS { &prev_conv[si * C..(si + 1) * C] } else { &p8[(si - DSPARK_CONV_KERN_TAPS) * C..(si - DSPARK_CONV_KERN_TAPS + 1) * C] };
            let dst = &mut out_conv[r * C..(r + 1) * C];
            if fuse_roundtrip_f16 {
                copy_roundtrip_f16_slice(src, dst)?;
            } else {
                dst.copy_from_slice(src);
            }
        }
        for h in 0..H {
            let (damp, kh) = (d_t[h * B + p_idx], h * B * D);
            let w_row = &w_t[h * B * B + p_idx * B..h * B * B + p_idx * B + accepted_m];
            for (t, &wt) in w_row.iter().enumerate() {
                for i in 0..D { kw[t * D + i] = k_t[kh + t * D + i] * wt; }
            }
            let s_off = h * D * D;
            if !gdn_rollback_head_update(
                &prev_state[s_off..s_off + D * D],
                &mut out_state[s_off..s_off + D * D],
                &kw[..accepted_m * D],
                &u_t[kh..kh + accepted_m * D],
                damp,
                accepted_m,
                D,
                fuse_roundtrip_f16,
            ) {
                return Err(invalid("GDN state non-finite or overflows FP16"));
            }
        }
    }
    if !fuse_roundtrip_f16 {
        ensure_finite("out_gdn", out_gdn)?;
    }
    Ok(())
}

/// Exact CPU WY Gated DeltaNet + causal conv1d rollback from a `.v8` `gdn_trace`.
pub fn rollback_gdn_state(prev_gdn: &[f32], gdn_trace: &[f32], accepted_m: usize, gdn_layers: usize, out_gdn: &mut [f32]) -> Result<(), TtsError> {
    rollback_gdn_state_inner(prev_gdn, gdn_trace, accepted_m, gdn_layers, out_gdn, false, true)
}

/// Roll back all visits in parallel (fine-grained per-visit work stealing) with fused
/// in-register FP16 round-trip, swapping each rolled-back state into `prev_gdn`.
pub(crate) fn rollback_gdn_states_parallel(
    prev_gdn: &mut [Vec<f32>],
    gdn_traces: &[Vec<f32>],
    accepted_m: usize,
    gdn_layers: usize,
    gdn_scratch: &mut [Vec<f32>],
    validate_inputs: bool,
    pool: Option<&DsparkWorkerPool>,
) -> Result<(), TtsError> {
    let n = prev_gdn.len();
    if n != gdn_traces.len() || n != gdn_scratch.len() {
        return Err(invalid("rollback_gdn_states_parallel slice count mismatch"));
    }
    let Some(pool) = pool.filter(|_| n > 1) else {
        for vi in 0..n {
            rollback_gdn_state_inner(&prev_gdn[vi], &gdn_traces[vi], accepted_m, gdn_layers, &mut gdn_scratch[vi], true, validate_inputs)?;
            std::mem::swap(&mut prev_gdn[vi], &mut gdn_scratch[vi]);
        }
        return Ok(());
    };
    let work: Vec<_> = prev_gdn
        .iter_mut()
        .zip(gdn_traces.iter())
        .zip(gdn_scratch.iter_mut())
        .collect();
    let count = work.len();
    let queue = std::sync::Mutex::new(work);
    let has_err = std::sync::atomic::AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<TtsError>> = std::sync::Mutex::new(None);
    pool.dispatch(count, &|_| {
        if has_err.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let Some(((p, t), d)) = queue.lock().unwrap_or_else(|e| e.into_inner()).pop() else { return; };
        if let Err(e) = rollback_gdn_state_inner(p, t, accepted_m, gdn_layers, d, true, validate_inputs) {
            has_err.store(true, std::sync::atomic::Ordering::Release);
            let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() { *g = Some(e); }
            return;
        }
        std::mem::swap(p, d);
    });
    if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) { Err(e) } else { Ok(()) }
}

#[allow(clippy::too_many_arguments)]
fn rollback_gdn_states_overlapped<R, E>(
    prev_gdn: &mut [Vec<f32>],
    gdn_traces: &[Vec<f32>],
    accepted_m: usize,
    gdn_layers: usize,
    gdn_scratch: &mut [Vec<f32>],
    validate_inputs: bool,
    pool: &DsparkWorkerPool,
    caller_task: impl FnOnce() -> Result<R, E>,
) -> (Result<(), TtsError>, Option<Result<R, E>>) {
    let n = prev_gdn.len();
    if n != gdn_traces.len() || n != gdn_scratch.len() {
        return (Err(invalid("rollback_gdn_states_parallel slice count mismatch")), None);
    }
    if n <= 1 {
        for vi in 0..n {
            if let Err(e) = rollback_gdn_state_inner(&prev_gdn[vi], &gdn_traces[vi], accepted_m, gdn_layers, &mut gdn_scratch[vi], true, validate_inputs) {
                return (Err(e), None);
            }
            std::mem::swap(&mut prev_gdn[vi], &mut gdn_scratch[vi]);
        }
        return (Ok(()), Some(caller_task()));
    }
    let work: Vec<_> = prev_gdn
        .iter_mut()
        .zip(gdn_traces.iter())
        .zip(gdn_scratch.iter_mut())
        .collect();
    let count = work.len();
    let queue = std::sync::Mutex::new(work);
    let has_err = std::sync::atomic::AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<TtsError>> = std::sync::Mutex::new(None);
    let caller_out = pool.dispatch_overlapped(
        count,
        &|_| {
            if has_err.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            let Some(((p, t), d)) = queue.lock().unwrap_or_else(|e| e.into_inner()).pop() else { return; };
            if let Err(e) = rollback_gdn_state_inner(p, t, accepted_m, gdn_layers, d, true, validate_inputs) {
                has_err.store(true, std::sync::atomic::Ordering::Release);
                let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                if g.is_none() { *g = Some(e); }
                return;
            }
            std::mem::swap(p, d);
        },
        &|| has_err.load(std::sync::atomic::Ordering::Acquire),
        caller_task,
    );
    let cpu_res = match first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
    };
    (cpu_res, caller_out)
}

#[derive(Debug, Clone)]
pub struct VerifyOutput { pub logits: Vec<f32>, pub eos_logits: Vec<(f32, f32)>, pub taps: Vec<f32>, pub gdn_outs: Vec<Vec<f32>>, pub gdn_traces: Vec<Vec<f32>> }
#[derive(Debug, Clone)]
pub struct VerifySingleOutput { pub logits: Vec<f32>, pub eos_logit: (f32, f32), pub gdn_outs: Vec<Vec<f32>> }
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DsparkStats { pub rounds: usize, pub drafted: usize, pub accepted: usize, pub rollbacks: usize, pub tail_steps: usize }
#[derive(Debug, Clone)]
pub struct DsparkResult { pub tokens: Vec<usize>, pub stats: DsparkStats }

/// Abstract backend for lossless DSpark speculative decoding (real NPU or deterministic fake).
pub trait DsparkBackend {
    fn block_size(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn capacity(&self) -> usize;
    fn gdn_layers_per_shard(&self) -> usize;
    fn num_visits(&self) -> usize;
    fn draft_logits(&mut self, pos: usize, anchor_tok: usize, cancel: &CancelToken) -> Result<Vec<f32>, TtsError>;
    fn verify_block(&mut self, pos: usize, tokens: &[usize], gdn_overrides: &[Option<&[f32]>], cancel: &CancelToken) -> Result<VerifyOutput, TtsError>;
    fn verify_block_into(
        &mut self,
        pos: usize,
        tokens: &[usize],
        gdn_overrides: &[Option<&[f32]>],
        out: &mut VerifyOutput,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        *out = self.verify_block(pos, tokens, gdn_overrides, cancel)?;
        Ok(())
    }
    fn verify_single(&mut self, pos: usize, token: usize, gdn_overrides: &[Option<&[f32]>], cancel: &CancelToken) -> Result<VerifySingleOutput, TtsError>;
    fn append_kv(&mut self, pos: usize, taps: &[f32], m: usize, cancel: &CancelToken) -> Result<(), TtsError>;
    /// Return `true` when `verify_block` / `verify_block_into` already validates that every
    /// element of `gdn_outs` and `gdn_traces` is finite (e.g. via `CompiledSubgraph::run_guarded`).
    /// Callers may then skip the redundant full-buffer FP32 scan while keeping all shape checks,
    /// rollback internal checks, and FP16 conversion overflow guards.
    fn outputs_prevalidated_finite(&self) -> bool { false }
}

#[inline]
fn next_uniform(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 40) as f32 / 16_777_216.0
}

fn sampling_probs_into(
    scores: &mut [f32],
    history: &[usize],
    params: &SampleParams,
    probs: &mut [f32],
    order: &mut Vec<usize>,
) -> Result<(), TtsError> {
    params.validate()?;
    debug_assert_eq!(scores.len(), probs.len());
    probs.fill(0.0);
    if scores.is_empty() { return Ok(()); }
    if scores.iter().any(|v| v.is_nan() || *v == f32::INFINITY) {
        return Err(invalid("non-finite logit in sampling_probs"));
    }
    let pen = params.rep_penalty.max(1e-6);
    for &i in history.iter().rev().take(params.rep_window) {
        if let Some(v) = scores.get_mut(i) { if v.is_finite() { *v = if *v < 0.0 { *v * pen } else { *v / pen }; } }
    }
    let (mut max_val, mut max_idx) = (f32::NEG_INFINITY, 0usize);
    for (i, &v) in scores.iter().enumerate() {
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }
    if !max_val.is_finite() { return Err(invalid("no finite logits to sample")); }
    if params.temperature <= 0.0 {
        if max_val == 0.0 && max_val.is_sign_negative() {
            if let Some(pos_zero) = scores.iter().position(|&v| v.to_bits() == 0) {
                max_idx = pos_zero;
            }
        }
        probs[max_idx] = 1.0;
        return Ok(());
    }
    let k = params.top_k.clamp(1, scores.len());
    order.clear();
    if k < scores.len() {
        let thr = max_val - (params.temperature * 8.0).max(6.0);
        if thr.is_finite() {
            for (i, &v) in scores.iter().enumerate() {
                if v >= thr {
                    order.push(i);
                }
            }
        }
        if order.len() < k {
            order.clear();
            order.extend(0..scores.len());
        }
    } else {
        order.extend(0..scores.len());
    }
    if k < order.len() { order.select_nth_unstable_by(k, |&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j))); order.truncate(k); }
    order.sort_unstable_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
    let max = scores[order[0]];
    if !max.is_finite() { return Err(invalid("no finite logits to sample")); }
    let (mut total, mut sum, mut cutoff) = (0.0f32, 0.0f32, 0usize);
    for &i in order.iter() { scores[i] = ((scores[i] - max) / params.temperature).exp(); total += scores[i]; }
    if !total.is_finite() || total <= 0.0 { return Err(invalid("invalid softmax normalizer")); }
    for (idx, &i) in order.iter().enumerate() { sum += scores[i]; cutoff = idx + 1; if sum >= total * params.top_p { break; } }
    let inv = 1.0 / sum;
    for &i in &order[..cutoff] { probs[i] = scores[i] * inv; }
    Ok(())
}

/// Compute normalized sampling probabilities matching `music::choose` exactly.
/// Rejects `NaN`, `+Inf`, and all-`-Inf` inputs while allowing intentional `-Inf` EOS masking.
pub fn sampling_probs(mut scores: Vec<f32>, history: &[usize], params: &SampleParams) -> Result<Vec<f32>, TtsError> {
    let mut probs = vec![0.0f32; scores.len()];
    let mut order = Vec::with_capacity(scores.len());
    sampling_probs_into(&mut scores, history, params, &mut probs, &mut order)?;
    Ok(probs)
}

fn sample_weights(weights: &[f32], sum: f32, seed: &mut u64) -> usize {
    let mut draw = next_uniform(seed) * sum;
    let mut fallback = 0usize;
    for (i, &w) in weights.iter().enumerate() {
        if w > 0.0 { fallback = i; draw -= w; if draw < 0.0 { return i; } }
    }
    fallback
}

fn sample_residual(p: &[f32], q: &[f32], seed: &mut u64) -> usize {
    let mut sum = 0.0f32;
    for (i, &pv) in p.iter().enumerate() {
        sum += (pv - q.get(i).copied().unwrap_or(0.0)).max(0.0);
    }
    if sum <= 0.0 { return sample_weights(p, 1.0, seed); }
    let mut draw = next_uniform(seed) * sum;
    let mut fallback = 0usize;
    for (i, &pv) in p.iter().enumerate() {
        let d = (pv - q.get(i).copied().unwrap_or(0.0)).max(0.0);
        if d > 0.0 { fallback = i; draw -= d; if draw < 0.0 { return i; } }
    }
    fallback
}

fn fill_target_row_with_eos(base: &[f32], step: usize, eos: (f32, f32), row: &mut [f32]) -> Result<(), TtsError> {
    ensure_finite("target logits", base)?;
    if !eos.0.is_finite() || !eos.1.is_finite() { return Err(invalid("non-finite CPU EOS/im_end logit")); }
    let v = base.len();
    row[..v].copy_from_slice(base);
    if step < 2 {
        row[v] = f32::NEG_INFINITY;
        row[v + 1] = f32::NEG_INFINITY;
    } else {
        row[v] = eos.0;
        row[v + 1] = eos.1;
    }
    Ok(())
}

/// Run lossless DSpark speculative decoding for `depth=1` or `depth=2` targets.
#[allow(clippy::too_many_arguments)]
pub fn generate_dspark_in_memory(
    backend: &mut dyn DsparkBackend, markov: &MarkovHead, prefix_len: usize, first_token: usize,
    prev_gdn: Vec<Vec<f32>>, max_tokens: usize, seed: u64, params: SampleParams,
    on_progress: Option<&mut dyn FnMut(usize, usize)>, cancel: &CancelToken,
) -> Result<DsparkResult, TtsError> {
    generate_dspark_in_memory_with_override(
        backend, markov, prefix_len, first_token, prev_gdn, false, max_tokens, seed, params, on_progress, cancel,
    )
}

/// Stateful incremental lossless DSpark speculative decoding session.
pub struct DsparkSession {
    b: usize,
    v: usize,
    cap: usize,
    n_visits: usize,
    gdn_layers: usize,
    exp_gdn: usize,
    exp_tr: usize,
    prefix_len: usize,
    max_tokens: usize,
    history: Vec<usize>,
    prev_gdn: Vec<Vec<f32>>,
    has_override: bool,
    rng: u64,
    stats: DsparkStats,
    finished: bool,
    poisoned: bool,
    initial_progress_emitted: bool,
    gdn_scratch: Vec<Vec<f32>>,
    verify: VerifyOutput,
    draft_row: Vec<f32>,
    draft_probs: Vec<Vec<f32>>,
    target_row: Vec<f32>,
    target_probs: Vec<f32>,
    order_scratch: Vec<usize>,
    block_toks: Vec<usize>,
    draft_hist: Vec<usize>,
    pool: DsparkWorkerPool,
}

impl DsparkSession {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        backend: &dyn DsparkBackend,
        markov: &MarkovHead,
        prefix_len: usize,
        first_token: usize,
        mut prev_gdn: Vec<Vec<f32>>,
        initial_has_override: bool,
        max_tokens: usize,
        seed: u64,
    ) -> Result<Self, TtsError> {
        let (b, v, cap, n_visits, gdn_layers) = (
            backend.block_size(),
            backend.vocab_size(),
            backend.capacity(),
            backend.num_visits(),
            backend.gdn_layers_per_shard(),
        );
        if b < 2 || v == 0 || markov.vocab() != v || prefix_len == 0 || max_tokens == 0 || first_token >= v || n_visits == 0 || gdn_layers == 0 {
            return Err(invalid("invalid DSpark generation dimensions or first_token"));
        }
        if prefix_len.checked_add(max_tokens).is_none_or(|t| t > cap) {
            return Err(invalid(format!("prefix_len ({prefix_len}) + max_tokens ({max_tokens}) > capacity ({cap})")));
        }
        let exp_gdn = gdn_layers.checked_mul(GDN_LAYER_ELEMS).ok_or_else(|| invalid("gdn size overflow"))?;
        let exp_tr = gdn_layers.checked_mul(TRACE_LAYER_ELEMS).ok_or_else(|| invalid("trace size overflow"))?;
        if prev_gdn.len() != n_visits || prev_gdn.iter().any(|s| s.len() != exp_gdn) {
            return Err(invalid("initial GDN state count or shape mismatch"));
        }
        for s in &mut prev_gdn {
            roundtrip_f16_vec(s)?;
        }
        let mut history = Vec::with_capacity(max_tokens);
        history.push(first_token);
        let finished = history.len() >= max_tokens;
        Ok(Self {
            b,
            v,
            cap,
            n_visits,
            gdn_layers,
            exp_gdn,
            exp_tr,
            prefix_len,
            max_tokens,
            history,
            prev_gdn,
            has_override: initial_has_override,
            rng: seed,
            stats: DsparkStats::default(),
            finished,
            poisoned: false,
            initial_progress_emitted: false,
            gdn_scratch: vec![vec![0.0f32; exp_gdn]; n_visits],
            verify: VerifyOutput { logits: Vec::new(), eos_logits: Vec::new(), taps: Vec::new(), gdn_outs: Vec::new(), gdn_traces: Vec::new() },
            draft_row: vec![0.0f32; v],
            draft_probs: vec![vec![0.0f32; v]; b - 1],
            target_row: vec![0.0f32; v + 2],
            target_probs: vec![0.0f32; v + 2],
            order_scratch: Vec::with_capacity(v + 2),
            block_toks: Vec::with_capacity(b),
            draft_hist: Vec::with_capacity(max_tokens + b),
            pool: DsparkWorkerPool::new(3),
        })
    }

    pub fn tokens(&self) -> &[usize] { &self.history }
    pub fn is_finished(&self) -> bool { self.finished }
    pub fn into_result(self) -> DsparkResult { DsparkResult { tokens: self.history, stats: self.stats } }

    /// Advance speculative decoding until `tokens().len() >= target_tokens.min(max_tokens)`
    /// or EOS/completion. Returns `true` iff generation has finished.
    #[allow(clippy::too_many_arguments)]
    pub fn step_until<'p, 's>(
        &mut self,
        backend: &mut dyn DsparkBackend,
        markov: &MarkovHead,
        target_tokens: usize,
        params: SampleParams,
        on_progress: Option<&mut (dyn FnMut(usize, usize) + 'p)>,
        on_step: Option<&mut (dyn FnMut() -> Result<(), TtsError> + 's)>,
        cancel: &CancelToken,
    ) -> Result<bool, TtsError> {
        if self.poisoned {
            return Err(invalid("DsparkSession is poisoned after a previous error or cancellation"));
        }
        params.validate()?;
        if backend.block_size() != self.b
            || backend.vocab_size() != self.v
            || backend.capacity() != self.cap
            || backend.num_visits() != self.n_visits
            || backend.gdn_layers_per_shard() != self.gdn_layers
            || markov.vocab() != self.v
        {
            return Err(invalid("DSpark backend or Markov dims changed across step_until calls"));
        }
        // Stay poisoned across execution so any error, cancellation, or unwind leaves
        // potentially half-rolled-back state permanently unusable.
        self.poisoned = true;
        let res = self.step_until_inner(
            backend,
            markov,
            target_tokens,
            params,
            on_progress,
            on_step,
            cancel,
        );
        if res.is_ok() {
            self.poisoned = false;
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn step_until_inner<'p, 's>(
        &mut self,
        backend: &mut dyn DsparkBackend,
        markov: &MarkovHead,
        target_tokens: usize,
        params: SampleParams,
        mut on_progress: Option<&mut (dyn FnMut(usize, usize) + 'p)>,
        mut on_step: Option<&mut (dyn FnMut() -> Result<(), TtsError> + 's)>,
        cancel: &CancelToken,
    ) -> Result<bool, TtsError> {
        if !self.initial_progress_emitted {
            self.initial_progress_emitted = true;
            if let Some(cb) = on_progress.as_deref_mut() {
                cb(self.history.len(), self.max_tokens);
            }
        }
        if self.finished {
            return Ok(true);
        }
        let (b, v, cap, n_visits, gdn_layers, exp_gdn, exp_tr) =
            (self.b, self.v, self.cap, self.n_visits, self.gdn_layers, self.exp_gdn, self.exp_tr);
        let limit = target_tokens.min(self.max_tokens);
        while self.history.len() < limit && !self.finished {
            if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
            let pos = self.prefix_len + self.history.len() - 1;
            let anchor = *self.history.last().unwrap();
            let ov: Vec<Option<&[f32]>> = if self.has_override {
                self.prev_gdn.iter().map(|s| Some(s.as_slice())).collect()
            } else {
                vec![None; n_visits]
            };
            // Single-step tail when remaining capacity < block_size (target-only, no taps/append_kv).
            if pos + b > cap {
                let single = backend.verify_single(pos, anchor, &ov, cancel)?;
                if single.logits.len() != v || single.gdn_outs.len() != n_visits || single.gdn_outs.iter().any(|o| o.len() != exp_gdn) {
                    return Err(invalid("verify_single returned malformed tensor dimensions"));
                }
                ensure_finite("single logits", &single.logits)?;
                if !single.eos_logit.0.is_finite() || !single.eos_logit.1.is_finite() { return Err(invalid("non-finite single eos_logit")); }
                copy_roundtrip_f16_parallel(&single.gdn_outs, &mut self.gdn_scratch, Some(&self.pool))?;
                fill_target_row_with_eos(&single.logits, self.history.len(), single.eos_logit, &mut self.target_row)?;
                sampling_probs_into(&mut self.target_row, &self.history, &params, &mut self.target_probs, &mut self.order_scratch)?;
                let next = sample_weights(&self.target_probs, 1.0, &mut self.rng);
                self.stats.tail_steps += 1;
                std::mem::swap(&mut self.prev_gdn, &mut self.gdn_scratch);
                self.has_override = false;
                if next >= v {
                    self.finished = true;
                    if let Some(cb) = on_step.as_deref_mut() { cb()?; }
                    break;
                }
                self.history.push(next);
                if let Some(cb) = on_progress.as_deref_mut() { cb(self.history.len(), self.max_tokens); }
                if self.history.len() >= self.max_tokens {
                    self.finished = true;
                }
                if let Some(cb) = on_step.as_deref_mut() { cb()?; }
                continue;
            }
            let draft_base = backend.draft_logits(pos, anchor, cancel)?;
            if draft_base.len() != b * v { return Err(invalid(format!("draft_logits len {} != {}", draft_base.len(), b * v))); }
            ensure_finite("draft logits", &draft_base)?;
            self.block_toks.clear();
            self.block_toks.push(anchor);
            self.draft_hist.clear();
            self.draft_hist.extend_from_slice(&self.history);
            for (idx, q_buf) in self.draft_probs.iter_mut().enumerate() {
                self.draft_row.copy_from_slice(&draft_base[idx * v..(idx + 1) * v]);
                markov.add_bias_with_pool(self.block_toks[idx], &mut self.draft_row, Some(&self.pool))?;
                sampling_probs_into(&mut self.draft_row, &self.draft_hist, &params, q_buf, &mut self.order_scratch)?;
                let tok = sample_weights(q_buf, 1.0, &mut self.rng);
                self.block_toks.push(tok);
                self.draft_hist.push(tok);
            }
            backend.verify_block_into(pos, &self.block_toks, &ov, &mut self.verify, cancel)?;
            if self.verify.logits.len() != b * v || self.verify.eos_logits.len() != b || self.verify.gdn_outs.len() != n_visits
                || self.verify.gdn_outs.iter().any(|o| o.len() != exp_gdn) || self.verify.gdn_traces.len() != n_visits
                || self.verify.gdn_traces.iter().any(|t| t.len() != exp_tr) || self.verify.taps.is_empty() || !self.verify.taps.len().is_multiple_of(b)
            {
                return Err(invalid("verify_block returned malformed tensor dimensions"));
            }
            // Validate every raw verify tensor before acceptance, progress callbacks, or append_kv.
            ensure_finite("verify logits", &self.verify.logits)?;
            if self.verify.eos_logits.iter().any(|&(a, b)| !a.is_finite() || !b.is_finite()) { return Err(invalid("non-finite verify eos_logits")); }
            ensure_finite("verify taps", &self.verify.taps)?;
            if !backend.outputs_prevalidated_finite() {
                ensure_all_finite_parallel("verify gdn_out", &self.verify.gdn_outs, Some(&self.pool))?;
                ensure_all_finite_parallel("verify gdn_trace", &self.verify.gdn_traces, Some(&self.pool))?;
            }
            let taps_dim = self.verify.taps.len() / b;
            self.stats.rounds += 1;
            self.stats.drafted += b - 1;
            let (mut m, mut stopped) = (0usize, false);
            for slot in 0..b {
                // Keep exact block boundaries relative to max_tokens (not step target_tokens).
                if self.history.len() >= self.max_tokens { break; }
                fill_target_row_with_eos(&self.verify.logits[slot * v..(slot + 1) * v], self.history.len(), self.verify.eos_logits[slot], &mut self.target_row)?;
                sampling_probs_into(&mut self.target_row, &self.history, &params, &mut self.target_probs, &mut self.order_scratch)?;
                if slot + 1 < b {
                    let (d_tok, q) = (self.block_toks[slot + 1], &self.draft_probs[slot]);
                    let accept = if params.temperature <= 0.0 {
                        self.target_probs[d_tok] >= 1.0 && self.target_probs[v] == 0.0 && self.target_probs[v + 1] == 0.0
                    } else {
                        q[d_tok] > 0.0 && next_uniform(&mut self.rng) < (self.target_probs[d_tok] / q[d_tok]).min(1.0)
                    };
                    m = slot + 1;
                    if accept {
                        self.history.push(d_tok);
                        self.stats.accepted += 1;
                        if let Some(cb) = on_progress.as_deref_mut() { cb(self.history.len(), self.max_tokens); }
                        continue;
                    }
                    let repl = if params.temperature <= 0.0 {
                        sample_weights(&self.target_probs, 1.0, &mut self.rng)
                    } else {
                        sample_residual(&self.target_probs, q, &mut self.rng)
                    };
                    if repl >= v {
                        stopped = true;
                    } else {
                        self.history.push(repl);
                        if let Some(cb) = on_progress.as_deref_mut() { cb(self.history.len(), self.max_tokens); }
                    }
                    break;
                }
                m = b;
                let bonus = sample_weights(&self.target_probs, 1.0, &mut self.rng);
                if bonus >= v {
                    stopped = true;
                } else {
                    self.history.push(bonus);
                    if let Some(cb) = on_progress.as_deref_mut() { cb(self.history.len(), self.max_tokens); }
                }
            }
            // Overlap CPU GDN state update/rollback (persistent workers) with NPU `append_kv`
            // (calling thread); the two paths touch completely disjoint buffers.
            let taps_slice = &self.verify.taps[..m * taps_dim];
            let (cpu_res, append_res) = if m == b {
                copy_roundtrip_f16_overlapped(
                    &self.verify.gdn_outs,
                    &mut self.prev_gdn,
                    &self.pool,
                    || backend.append_kv(pos, taps_slice, m, cancel),
                )
            } else {
                rollback_gdn_states_overlapped(
                    &mut self.prev_gdn,
                    &self.verify.gdn_traces,
                    m,
                    gdn_layers,
                    &mut self.gdn_scratch,
                    false,
                    &self.pool,
                    || backend.append_kv(pos, taps_slice, m, cancel),
                )
            };
            cpu_res?;
            if let Some(res) = append_res {
                res?;
            }
            if m == b {
                self.has_override = false;
            } else {
                self.has_override = true;
                self.stats.rollbacks += 1;
            }
            if let Some(cb) = on_step.as_deref_mut() { cb()?; }
            if stopped || self.history.len() >= self.max_tokens {
                self.finished = true;
                break;
            }
        }
        Ok(self.finished)
    }
}

/// Run lossless DSpark speculative decoding with an explicit initial GDN override flag
/// (required when a non-multiple-of-8 prefix rolled back the final `.v8` prefill block).
#[allow(clippy::too_many_arguments)]
pub fn generate_dspark_in_memory_with_override(
    backend: &mut dyn DsparkBackend, markov: &MarkovHead, prefix_len: usize, first_token: usize,
    prev_gdn: Vec<Vec<f32>>, initial_has_override: bool, max_tokens: usize, seed: u64, params: SampleParams,
    on_progress: Option<&mut dyn FnMut(usize, usize)>, cancel: &CancelToken,
) -> Result<DsparkResult, TtsError> {
    params.validate()?;
    let mut session = DsparkSession::new(
        backend, markov, prefix_len, first_token, prev_gdn, initial_has_override, max_tokens, seed,
    )?;
    let _ = session.step_until(backend, markov, max_tokens, params, on_progress, None, cancel)?;
    Ok(session.into_result())
}

pub mod flash;

#[cfg(test)]
mod tests;
