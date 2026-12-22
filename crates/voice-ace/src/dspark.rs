//! Lossless DSpark speculative decoding helpers for ACE Music Flash.
//!
//! Matches `tools/ace-flash/npu/export_dspark.py` (`mlx-dspark==0.21.3` semantics:
//! raw draft block embeddings without `hidden_norm`, full bidirectional block
//! attention, `ACMK0001` FP16 Markov head) and `cache_graph.py` / `tower.py`
//! WY Gated DeltaNet + causal conv1d rollback trace layout.

use std::path::Path;
use voice_contract::{CancelToken, TtsError};
use voice_hal::quant::{f16_from_f32_finite, f16_to_f32};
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f16x8_to_f32x4_pair(
    hw: core::arch::aarch64::uint16x8_t,
) -> (core::arch::aarch64::float32x4_t, core::arch::aarch64::float32x4_t) {
    let lo: core::arch::aarch64::float32x4_t;
    let hi: core::arch::aarch64::float32x4_t;
    unsafe {
        core::arch::asm!(
            "fcvtl {lo:v}.4s, {hw:v}.4h",
            "fcvtl2 {hi:v}.4s, {hw:v}.8h",
            hw = in(vreg) hw,
            lo = out(vreg) lo,
            hi = out(vreg) hi,
            options(pure, nomem, nostack),
        );
    }
    (lo, hi)
}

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
        let mut workers = Vec::with_capacity(extra_workers);
        for _ in 0..extra_workers {
            let shared = std::sync::Arc::clone(&inner);
            match std::thread::Builder::new()
                .name("dspark-cpu".to_string())
                .spawn(move || Self::worker_loop(shared))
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f16_roundtrip_4_checked(
    v: core::arch::aarch64::float32x4_t,
) -> (core::arch::aarch64::float32x4_t, core::arch::aarch64::uint16x4_t) {
    let h: core::arch::aarch64::uint16x4_t;
    let out: core::arch::aarch64::float32x4_t;
    unsafe {
        core::arch::asm!(
            "fcvtn {h:v}.4h, {v:v}.4s",
            "fcvtl {o:v}.4s, {h:v}.4h",
            v = in(vreg) v,
            h = out(vreg) h,
            o = out(vreg) out,
            options(pure, nomem, nostack),
        );
    }
    (out, h)
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn all_f32_finite_neon(vals: &[f32]) -> bool {
    use core::arch::aarch64::*;
    let n = vals.len();
    let ptr = vals.as_ptr();
    let mut i = 0usize;
    unsafe {
        let exp_mask = vdupq_n_u32(0x7F80_0000u32);
        let mut bad = vdupq_n_u32(0u32);
        while i + 16 <= n {
            let v0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i))), exp_mask), exp_mask);
            let v1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 4))), exp_mask), exp_mask);
            let v2 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 8))), exp_mask), exp_mask);
            let v3 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 12))), exp_mask), exp_mask);
            bad = vorrq_u32(bad, vorrq_u32(vorrq_u32(v0, v1), vorrq_u32(v2, v3)));
            i += 16;
        }
        while i + 4 <= n {
            let v0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i))), exp_mask), exp_mask);
            bad = vorrq_u32(bad, v0);
            i += 4;
        }
        if vmaxvq_u32(bad) != 0 {
            return false;
        }
    }
    vals[i..].iter().all(|v| v.is_finite())
}

#[inline]
fn roundtrip_f16_slice(vals: &mut [f32]) -> Result<(), TtsError> {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let n = vals.len();
        let ptr = vals.as_mut_ptr();
        let mut i = 0usize;
        unsafe {
            let limit = vdupq_n_f32(65_520.0);
            let exp_mask = vdup_n_u16(0x7C00u16);
            let mut ok = vdupq_n_u32(u32::MAX);
            let mut bad_h = vdup_n_u16(0u16);
            while i + 8 <= n {
                let v0 = vld1q_f32(ptr.add(i));
                let v1 = vld1q_f32(ptr.add(i + 4));
                ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v0), limit));
                ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v1), limit));
                let (r0, h0) = f16_roundtrip_4_checked(v0);
                let (r1, h1) = f16_roundtrip_4_checked(v1);
                bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h0, exp_mask), exp_mask));
                bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h1, exp_mask), exp_mask));
                vst1q_f32(ptr.add(i), r0);
                vst1q_f32(ptr.add(i + 4), r1);
                i += 8;
            }
            while i + 4 <= n {
                let v0 = vld1q_f32(ptr.add(i));
                ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v0), limit));
                let (r0, h0) = f16_roundtrip_4_checked(v0);
                bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h0, exp_mask), exp_mask));
                vst1q_f32(ptr.add(i), r0);
                i += 4;
            }
            if vminvq_u32(ok) != u32::MAX || vmaxv_u16(bad_h) != 0 {
                return Err(invalid("GDN state non-finite or overflows FP16"));
            }
        }
        for v in vals[i..].iter_mut() {
            if !v.is_finite() || v.abs() >= 65_520.0 {
                return Err(invalid("GDN state non-finite or overflows FP16"));
            }
            let h = f16_from_f32_finite(*v);
            if !is_f16_finite(h) {
                return Err(invalid("GDN state non-finite or overflows FP16"));
            }
            *v = f16_to_f32(h);
        }
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for v in vals.iter_mut() {
            if !v.is_finite() || v.abs() >= 65_520.0 {
                return Err(invalid("GDN state non-finite or overflows FP16"));
            }
            let h = f16_from_f32_finite(*v);
            if !is_f16_finite(h) {
                return Err(invalid("GDN state non-finite or overflows FP16"));
            }
            *v = f16_to_f32(h);
        }
        Ok(())
    }
}

#[inline]
fn copy_roundtrip_f16_slice(src: &[f32], dst: &mut [f32]) -> Result<(), TtsError> {
    if src.len() != dst.len() {
        return Err(invalid("copy_roundtrip_f16_slice length mismatch"));
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        unsafe {
            let limit = vdupq_n_f32(65_520.0);
            let exp_mask = vdup_n_u16(0x7C00u16);
            let mut ok = vdupq_n_u32(u32::MAX);
            let mut bad_h = vdup_n_u16(0u16);
            while i + 8 <= n {
                let v0 = vld1q_f32(sp.add(i));
                let v1 = vld1q_f32(sp.add(i + 4));
                ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v0), limit));
                ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v1), limit));
                let (r0, h0) = f16_roundtrip_4_checked(v0);
                let (r1, h1) = f16_roundtrip_4_checked(v1);
                bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h0, exp_mask), exp_mask));
                bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h1, exp_mask), exp_mask));
                vst1q_f32(dp.add(i), r0);
                vst1q_f32(dp.add(i + 4), r1);
                i += 8;
            }
            while i + 4 <= n {
                let v0 = vld1q_f32(sp.add(i));
                ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v0), limit));
                let (r0, h0) = f16_roundtrip_4_checked(v0);
                bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h0, exp_mask), exp_mask));
                vst1q_f32(dp.add(i), r0);
                i += 4;
            }
            if vminvq_u32(ok) != u32::MAX || vmaxv_u16(bad_h) != 0 {
                return Err(invalid("GDN state non-finite or overflows FP16"));
            }
        }
        for (d, &s) in dst[i..].iter_mut().zip(&src[i..]) {
            if !s.is_finite() || s.abs() >= 65_520.0 {
                return Err(invalid("GDN state non-finite or overflows FP16"));
            }
            let h = f16_from_f32_finite(s);
            if !is_f16_finite(h) {
                return Err(invalid("GDN state non-finite or overflows FP16"));
            }
            *d = f16_to_f32(h);
        }
        Ok(())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (d, &s) in dst.iter_mut().zip(src) {
            if !s.is_finite() || s.abs() >= 65_520.0 {
                return Err(invalid("GDN state non-finite or overflows FP16"));
            }
            let h = f16_from_f32_finite(s);
            if !is_f16_finite(h) {
                return Err(invalid("GDN state non-finite or overflows FP16"));
            }
            *d = f16_to_f32(h);
        }
        Ok(())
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
    let chunk = n.div_ceil(4);
    let first_err: std::sync::Mutex<Option<TtsError>> = std::sync::Mutex::new(None);
    let work: Vec<_> = dst.chunks_mut(chunk).zip(src.chunks(chunk)).collect();
    let count = work.len();
    let queue = std::sync::Mutex::new(work);
    pool.dispatch(count, &|_| {
        let Some((dc, sc_s)) = queue.lock().unwrap_or_else(|e| e.into_inner()).pop() else { return; };
        for (d, s) in dc.iter_mut().zip(sc_s) {
            if let Err(e) = copy_roundtrip_f16_slice(s, d) {
                let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                if g.is_none() { *g = Some(e); }
                return;
            }
        }
    });
    if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) { Err(e) } else { Ok(()) }
}

fn ensure_finite(label: &str, vals: &[f32]) -> Result<(), TtsError> {
    #[cfg(target_arch = "aarch64")]
    let ok = all_f32_finite_neon(vals);
    #[cfg(not(target_arch = "aarch64"))]
    let ok = vals.iter().all(|v| v.is_finite());
    if ok { Ok(()) } else { Err(invalid(format!("non-finite {label}"))) }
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
            #[cfg(target_arch = "aarch64")]
            let ok = all_f32_finite_neon(s);
            #[cfg(not(target_arch = "aarch64"))]
            let ok = s.iter().all(|v| v.is_finite());
            if !ok { bad.store(true, std::sync::atomic::Ordering::Relaxed); return; }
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

    #[inline]
    fn add_bias_chunk(w1: &[f32], w2_chunk: &[u16], out_chunk: &mut [f32], dim: usize) {
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            let w1_ptr = w1.as_ptr();
            for (dst, w2) in out_chunk.iter_mut().zip(w2_chunk.chunks_exact(dim)) {
                let w2_ptr = w2.as_ptr();
                let mut j = 0usize;
                let mut acc = unsafe {
                    let mut a0 = vdupq_n_f32(0.0);
                    let mut a1 = vdupq_n_f32(0.0);
                    let mut a2 = vdupq_n_f32(0.0);
                    let mut a3 = vdupq_n_f32(0.0);
                    while j + 16 <= dim {
                        let hw0 = vld1q_u16(w2_ptr.add(j));
                        let (lo0, hi0) = f16x8_to_f32x4_pair(hw0);
                        a0 = vfmaq_f32(a0, vld1q_f32(w1_ptr.add(j)), lo0);
                        a1 = vfmaq_f32(a1, vld1q_f32(w1_ptr.add(j + 4)), hi0);
                        let hw1 = vld1q_u16(w2_ptr.add(j + 8));
                        let (lo1, hi1) = f16x8_to_f32x4_pair(hw1);
                        a2 = vfmaq_f32(a2, vld1q_f32(w1_ptr.add(j + 8)), lo1);
                        a3 = vfmaq_f32(a3, vld1q_f32(w1_ptr.add(j + 12)), hi1);
                        j += 16;
                    }
                    while j + 8 <= dim {
                        let hw0 = vld1q_u16(w2_ptr.add(j));
                        let (lo0, hi0) = f16x8_to_f32x4_pair(hw0);
                        a0 = vfmaq_f32(a0, vld1q_f32(w1_ptr.add(j)), lo0);
                        a1 = vfmaq_f32(a1, vld1q_f32(w1_ptr.add(j + 4)), hi0);
                        j += 8;
                    }
                    vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
                };
                while j < dim {
                    acc += w1[j] * f16_to_f32(w2[j]);
                    j += 1;
                }
                *dst += acc;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for (dst, w2) in out_chunk.iter_mut().zip(w2_chunk.chunks_exact(dim)) {
                let acc: f32 = w1.iter().zip(w2).map(|(&a, &b)| a * f16_to_f32(b)).sum();
                *dst += acc;
            }
        }
    }

    /// Add `dot(w1[prev_token], w2[v])` into `out[v]` for all `v in 0..vocab`.
    ///
    /// Note: `MarkovHead` biases **only** the speculative draft distribution `q` (which
    /// rejection sampling corrects to the exact target distribution `p`). On `aarch64`,
    /// contiguous NEON lane accumulation (`vfmaq_f32` + pairwise horizontal reduction) may
    /// differ in low-order FP32 ULPs from left-to-right scalar summation.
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
        let mut stack_w1 = [0.0f32; 512];
        let heap_w1: Vec<f32>;
        let w1: &[f32] = if dim <= stack_w1.len() {
            for (d, &h) in stack_w1[..dim].iter_mut().zip(w1_src) { *d = f16_to_f32(h); }
            &stack_w1[..dim]
        } else {
            heap_w1 = w1_src.iter().map(|&h| f16_to_f32(h)).collect();
            &heap_w1
        };
        if let Some(pool) = pool.filter(|_| self.vocab >= 2048) {
            let rows_per_chunk = self.vocab.div_ceil(4);
            let w2_chunk_elems = rows_per_chunk * dim;
            let work: Vec<_> = out.chunks_mut(rows_per_chunk).zip(self.w2_f16.chunks(w2_chunk_elems)).collect();
            let count = work.len();
            let queue = std::sync::Mutex::new(work);
            pool.dispatch(count, &|_| {
                let Some((oc, wc)) = queue.lock().unwrap_or_else(|e| e.into_inner()).pop() else { return; };
                Self::add_bias_chunk(w1, wc, oc, dim);
            });
        } else {
            Self::add_bias_chunk(w1, &self.w2_f16, out, dim);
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
    #[cfg(target_arch = "aarch64")]
    let mut neon_ok = unsafe { core::arch::aarch64::vdupq_n_u32(u32::MAX) };
    #[cfg(target_arch = "aarch64")]
    let mut neon_bad_h = unsafe { core::arch::aarch64::vdup_n_u16(0u16) };
    #[cfg(target_arch = "aarch64")]
    let f16_exp_mask = unsafe { core::arch::aarch64::vdup_n_u16(0x7C00u16) };
    #[cfg(target_arch = "aarch64")]
    let limit = unsafe { core::arch::aarch64::vdupq_n_f32(65_520.0) };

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
            #[cfg(target_arch = "aarch64")]
            {
                use core::arch::aarch64::*;
                const { assert!(D.is_multiple_of(16)); }
                for i in 0..D {
                    let sr_ptr = prev_state[s_off + i * D..].as_ptr();
                    let dr_ptr = out_state[s_off + i * D..].as_mut_ptr();
                    let mut j = 0usize;
                    unsafe {
                        while j < D {
                            let mut d0 = vmulq_n_f32(vld1q_f32(sr_ptr.add(j)), damp);
                            let mut d1 = vmulq_n_f32(vld1q_f32(sr_ptr.add(j + 4)), damp);
                            let mut d2 = vmulq_n_f32(vld1q_f32(sr_ptr.add(j + 8)), damp);
                            let mut d3 = vmulq_n_f32(vld1q_f32(sr_ptr.add(j + 12)), damp);
                            for t in 0..accepted_m {
                                let kw_ti = *kw.get_unchecked(t * D + i);
                                let ur_ptr = u_t.as_ptr().add(kh + t * D + j);
                                // Keep separate IEEE-754 mul + add (no FMA) to match scalar rollback bit-for-bit.
                                d0 = vaddq_f32(d0, vmulq_n_f32(vld1q_f32(ur_ptr), kw_ti));
                                d1 = vaddq_f32(d1, vmulq_n_f32(vld1q_f32(ur_ptr.add(4)), kw_ti));
                                d2 = vaddq_f32(d2, vmulq_n_f32(vld1q_f32(ur_ptr.add(8)), kw_ti));
                                d3 = vaddq_f32(d3, vmulq_n_f32(vld1q_f32(ur_ptr.add(12)), kw_ti));
                            }
                            if fuse_roundtrip_f16 {
                                neon_ok = vandq_u32(neon_ok, vcltq_f32(vabsq_f32(d0), limit));
                                neon_ok = vandq_u32(neon_ok, vcltq_f32(vabsq_f32(d1), limit));
                                neon_ok = vandq_u32(neon_ok, vcltq_f32(vabsq_f32(d2), limit));
                                neon_ok = vandq_u32(neon_ok, vcltq_f32(vabsq_f32(d3), limit));
                                let (r0, h0) = f16_roundtrip_4_checked(d0);
                                let (r1, h1) = f16_roundtrip_4_checked(d1);
                                let (r2, h2) = f16_roundtrip_4_checked(d2);
                                let (r3, h3) = f16_roundtrip_4_checked(d3);
                                neon_bad_h = vorr_u16(neon_bad_h, vceq_u16(vand_u16(h0, f16_exp_mask), f16_exp_mask));
                                neon_bad_h = vorr_u16(neon_bad_h, vceq_u16(vand_u16(h1, f16_exp_mask), f16_exp_mask));
                                neon_bad_h = vorr_u16(neon_bad_h, vceq_u16(vand_u16(h2, f16_exp_mask), f16_exp_mask));
                                neon_bad_h = vorr_u16(neon_bad_h, vceq_u16(vand_u16(h3, f16_exp_mask), f16_exp_mask));
                                d0 = r0;
                                d1 = r1;
                                d2 = r2;
                                d3 = r3;
                            }
                            vst1q_f32(dr_ptr.add(j), d0);
                            vst1q_f32(dr_ptr.add(j + 4), d1);
                            vst1q_f32(dr_ptr.add(j + 8), d2);
                            vst1q_f32(dr_ptr.add(j + 12), d3);
                            j += 16;
                        }
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                for i in 0..D {
                    let (sr, dr) = (&prev_state[s_off + i * D..s_off + (i + 1) * D], &mut out_state[s_off + i * D..s_off + (i + 1) * D]);
                    for j in 0..D { dr[j] = sr[j] * damp; }
                    for t in 0..accepted_m {
                        let (kw_ti, ur) = (kw[t * D + i], &u_t[kh + t * D..kh + (t + 1) * D]);
                        for j in 0..D { dr[j] += kw_ti * ur[j]; }
                    }
                    if fuse_roundtrip_f16 {
                        roundtrip_f16_slice(dr)?;
                    }
                }
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if fuse_roundtrip_f16
        && unsafe {
            core::arch::aarch64::vminvq_u32(neon_ok) != u32::MAX
                || core::arch::aarch64::vmaxv_u16(neon_bad_h) != 0
        }
    {
        return Err(invalid("GDN state non-finite or overflows FP16"));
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

/// Roll back all visits in parallel (up to 4 threads) with fused in-register FP16 round-trip,
/// swapping each rolled-back state into `prev_gdn`.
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
    let chunk = n.div_ceil(4);
    let first_err: std::sync::Mutex<Option<TtsError>> = std::sync::Mutex::new(None);
    let work: Vec<_> = prev_gdn
        .chunks_mut(chunk)
        .zip(gdn_traces.chunks(chunk))
        .zip(gdn_scratch.chunks_mut(chunk))
        .collect();
    let count = work.len();
    let queue = std::sync::Mutex::new(work);
    pool.dispatch(count, &|_| {
        let Some(((pc, tc), dc)) = queue.lock().unwrap_or_else(|e| e.into_inner()).pop() else { return; };
        for ((p, t), d) in pc.iter_mut().zip(tc).zip(dc.iter_mut()) {
            if let Err(e) = rollback_gdn_state_inner(p, t, accepted_m, gdn_layers, d, true, validate_inputs) {
                let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                if g.is_none() { *g = Some(e); }
                return;
            }
            std::mem::swap(p, d);
        }
    });
    if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) { Err(e) } else { Ok(()) }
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
    if params.temperature <= 0.0 {
        let (best, val) = scores.iter().enumerate().max_by(|(i, a), (j, b)| a.total_cmp(b).then(j.cmp(i))).unwrap();
        if !val.is_finite() { return Err(invalid("no finite logits to sample")); }
        probs[best] = 1.0;
        return Ok(());
    }
    let k = params.top_k.clamp(1, scores.len());
    order.clear();
    order.extend(0..scores.len());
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

/// Run lossless DSpark speculative decoding with an explicit initial GDN override flag
/// (required when a non-multiple-of-8 prefix rolled back the final `.v8` prefill block).
#[allow(clippy::too_many_arguments)]
pub fn generate_dspark_in_memory_with_override(
    backend: &mut dyn DsparkBackend, markov: &MarkovHead, prefix_len: usize, first_token: usize,
    mut prev_gdn: Vec<Vec<f32>>, initial_has_override: bool, max_tokens: usize, seed: u64, params: SampleParams,
    mut on_progress: Option<&mut dyn FnMut(usize, usize)>, cancel: &CancelToken,
) -> Result<DsparkResult, TtsError> {
    params.validate()?;
    let (b, v, cap, n_visits, gdn_layers) = (backend.block_size(), backend.vocab_size(), backend.capacity(), backend.num_visits(), backend.gdn_layers_per_shard());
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
    for s in &mut prev_gdn { roundtrip_f16_vec(s)?; }

    let mut history = Vec::with_capacity(max_tokens);
    history.push(first_token);
    if let Some(cb) = on_progress.as_deref_mut() { cb(history.len(), max_tokens); }
    let (mut stats, mut rng, mut has_override) = (DsparkStats::default(), seed, initial_has_override);
    let mut gdn_scratch: Vec<Vec<f32>> = vec![vec![0.0f32; exp_gdn]; n_visits];
    let mut verify = VerifyOutput { logits: Vec::new(), eos_logits: Vec::new(), taps: Vec::new(), gdn_outs: Vec::new(), gdn_traces: Vec::new() };
    let mut draft_row = vec![0.0f32; v];
    let mut draft_probs = vec![vec![0.0f32; v]; b - 1];
    let mut target_row = vec![0.0f32; v + 2];
    let mut target_probs = vec![0.0f32; v + 2];
    let mut order_scratch = Vec::with_capacity(v + 2);
    let mut block_toks = Vec::with_capacity(b);
    let mut draft_hist = Vec::with_capacity(max_tokens + b);
    let pool = DsparkWorkerPool::new(3);

    while history.len() < max_tokens {
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let pos = prefix_len + history.len() - 1;
        let anchor = *history.last().unwrap();
        let ov: Vec<Option<&[f32]>> = if has_override { prev_gdn.iter().map(|s| Some(s.as_slice())).collect() } else { vec![None; n_visits] };
        // Single-step tail when remaining capacity < block_size (target-only, no taps/append_kv).
        if pos + b > cap {
            let single = backend.verify_single(pos, anchor, &ov, cancel)?;
            if single.logits.len() != v || single.gdn_outs.len() != n_visits || single.gdn_outs.iter().any(|o| o.len() != exp_gdn) {
                return Err(invalid("verify_single returned malformed tensor dimensions"));
            }
            ensure_finite("single logits", &single.logits)?;
            if !single.eos_logit.0.is_finite() || !single.eos_logit.1.is_finite() { return Err(invalid("non-finite single eos_logit")); }
            copy_roundtrip_f16_parallel(&single.gdn_outs, &mut gdn_scratch, Some(&pool))?;
            fill_target_row_with_eos(&single.logits, history.len(), single.eos_logit, &mut target_row)?;
            sampling_probs_into(&mut target_row, &history, &params, &mut target_probs, &mut order_scratch)?;
            let next = sample_weights(&target_probs, 1.0, &mut rng);
            stats.tail_steps += 1;
            std::mem::swap(&mut prev_gdn, &mut gdn_scratch);
            has_override = false;
            if next >= v { break; }
            history.push(next);
            if let Some(cb) = on_progress.as_deref_mut() { cb(history.len(), max_tokens); }
            continue;
        }
        let draft_base = backend.draft_logits(pos, anchor, cancel)?;
        if draft_base.len() != b * v { return Err(invalid(format!("draft_logits len {} != {}", draft_base.len(), b * v))); }
        ensure_finite("draft logits", &draft_base)?;
        block_toks.clear();
        block_toks.push(anchor);
        draft_hist.clear();
        draft_hist.extend_from_slice(&history);
        for (idx, q_buf) in draft_probs.iter_mut().enumerate() {
            draft_row.copy_from_slice(&draft_base[idx * v..(idx + 1) * v]);
            markov.add_bias_with_pool(block_toks[idx], &mut draft_row, Some(&pool))?;
            sampling_probs_into(&mut draft_row, &draft_hist, &params, q_buf, &mut order_scratch)?;
            let tok = sample_weights(q_buf, 1.0, &mut rng);
            block_toks.push(tok);
            draft_hist.push(tok);
        }
        backend.verify_block_into(pos, &block_toks, &ov, &mut verify, cancel)?;
        if verify.logits.len() != b * v || verify.eos_logits.len() != b || verify.gdn_outs.len() != n_visits
            || verify.gdn_outs.iter().any(|o| o.len() != exp_gdn) || verify.gdn_traces.len() != n_visits
            || verify.gdn_traces.iter().any(|t| t.len() != exp_tr) || verify.taps.is_empty() || !verify.taps.len().is_multiple_of(b)
        {
            return Err(invalid("verify_block returned malformed tensor dimensions"));
        }
        // Validate every raw verify tensor before acceptance, progress callbacks, or append_kv.
        ensure_finite("verify logits", &verify.logits)?;
        if verify.eos_logits.iter().any(|&(a, b)| !a.is_finite() || !b.is_finite()) { return Err(invalid("non-finite verify eos_logits")); }
        ensure_finite("verify taps", &verify.taps)?;
        ensure_all_finite_parallel("verify gdn_out", &verify.gdn_outs, Some(&pool))?;
        ensure_all_finite_parallel("verify gdn_trace", &verify.gdn_traces, Some(&pool))?;
        let taps_dim = verify.taps.len() / b;
        stats.rounds += 1;
        stats.drafted += b - 1;
        let (mut m, mut stopped) = (0usize, false);
        for slot in 0..b {
            if history.len() >= max_tokens { break; }
            fill_target_row_with_eos(&verify.logits[slot * v..(slot + 1) * v], history.len(), verify.eos_logits[slot], &mut target_row)?;
            sampling_probs_into(&mut target_row, &history, &params, &mut target_probs, &mut order_scratch)?;
            if slot + 1 < b {
                let (d_tok, q) = (block_toks[slot + 1], &draft_probs[slot]);
                let accept = if params.temperature <= 0.0 {
                    target_probs[d_tok] >= 1.0 && target_probs[v] == 0.0 && target_probs[v + 1] == 0.0
                } else {
                    q[d_tok] > 0.0 && next_uniform(&mut rng) < (target_probs[d_tok] / q[d_tok]).min(1.0)
                };
                m = slot + 1;
                if accept {
                    history.push(d_tok);
                    stats.accepted += 1;
                    if let Some(cb) = on_progress.as_deref_mut() { cb(history.len(), max_tokens); }
                    continue;
                }
                let repl = if params.temperature <= 0.0 { sample_weights(&target_probs, 1.0, &mut rng) } else { sample_residual(&target_probs, q, &mut rng) };
                if repl >= v { stopped = true; } else { history.push(repl); if let Some(cb) = on_progress.as_deref_mut() { cb(history.len(), max_tokens); } }
                break;
            }
            m = b;
            let bonus = sample_weights(&target_probs, 1.0, &mut rng);
            if bonus >= v { stopped = true; } else { history.push(bonus); if let Some(cb) = on_progress.as_deref_mut() { cb(history.len(), max_tokens); } }
        }
        if m == b {
            copy_roundtrip_f16_parallel(&verify.gdn_outs, &mut prev_gdn, Some(&pool))?;
            has_override = false;
        } else {
            rollback_gdn_states_parallel(&mut prev_gdn, &verify.gdn_traces, m, gdn_layers, &mut gdn_scratch, false, Some(&pool))?;
            has_override = true;
            stats.rollbacks += 1;
        }
        backend.append_kv(pos, &verify.taps[..m * taps_dim], m, cancel)?;
        if stopped { break; }
    }
    Ok(DsparkResult { tokens: history, stats })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_markov(w1: &[f32], w2: &[f32], vocab: usize, dim: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + 4 * vocab * dim);
        out.extend_from_slice(MARKOV_MAGIC);
        out.extend_from_slice(&(vocab as u32).to_le_bytes());
        out.extend_from_slice(&(dim as u32).to_le_bytes());
        for &x in w1.iter().chain(w2.iter()) { out.extend_from_slice(&f16_from_f32_finite(x).to_le_bytes()); }
        out
    }

    #[test]
    fn markov_rope_and_ctrl_validation() {
        let bytes = mk_markov(&[1.0, 2.0, -1.0, 0.5, 0.0, 1.0, 2.0, -2.0], &[1.0, 0.0, 0.0, 1.0, 2.0, -1.0, -0.5, 1.5], 4, 2);
        let mh = MarkovHead::from_bytes(&bytes).unwrap();
        let mut out = vec![10.0f32; 4];
        mh.add_bias(0, &mut out).unwrap();
        assert_eq!(out, vec![11.0, 12.0, 10.0, 12.5]);
        assert!(mh.add_bias(4, &mut out).is_err() && MarkovHead::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let (mut bm, mut bn) = (bytes.clone(), bytes);
        bm[0] = b'X'; (bn[16], bn[17]) = (0x00, 0x7C);
        assert!(MarkovHead::from_bytes(&bm).is_err() && MarkovHead::from_bytes(&bn).is_err());

        let (cap, ctx, n, cw) = (1104, 317, 8, 1408);
        let ctrl = dspark_draft_ctrl(ctx, cap, n).unwrap();
        assert_eq!(ctrl.len(), n * cw);
        for r in 0..n {
            let row = &ctrl[r * cw..(r + 1) * cw];
            for j in 0..DSPARK_ROPE_HALF { assert!((row[j] * row[j] + row[128 + j] * row[128 + j] - 1.0).abs() < 1e-5); }
            assert!(row[256..256 + ctx].iter().all(|&v| v == 0.0) && row[256 + ctx..256 + cap].iter().all(|&v| v == -10000.0) && row[256 + cap..256 + cap + n].iter().all(|&v| v == 0.0));
        }
        assert!(dspark_draft_ctrl(cap + 1, cap, n).is_err() && dspark_append_rope(10, 4).unwrap().len() == 4 * DSPARK_HEAD_DIM);
    }

    #[test]
    fn rollback_gdn_state_reference_nonfinite_and_consecutive_fp16_sync() {
        const H: usize = DSPARK_GDN_HEADS;
        const D: usize = DSPARK_GDN_HEAD_DIM;
        const B: usize = DSPARK_BLOCK_SIZE;
        const C: usize = DSPARK_CONV_WIDTH;
        let (mut seed, mut prev_gdn) = (0x1234_5678u64, vec![0.0f32; GDN_LAYER_ELEMS]);
        let mut rnd = |s: f32| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (((seed >> 40) as f32 / 16_777_216.0) - 0.5) * s };
        for v in &mut prev_gdn { *v = rnd(0.2); }
        let p8: Vec<f32> = (0..P8_ELEMS).map(|_| rnd(0.5)).collect();
        let k: Vec<f32> = (0..KU_ELEMS).map(|_| rnd(0.2)).collect();
        let mut u = vec![0.0f32; KU_ELEMS];
        let (mut d, mut w, mut rates) = (vec![0.0f32; D_ELEMS], vec![0.0f32; H * B * B], vec![0.0f32; D_ELEMS]);
        for h in 0..H {
            for t in 0..B {
                rates[h * B + t] = -0.05 - 0.02 * t as f32;
                d[h * B + t] = rates[h * B..=h * B + t].iter().sum::<f32>().exp();
                for s in 0..=t { w[h * B * B + t * B + s] = rates[h * B + s + 1..=h * B + t].iter().sum::<f32>().exp(); }
            }
        }
        let (mut seq, mut cur_s) = (Vec::with_capacity(B), prev_gdn[CONV_ELEMS..].to_vec());
        for t in 0..B {
            for h in 0..H {
                let (dec, bt, so) = (rates[h * B + t].exp(), 0.3 + 0.05 * (t % 3) as f32, h * D * D);
                let kt = &k[(h * B + t) * D..(h * B + t + 1) * D];
                for j in 0..D {
                    let mut proj = 0.0f32;
                    for i in 0..D { cur_s[so + i * D + j] *= dec; proj += kt[i] * cur_s[so + i * D + j]; }
                    let diff = bt * (rnd(0.2) - proj);
                    u[(h * B + t) * D + j] = diff;
                    for i in 0..D { cur_s[so + i * D + j] += kt[i] * diff; }
                }
            }
            seq.push(cur_s.clone());
        }
        let trace: Vec<f32> = p8.iter().chain(&k).chain(&u).chain(&d).chain(&w).copied().collect();
        let mut out = vec![0.0f32; GDN_LAYER_ELEMS];
        for m in 1..=B {
            rollback_gdn_state(&prev_gdn, &trace, m, 1, &mut out).unwrap();
            for r in 0..DSPARK_CONV_KERN_TAPS {
                let si = m + r;
                let exp = if si < 3 { &prev_gdn[si * C..(si + 1) * C] } else { &p8[(si - 3) * C..(si - 2) * C] };
                assert_eq!(&out[r * C..(r + 1) * C], exp);
            }
            assert!(out[CONV_ELEMS..].iter().zip(&seq[m - 1]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) < 1e-5);
        }
        let mut bad_gdn = prev_gdn.clone(); bad_gdn[0] = f32::NAN;
        let mut bad_tr = trace.clone(); bad_tr[0] = f32::INFINITY;
        assert!(rollback_gdn_state(&bad_gdn, &trace, 1, 1, &mut out).is_err());
        assert!(rollback_gdn_state(&prev_gdn, &bad_tr, 1, 1, &mut out).is_err());
        assert!(rollback_gdn_state(&prev_gdn, &trace, 0, 1, &mut out).is_err() && rollback_gdn_state(&prev_gdn, &trace, 9, 1, &mut out).is_err());
        assert!(roundtrip_f16_vec(&mut [65_520.0]).is_err() && roundtrip_f16_vec(&mut [f32::NAN]).is_err());
        // Consecutive m=1 FP16 round-trip sync (1.0 + 2^-12 then + 2^-11): no hidden FP32 drift.
        let (mut st, mut tr1) = (vec![0.0f32; GDN_LAYER_ELEMS], vec![0.0f32; TRACE_LAYER_ELEMS]);
        st[CONV_ELEMS] = 1.0;
        let (ko, uo, doff, wo) = (P8_ELEMS, P8_ELEMS + KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS + D_ELEMS);
        tr1[ko] = 1.0; tr1[doff] = 1.0; tr1[wo] = 1.0;
        tr1[uo] = 2.0f32.powi(-12);
        rollback_gdn_state(&st, &tr1, 1, 1, &mut out).unwrap();
        roundtrip_f16_vec(&mut out).unwrap();
        assert_eq!(out[CONV_ELEMS], 1.0); // 1.0 + 2^-12 rounds back to exact FP16 1.0
        st.copy_from_slice(&out);
        tr1[uo] = 2.0f32.powi(-11);
        rollback_gdn_state(&st, &tr1, 1, 1, &mut out).unwrap();
        roundtrip_f16_vec(&mut out).unwrap();
        assert_eq!(out[CONV_ELEMS], 1.0); // exact tie-to-even in FP16
    }

    struct FakeDspark {
        b: usize, v: usize, cap: usize, visits: usize, prefix_len: usize, kv_valid: usize,
        target_seq: Vec<usize>, draft_seq: Vec<usize>, eos_at: Option<usize>,
        draft_ov: Option<Vec<Vec<f32>>>, target_ov: Option<Vec<Vec<f32>>>, eos_ov: Option<Vec<(f32, f32)>>,
        cancel_after: Option<usize>, cancel: CancelToken, rounds: usize, single_calls: usize,
        appended: Vec<(usize, usize)>, saw_override: Vec<bool>, seen_ov_val: Vec<f32>,
        trace_val: f32, init_val: f32, nan_mode: u8,
    }
    impl FakeDspark {
        fn new(b: usize, v: usize, cap: usize, visits: usize, prefix_len: usize, target: Vec<usize>, draft: Vec<usize>) -> Self {
            Self { b, v, cap, visits, prefix_len, kv_valid: prefix_len, target_seq: target, draft_seq: draft, eos_at: None, draft_ov: None, target_ov: None, eos_ov: None, cancel_after: None, cancel: CancelToken::new(), rounds: 0, single_calls: 0, appended: Vec::new(), saw_override: Vec::new(), seen_ov_val: Vec::new(), trace_val: 0.0, init_val: 0.0, nan_mode: 0 }
        }
    }
    impl DsparkBackend for FakeDspark {
        fn block_size(&self) -> usize { self.b }
        fn vocab_size(&self) -> usize { self.v }
        fn capacity(&self) -> usize { self.cap }
        fn gdn_layers_per_shard(&self) -> usize { 1 }
        fn num_visits(&self) -> usize { self.visits }
        fn draft_logits(&mut self, pos: usize, _a: usize, _c: &CancelToken) -> Result<Vec<f32>, TtsError> {
            let mut logits = vec![-10.0f32; self.b * self.v];
            let base = pos - self.prefix_len;
            for j in 0..(self.b - 1) {
                if let Some(ref ov) = self.draft_ov {
                    logits[j * self.v..(j + 1) * self.v].copy_from_slice(&ov[j]);
                } else {
                    logits[j * self.v + self.draft_seq.get(base + j + 1).copied().unwrap_or(0) % self.v] = 10.0;
                }
            }
            // Row b - 1 is unused in causal next-token prediction; poison it to catch off-by-one regressions.
            let poison_tok = (self.draft_seq.get(base + self.b).copied().unwrap_or(0) + 3) % self.v;
            logits[(self.b - 1) * self.v + poison_tok] = 10.0;
            Ok(logits)
        }
        fn verify_block(&mut self, pos: usize, _toks: &[usize], ov: &[Option<&[f32]>], _c: &CancelToken) -> Result<VerifyOutput, TtsError> {
            self.rounds += 1;
            self.saw_override.push(ov.iter().any(Option::is_some));
            if let Some(Some(s)) = ov.first() { self.seen_ov_val.push(s[CONV_ELEMS]); }
            if self.cancel_after == Some(self.rounds) { self.cancel.cancel(); }
            let (base, mut logits, mut eos) = (pos - self.prefix_len, vec![-10.0f32; self.b * self.v], vec![(-10.0f32, -10.0f32); self.b]);
            for j in 0..self.b {
                if let Some(ref to) = self.target_ov { logits[j * self.v..(j + 1) * self.v].copy_from_slice(&to[j]); }
                else if self.eos_at == Some(base + j + 1) { eos[j] = (20.0, -10.0); }
                else { logits[j * self.v + self.target_seq.get(base + j + 1).copied().unwrap_or(0) % self.v] = 10.0; }
                if let Some(ref eo) = self.eos_ov { eos[j] = eo[j]; }
            }
            let mut tr = vec![0.0f32; TRACE_LAYER_ELEMS];
            if self.trace_val != 0.0 {
                let (ko, uo, doff, wo) = (P8_ELEMS, P8_ELEMS + KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS + D_ELEMS);
                tr[ko] = 1.0; tr[uo] = self.trace_val;
                for p in 0..DSPARK_BLOCK_SIZE { tr[doff + p] = 1.0; tr[wo + p * DSPARK_BLOCK_SIZE] = 1.0; }
            }
            let mut go = vec![0.0f32; GDN_LAYER_ELEMS]; go[CONV_ELEMS] = self.init_val;
            match self.nan_mode {
                1 => tr[0] = f32::NAN,
                2 => go[0] = f32::NAN,
                3 => logits[(self.b - 1) * self.v] = f32::NAN,
                4 => eos[self.b - 1].0 = f32::NAN,
                _ => {}
            }
            Ok(VerifyOutput { logits, eos_logits: eos, taps: vec![1.0; self.b * 4], gdn_outs: vec![go; self.visits], gdn_traces: vec![tr; self.visits] })
        }
        fn verify_single(&mut self, pos: usize, _t: usize, ov: &[Option<&[f32]>], _c: &CancelToken) -> Result<VerifySingleOutput, TtsError> {
            self.single_calls += 1;
            self.saw_override.push(ov.iter().any(Option::is_some));
            let mut logits = vec![-10.0f32; self.v];
            let step = pos - self.prefix_len + 1;
            logits[self.target_seq.get(step).copied().unwrap_or(0) % self.v] = 10.0;
            Ok(VerifySingleOutput { logits, eos_logit: (-10.0, -10.0), gdn_outs: vec![vec![0.0; GDN_LAYER_ELEMS]; self.visits] })
        }
        fn append_kv(&mut self, pos: usize, taps: &[f32], m: usize, _c: &CancelToken) -> Result<(), TtsError> {
            assert_eq!(taps.len(), m * 4);
            for i in 0..m { assert_eq!(pos + i, self.kv_valid, "non-contiguous single-row append"); self.kv_valid += 1; self.appended.push((pos + i, 1)); }
            Ok(())
        }
    }

    #[test]
    fn dspark_partial_commits_tail_fp16_sync_and_stochastic_rejection() {
        let mh = MarkovHead::from_bytes(&mk_markov(&[0.0; 16], &[0.0; 16], 8, 2)).unwrap();
        let target: Vec<usize> = (0..18).map(|i| (i * 3 + 1) % 8).collect();
        let mut draft = target.clone();
        draft[4] = (draft[4] + 1) % 8; draft[11] = (draft[11] + 2) % 8;
        let greedy = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };

        // depth=1 (6 visits) & depth=2 (8 visits) + EOS + Cancel + max_tokens overflow guard.
        for visits in [6, 8] {
            let mut f = FakeDspark::new(8, 8, 64, visits, 4, target.clone(), draft.clone());
            let c = f.cancel.clone();
            let mut prog = Vec::new();
            let res = generate_dspark_in_memory(&mut f, &mh, 4, target[0], vec![vec![0.0; GDN_LAYER_ELEMS]; visits], target.len(), 7, greedy, Some(&mut |a, b| prog.push((a, b))), &c).unwrap();
            assert_eq!(res.tokens, target);
            assert!(res.stats.rollbacks >= 1 && f.saw_override.iter().any(|&x| x));
            assert_eq!(f.appended.len() + 1, target.len());
            assert_eq!(prog.last().copied(), Some((target.len(), target.len())));
        }
        // Exact partial m=1..=8 commit coverage against strict append_seq=1 tracker.
        for m in 1..=8 {
            let t8: Vec<usize> = (0..10).collect();
            let mut d8 = t8.clone();
            if m < 8 { d8[m] = (d8[m] + 1) % 8; }
            let mut f = FakeDspark::new(8, 8, 32, 6, 4, t8.clone(), d8);
            let c = f.cancel.clone();
            let mut p = vec![0.0f32; GDN_LAYER_ELEMS]; p[CONV_ELEMS] = 1.0;
            f.trace_val = 2.0f32.powi(-12);
            let _ = generate_dspark_in_memory(&mut f, &mh, 4, t8[0], vec![p; 6], 10, 1, greedy, None, &c).unwrap();
            assert_eq!(f.kv_valid, 4 + 9);
            if m < 8 { assert!(f.seen_ov_val.iter().all(|&v| v == 1.0)); }
        }
        // Capacity tail fallback: prefix=8, cap=16, b=8, max_tokens=8 with m=1 never truncates and skips append_kv during tail.
        let t_tail = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let mut d_tail = t_tail.clone(); d_tail[1] = 7; // force m=1 at pos=8
        let mut ft = FakeDspark::new(8, 8, 16, 6, 8, t_tail.clone(), d_tail);
        let ct = ft.cancel.clone();
        let rt = generate_dspark_in_memory(&mut ft, &mh, 8, 0, vec![vec![0.0; GDN_LAYER_ELEMS]; 6], 8, 5, greedy, None, &ct).unwrap();
        assert_eq!((rt.tokens, rt.stats.tail_steps, ft.appended.as_slice(), ft.saw_override.as_slice()), (t_tail, 6, [(8, 1)].as_slice(), [false, true, false, false, false, false, false].as_slice()));
        // Branch-independent finiteness: NaN in unchosen trace/out/later-slot fails before progress/append.
        for (nm, dr) in [(1, target.clone()), (2, draft.clone()), (3, draft.clone()), (4, draft.clone())] {
            let mut fnan = FakeDspark::new(8, 8, 64, 6, 4, target.clone(), dr);
            fnan.nan_mode = nm;
            let (cn, mut pc) = (fnan.cancel.clone(), 0usize);
            assert!(generate_dspark_in_memory(&mut fnan, &mh, 4, target[0], vec![vec![0.0; GDN_LAYER_ELEMS]; 6], 10, 1, greedy, Some(&mut |_, _| pc += 1), &cn).is_err());
            assert_eq!((pc, fnan.appended.len()), (1, 0), "nan_mode={nm} leaked progress/append");
        }
        // max_tokens = usize::MAX fails fast before allocation.
        let mut fo = FakeDspark::new(8, 8, 16, 6, 8, vec![0], vec![0]);
        let co = fo.cancel.clone();
        assert!(generate_dspark_in_memory(&mut fo, &mh, 8, 0, vec![vec![0.0; GDN_LAYER_ELEMS]; 6], usize::MAX, 1, greedy, None, &co).is_err());

        // EOS at step 5 & cancel after round 1.
        let mut fe = FakeDspark::new(8, 8, 64, 6, 4, target.clone(), target.clone());
        fe.eos_at = Some(5);
        let ce = fe.cancel.clone();
        assert_eq!(generate_dspark_in_memory(&mut fe, &mh, 4, target[0], vec![vec![0.0; GDN_LAYER_ELEMS]; 6], target.len(), 7, greedy, None, &ce).unwrap().tokens, target[..5]);
        let mut fc = FakeDspark::new(8, 8, 64, 6, 4, target.clone(), draft);
        fc.cancel_after = Some(1);
        let cc = fc.cancel.clone();
        assert_eq!(generate_dspark_in_memory(&mut fc, &mh, 4, target[0], vec![vec![0.0; GDN_LAYER_ELEMS]; 6], target.len(), 7, greedy, None, &cc).unwrap_err(), TtsError::Cancelled);

        // Genuine 2-support stochastic rejection: overlapping logits, rep_penalty sensitivity, and residual != direct p.
        let mh2 = MarkovHead::from_bytes(&mk_markov(&[0.0; 4], &[0.0; 4], 2, 2)).unwrap();
        let stoch = SampleParams { temperature: 1.0, top_k: 2, top_p: 1.0, rep_penalty: 1.5, rep_window: 4 };
        assert!(sampling_probs(vec![f32::NAN, 0.0], &[], &stoch).is_err());
        assert!(sampling_probs(vec![f32::NEG_INFINITY, f32::NEG_INFINITY], &[], &stoch).is_err());
        assert_eq!(sampling_probs(vec![0.0, f32::NEG_INFINITY], &[], &stoch).unwrap(), vec![1.0, 0.0]);
        let p_nopen = sampling_probs(vec![1.2, 0.4], &[0], &SampleParams { rep_penalty: 1.0, ..stoch }).unwrap();
        let q_ov = sampling_probs(vec![1.2, 0.4], &[0], &stoch).unwrap();
        let p_ov = sampling_probs(vec![0.1, 1.4, -20.0, -20.0], &[0], &stoch).unwrap();
        assert!(q_ov.iter().filter(|&&x| x > 0.05).count() >= 2 && p_ov.iter().filter(|&&x| x > 0.05).count() >= 2);
        assert!((q_ov[0] - p_nopen[0]).abs() > 0.05); // rep_penalty=1.5 measurably shifts distribution
        let dis_seed = (0u64..1024).find(|&s| {
            let (mut s1, mut s2) = (s, s);
            sample_weights(&p_ov, 1.0, &mut s1) != sample_residual(&p_ov, &q_ov, &mut s2)
        }).expect("expected seed where direct p and residual(p-q) disagree");
        let (mut s1, mut s2) = (dis_seed, dis_seed);
        assert_ne!(sample_weights(&p_ov, 1.0, &mut s1), sample_residual(&p_ov, &q_ov, &mut s2));
        // EOS-only residual mass: target adds EOS mass where draft has 0; stop cleanly and verify exact (pos, m) appends.
        let mut fs = FakeDspark::new(8, 2, 32, 6, 4, vec![0; 10], vec![0; 10]);
        fs.draft_ov = Some(vec![vec![1.2, 0.4]; 7]);
        fs.target_ov = Some(vec![vec![1.2, 0.4]; 8]);
        fs.eos_ov = Some(vec![(-20.0, -20.0), (20.0, -20.0), (20.0, -20.0), (20.0, -20.0), (20.0, -20.0), (20.0, -20.0), (20.0, -20.0), (20.0, -20.0)]);
        fs.target_ov.as_mut().unwrap()[1] = vec![-20.0, -20.0];
        let cs = fs.cancel.clone();
        let rs = generate_dspark_in_memory(&mut fs, &mh2, 4, 0, vec![vec![0.0; GDN_LAYER_ELEMS]; 6], 6, 3, stoch, None, &cs).unwrap();
        assert!(rs.tokens.len() == 2 && rs.tokens[0] == 0);
        assert_eq!(fs.appended, vec![(4, 1), (5, 1)]);
    }

    // Independent scalar IEEE-754 oracle for rollback_gdn_state (never calls optimized kernel).
    fn rollback_gdn_scalar_oracle(
        prev_gdn: &[f32],
        gdn_trace: &[f32],
        accepted_m: usize,
        gdn_layers: usize,
        roundtrip_f16: bool,
    ) -> Vec<f32> {
        const H: usize = DSPARK_GDN_HEADS;
        const D: usize = DSPARK_GDN_HEAD_DIM;
        const B: usize = DSPARK_BLOCK_SIZE;
        const C: usize = DSPARK_CONV_WIDTH;
        let p_idx = accepted_m - 1;
        let mut out = vec![0.0f32; prev_gdn.len()];
        for layer in 0..gdn_layers {
            let (gb, tb) = (layer * GDN_LAYER_ELEMS, layer * TRACE_LAYER_ELEMS);
            let (prev_conv, prev_state) = prev_gdn[gb..gb + GDN_LAYER_ELEMS].split_at(CONV_ELEMS);
            let (out_conv, out_state) = out[gb..gb + GDN_LAYER_ELEMS].split_at_mut(CONV_ELEMS);
            let p8 = &gdn_trace[tb..tb + P8_ELEMS];
            let k_t = &gdn_trace[tb + P8_ELEMS..tb + P8_ELEMS + KU_ELEMS];
            let u_t = &gdn_trace[tb + P8_ELEMS + KU_ELEMS..tb + P8_ELEMS + 2 * KU_ELEMS];
            let d_t = &gdn_trace[tb + P8_ELEMS + 2 * KU_ELEMS..tb + P8_ELEMS + 2 * KU_ELEMS + D_ELEMS];
            let w_t = &gdn_trace[tb + P8_ELEMS + 2 * KU_ELEMS + D_ELEMS..tb + TRACE_LAYER_ELEMS];
            for r in 0..DSPARK_CONV_KERN_TAPS {
                let si = accepted_m + r;
                let src = if si < DSPARK_CONV_KERN_TAPS {
                    &prev_conv[si * C..(si + 1) * C]
                } else {
                    &p8[(si - DSPARK_CONV_KERN_TAPS) * C..(si - DSPARK_CONV_KERN_TAPS + 1) * C]
                };
                out_conv[r * C..(r + 1) * C].copy_from_slice(src);
            }
            for h in 0..H {
                let (damp, kh, s_off) = (d_t[h * B + p_idx], h * B * D, h * D * D);
                let w_row = &w_t[h * B * B + p_idx * B..h * B * B + p_idx * B + accepted_m];
                for i in 0..D {
                    for j in 0..D {
                        let mut acc = prev_state[s_off + i * D + j] * damp;
                        for (t, &wt) in w_row.iter().enumerate() {
                            let kw_ti = k_t[kh + t * D + i] * wt;
                            acc += kw_ti * u_t[kh + t * D + j];
                        }
                        out_state[s_off + i * D + j] = acc;
                    }
                }
            }
        }
        if roundtrip_f16 {
            for v in &mut out {
                *v = f16_to_f32(f16_from_f32_finite(*v));
            }
        }
        out
    }

    #[test]
    fn neon_and_parallel_helpers_edge_cases_and_exactness() {
        // 1. roundtrip_f16_vec edge cases + tail lengths (0..19)
        let edge_ok: Vec<f32> = vec![
            0.0, -0.0, 65_504.0, -65_504.0, 65_519.996, -65_519.996,
            1.0 + 2.0f32.powi(-12), 1.0 + 3.0 * 2.0f32.powi(-12),
            0.5 * 2.0f32.powi(-24), -0.5 * 2.0f32.powi(-24),
            2.0f32.powi(-24), 1.5 * 2.0f32.powi(-24),
            2.5 * 2.0f32.powi(-24), 3.5 * 2.0f32.powi(-24),
            1023.5 * 2.0f32.powi(-24), f32::MIN_POSITIVE, -f32::MIN_POSITIVE,
            -1.5e-5, std::f32::consts::PI,
        ];
        for len in 0..=edge_ok.len() {
            let mut got = edge_ok[..len].to_vec();
            roundtrip_f16_vec(&mut got).unwrap();
            let mut copied = vec![0.0f32; len];
            copy_roundtrip_f16_slice(&edge_ok[..len], &mut copied).unwrap();
            for (i, &src) in edge_ok[..len].iter().enumerate() {
                let exp = f16_to_f32(f16_from_f32_finite(src));
                assert_eq!(got[i].to_bits(), exp.to_bits(), "len={len} i={i} src={src}");
                assert_eq!(copied[i].to_bits(), exp.to_bits(), "copy len={len} i={i} src={src}");
            }
        }
        for bad in [65_520.0f32, -65_520.0, 70_000.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            for idx in [0usize, 3, 4, 7, 8, 9] {
                let mut v = vec![1.0f32; 11];
                v[idx] = bad;
                assert!(roundtrip_f16_vec(&mut v).is_err(), "bad={bad} idx={idx}");
            }
        }
        // 2. Large multi-threaded MarkovHead::add_bias (vocab=2048 triggers run_scoped_chunks)
        //    vs independent scalar reference oracle (draft bias only; SIMD reduction allows tiny ULP drift).
        let (vocab, dim) = (2048usize, 256usize);
        let mut seed = 0xCAFE_BABEu64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (((seed >> 40) as f32 / 16_777_216.0) - 0.5) * 0.5 };
        let w1: Vec<f32> = (0..vocab * dim).map(|_| rnd()).collect();
        let w2: Vec<f32> = (0..vocab * dim).map(|_| rnd()).collect();
        let mh = MarkovHead::from_bytes(&mk_markov(&w1, &w2, vocab, dim)).unwrap();
        let mut out = vec![0.25f32; vocab];
        let pool = DsparkWorkerPool::new(3);
        mh.add_bias_with_pool(17, &mut out, Some(&pool)).unwrap();
        let w1_ref: Vec<f32> = mh.w1_f16[17 * dim..18 * dim].iter().map(|&h| f16_to_f32(h)).collect();
        for (v, (&got, w2r)) in out.iter().zip(mh.w2_f16.chunks_exact(dim)).enumerate() {
            let mut acc = 0.0f32;
            for j in 0..dim { acc += w1_ref[j] * f16_to_f32(w2r[j]); }
            let exp = 0.25f32 + acc;
            let tol = 1e-5 + 1e-5 * exp.abs();
            assert!((got - exp).abs() <= tol, "markov v={v} got={got} exp={exp} tol={tol}");
        }
        // Verify inline pool=None matches pool=Some bit-for-bit.
        let mut out_inline = vec![0.25f32; vocab];
        mh.add_bias(17, &mut out_inline).unwrap();
        assert_eq!(out, out_inline);

        // 3. Bit-exact GDN rollback vs independent scalar oracle on randomized inputs (m=1..=8)
        //    and multi-visit parallel fused FP16 rollback.
        let mut prev_a = vec![vec![0.0f32; GDN_LAYER_ELEMS]; 4];
        let mut traces = vec![vec![0.0f32; TRACE_LAYER_ELEMS]; 4];
        for vi in 0..4 {
            for x in &mut prev_a[vi] { *x = f16_to_f32(f16_from_f32_finite(rnd())); }
            for x in &mut traces[vi] { *x = rnd() * 0.25; }
        }
        let mut scratch = vec![vec![0.0f32; GDN_LAYER_ELEMS]; 4];
        let mut single_out = vec![0.0f32; GDN_LAYER_ELEMS];
        for m in [1usize, 3, 8] {
            rollback_gdn_state(&prev_a[0], &traces[0], m, 1, &mut single_out).unwrap();
            let oracle = rollback_gdn_scalar_oracle(&prev_a[0], &traces[0], m, 1, false);
            for (idx, (&g, &e)) in single_out.iter().zip(&oracle).enumerate() {
                assert_eq!(g.to_bits(), e.to_bits(), "raw rollback bit mismatch m={m} idx={idx} g={g} e={e}");
            }
        }
        let oracle_fused: Vec<Vec<f32>> = (0..4)
            .map(|vi| rollback_gdn_scalar_oracle(&prev_a[vi], &traces[vi], 3, 1, true))
            .collect();
        rollback_gdn_states_parallel(&mut prev_a, &traces, 3, 1, &mut scratch, true, Some(&pool)).unwrap();
        for vi in 0..4 {
            for (idx, (&g, &e)) in prev_a[vi].iter().zip(&oracle_fused[vi]).enumerate() {
                assert_eq!(g.to_bits(), e.to_bits(), "fused rollback bit mismatch vi={vi} idx={idx} g={g} e={e}");
            }
        }

        // 4. Astra's FMA-vs-separate-mul-add counterexample:
        //    m=1, prev=-0.5, damp=1.0, k=800/1024, w=819/1024, u=821/1024.
        let mut ce_prev = vec![0.0f32; GDN_LAYER_ELEMS];
        let mut ce_tr = vec![0.0f32; TRACE_LAYER_ELEMS];
        ce_prev[CONV_ELEMS] = -0.5;
        let (ko, uo, doff, wo) = (P8_ELEMS, P8_ELEMS + KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS, P8_ELEMS + 2 * KU_ELEMS + D_ELEMS);
        ce_tr[ko] = 800.0 / 1024.0;
        ce_tr[wo] = 819.0 / 1024.0;
        ce_tr[uo] = 821.0 / 1024.0;
        ce_tr[doff] = 1.0;
        let ce_oracle_raw = rollback_gdn_scalar_oracle(&ce_prev, &ce_tr, 1, 1, false);
        let ce_oracle_f16 = rollback_gdn_scalar_oracle(&ce_prev, &ce_tr, 1, 1, true);
        rollback_gdn_state(&ce_prev, &ce_tr, 1, 1, &mut single_out).unwrap();
        assert_eq!(single_out[CONV_ELEMS].to_bits(), ce_oracle_raw[CONV_ELEMS].to_bits());
        let mut ce_prev_v = vec![ce_prev];
        let mut ce_scratch_v = vec![vec![0.0f32; GDN_LAYER_ELEMS]];
        rollback_gdn_states_parallel(&mut ce_prev_v, &[ce_tr], 1, 1, &mut ce_scratch_v, true, None).unwrap();
        assert_eq!(ce_prev_v[0][CONV_ELEMS].to_bits(), ce_oracle_f16[CONV_ELEMS].to_bits());
    }

    #[test]
    fn causal_row0_alignment_uses_row0_and_ignores_last_row() {
        struct RecordingDraftBackend {
            seen_verify_tokens: Vec<Vec<usize>>,
        }
        impl DsparkBackend for RecordingDraftBackend {
            fn block_size(&self) -> usize { 8 }
            fn vocab_size(&self) -> usize { 8 }
            fn capacity(&self) -> usize { 32 }
            fn gdn_layers_per_shard(&self) -> usize { 1 }
            fn num_visits(&self) -> usize { 1 }
            fn draft_logits(&mut self, _pos: usize, _anchor: usize, _c: &CancelToken) -> Result<Vec<f32>, TtsError> {
                let mut logits = vec![-10.0f32; 8 * 8];
                // Row 0 predicts block_toks[1] = 5; rows 1..6 predict 2; row 7 is poisoned to 7 and MUST be ignored.
                logits[5] = 10.0;
                for r in 1..7 {
                    logits[r * 8 + 2] = 10.0;
                }
                logits[7 * 8 + 7] = 10.0;
                Ok(logits)
            }
            fn verify_block(&mut self, _pos: usize, toks: &[usize], _ov: &[Option<&[f32]>], _c: &CancelToken) -> Result<VerifyOutput, TtsError> {
                self.seen_verify_tokens.push(toks.to_vec());
                let mut logits = vec![-10.0f32; 8 * 8];
                let expected = [5usize, 2, 2, 2, 2, 2, 2, 3];
                for (slot, &tok) in expected.iter().enumerate() {
                    logits[slot * 8 + tok] = 10.0;
                }
                Ok(VerifyOutput {
                    logits,
                    eos_logits: vec![(-10.0, -10.0); 8],
                    taps: vec![1.0; 8 * 4],
                    gdn_outs: vec![vec![0.0; GDN_LAYER_ELEMS]],
                    gdn_traces: vec![vec![0.0; TRACE_LAYER_ELEMS]],
                })
            }
            fn verify_single(&mut self, _pos: usize, _tok: usize, _ov: &[Option<&[f32]>], _c: &CancelToken) -> Result<VerifySingleOutput, TtsError> {
                unreachable!("unexpected tail step")
            }
            fn append_kv(&mut self, _pos: usize, _taps: &[f32], m: usize, _c: &CancelToken) -> Result<(), TtsError> {
                assert_eq!(m, 8);
                Ok(())
            }
        }
        let mh = MarkovHead::from_bytes(&mk_markov(&[0.0; 16], &[0.0; 16], 8, 2)).unwrap();
        let mut be = RecordingDraftBackend { seen_verify_tokens: Vec::new() };
        let greedy = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };
        let res = generate_dspark_in_memory(
            &mut be, &mh, 4, 1, vec![vec![0.0; GDN_LAYER_ELEMS]], 9, 42, greedy, None, &CancelToken::new(),
        ).unwrap();
        assert_eq!(be.seen_verify_tokens, vec![vec![1, 5, 2, 2, 2, 2, 2, 2]]);
        assert_eq!(res.tokens, vec![1, 5, 2, 2, 2, 2, 2, 2, 3]);
        assert_eq!((res.stats.rounds, res.stats.accepted, res.stats.rollbacks), (1, 7, 0));
    }

    #[test]
    fn worker_pool_repeated_dispatch_and_zero_worker_fallback() {
        for extra in [0usize, 3usize] {
            let pool = DsparkWorkerPool::new(extra);
            for iter in 0..200usize {
                let n = (iter % 17) + 1;
                let sums: Vec<std::sync::atomic::AtomicUsize> =
                    (0..n).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
                pool.dispatch(n, &|idx| {
                    sums[idx].fetch_add(idx + iter + 1, std::sync::atomic::Ordering::Relaxed);
                });
                for (i, s) in sums.iter().enumerate() {
                    assert_eq!(s.load(std::sync::atomic::Ordering::Relaxed), i + iter + 1);
                }
            }
            pool.dispatch(0, &|_| panic!("must not run on empty dispatch"));
        }
    }
}
