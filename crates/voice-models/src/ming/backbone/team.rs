//! Single-dispatch persistent worker-team execution for the 24-layer Ming dense backbone.
//!
//! Safety invariants:
//! - Every phase separates worker-0 serial writes from parallel disjoint slice writes with a
//!   `TeamBarrier::wait()` release/acquire edge.
//! - Parallel write phases construct `&mut [f32]` directly from raw element pointers (`cast::<f32>().add(s)`)
//!   without ever creating an overlapping `&mut [f32; N]` over the full array.
//! - During GQA, all workers borrow `KvCache` read-only via `KvCache::layer_slices(i, pos + 1)`
//!   after worker 0 has finished `write_token` and synchronized on the barrier.
//! - Early exit on cancellation is published solely by worker 0 before a barrier and observed
//!   uniformly by every worker immediately after that barrier, preventing barrier deadlocks.

use super::{Backbone, Hidden, State, CONTEXT, FF, WIDTH};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};
use voice_contract::{CancelToken, TtsError};
use voice_hal::{ops, row_q8::RowQ8, ClusterThreadPool};
use voice_nn::{gqa_attend_single, KvCache};

struct SharedBufs<'a> {
    x: UnsafeCell<Hidden>,
    h: UnsafeCell<[f32; WIDTH]>,
    qkv: UnsafeCell<[f32; 1152]>,
    attn: UnsafeCell<[f32; WIDTH]>,
    gu: UnsafeCell<[f32; 2 * FF]>,
    act: UnsafeCell<[f32; FF]>,
    hi: UnsafeCell<[i8; FF]>,
    lo: UnsafeCell<[i8; FF]>,
    unit: UnsafeCell<f32>,
    cache: UnsafeCell<&'a mut KvCache>,
}

// SAFETY: Every phase strictly separates worker-0 exclusive writes from disjoint parallel
// raw-pointer slice writes and read-only shared accesses using `TeamBarrier::wait()`.
unsafe impl Sync for SharedBufs<'_> {}

impl<'a> SharedBufs<'a> {
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn f32_slice_mut<const N: usize>(
        cell: &UnsafeCell<[f32; N]>,
        start: usize,
        end: usize,
    ) -> &mut [f32] {
        debug_assert!(start <= end && end <= N);
        // SAFETY: Construct only the disjoint `[start..end)` subslice from a raw element pointer
        // so concurrent workers never create aliasing `&mut [f32; N]` references.
        unsafe { std::slice::from_raw_parts_mut(cell.get().cast::<f32>().add(start), end - start) }
    }

    #[inline]
    unsafe fn f32_slice<const N: usize>(cell: &UnsafeCell<[f32; N]>) -> &[f32; N] {
        // SAFETY: Caller guarantees no concurrent writer in this barrier-separated phase.
        unsafe { &*cell.get() }
    }

    #[inline]
    unsafe fn i8_prefix<const N: usize>(cell: &UnsafeCell<[i8; N]>, len: usize) -> &[i8] {
        debug_assert!(len <= N);
        // SAFETY: Caller guarantees no concurrent writer in this barrier-separated phase.
        unsafe { std::slice::from_raw_parts(cell.get().cast::<i8>(), len) }
    }

    #[inline]
    unsafe fn kv_layer_slices(&self, layer: usize, positions: usize) -> (&[f32], &[f32]) {
        // SAFETY: Worker 0 finished `write_token` before the preceding barrier; only shared
        // read-only references to `KvCache` are created during this phase.
        let cache_ref: &KvCache = unsafe { &*(*self.cache.get()) };
        cache_ref.layer_slices(layer, positions)
    }
}

#[inline]
fn split_range(tid: usize, n_workers: usize, total: usize, grain: usize) -> (usize, usize) {
    let tiles = total.div_ceil(grain);
    let base = tiles / n_workers;
    let rem = tiles % n_workers;
    let start_tile = tid * base + tid.min(rem);
    let my_tiles = base + usize::from(tid < rem);
    let start = (start_tile * grain).min(total);
    let end = ((start_tile + my_tiles) * grain).min(total);
    (start, end)
}

pub(super) fn step_team(
    backbone: &Backbone<'_>,
    pool: &ClusterThreadPool,
    state: &mut State,
    x_in: Hidden,
    pos: usize,
    cancel: &CancelToken,
) -> Result<Hidden, TtsError> {
    step_team_impl(backbone, pool, state, x_in, pos, cancel, None)
}

#[cfg(test)]
pub(super) fn step_team_with_hook(
    backbone: &Backbone<'_>,
    pool: &ClusterThreadPool,
    state: &mut State,
    x_in: Hidden,
    pos: usize,
    cancel: &CancelToken,
    after_layer_start: &(dyn Fn(usize) + Sync),
) -> Result<Hidden, TtsError> {
    step_team_impl(
        backbone,
        pool,
        state,
        x_in,
        pos,
        cancel,
        Some(after_layer_start),
    )
}

#[allow(clippy::too_many_arguments)]
fn step_team_impl(
    backbone: &Backbone<'_>,
    pool: &ClusterThreadPool,
    state: &mut State,
    x_in: Hidden,
    pos: usize,
    cancel: &CancelToken,
    after_layer_start: Option<&(dyn Fn(usize) + Sync)>,
) -> Result<Hidden, TtsError> {
    let shared = SharedBufs {
        x: UnsafeCell::new(x_in),
        h: UnsafeCell::new([0.; WIDTH]),
        qkv: UnsafeCell::new([0.; 1152]),
        attn: UnsafeCell::new([0.; WIDTH]),
        gu: UnsafeCell::new([0.; 2 * FF]),
        act: UnsafeCell::new([0.; FF]),
        hi: UnsafeCell::new([0; FF]),
        lo: UnsafeCell::new([0; FF]),
        unit: UnsafeCell::new(1.0),
        cache: UnsafeCell::new(&mut state.cache),
    };
    let cancelled = AtomicBool::new(false);
    let shared_ref = &shared;

    pool.run_team(|tid, n_workers, barrier| {
        let shared = shared_ref;
        let mut scores = [0.0_f32; CONTEXT];
        for (i, b) in backbone.layers.iter().enumerate() {
            if tid == 0 {
                if cancel.is_cancelled() {
                    cancelled.store(true, Ordering::Release);
                } else {
                    // SAFETY: Exclusive worker-0 phase before barrier.
                    unsafe {
                        let x = SharedBufs::f32_slice(&shared.x);
                        let h = &mut *shared.h.get();
                        ops::rmsnorm(x, &b.input, 1e-6, h);
                        let hi = &mut (&mut *shared.hi.get())[..WIDTH];
                        let lo = &mut (&mut *shared.lo.get())[..WIDTH];
                        *shared.unit.get() = RowQ8::quantize_activation(h, hi, lo);
                    }
                }
            }
            if !barrier.wait() || cancelled.load(Ordering::Acquire) {
                return;
            }
            if tid == 0 {
                if let Some(hook) = after_layer_start {
                    hook(i);
                }
            }

            // 1. QKV projection (1152 rows)
            let (s, e) = split_range(tid, n_workers, 1152, 16);
            if s < e {
                // SAFETY: Disjoint `[s..e)` write into `qkv`; read-only `hi`/`lo`/`unit`.
                unsafe {
                    let hi = SharedBufs::i8_prefix(&shared.hi, WIDTH);
                    let lo = SharedBufs::i8_prefix(&shared.lo, WIDTH);
                    let dst = SharedBufs::f32_slice_mut(&shared.qkv, s, e);
                    b.qkv
                        .project_rows_prequant(hi, lo, *shared.unit.get(), s, dst);
                }
            }
            if !barrier.wait() {
                return;
            }

            if tid == 0 {
                // SAFETY: Exclusive worker-0 phase between barriers.
                unsafe {
                    let qkv = &mut *shared.qkv.get();
                    for (v, bias) in qkv.iter_mut().zip(&b.bias) {
                        *v += bias;
                    }
                    backbone.rope.apply_inplace(&mut qkv[..1024], 16, pos);
                    (*shared.cache.get()).write_token(i, pos, &qkv[896..1024], &qkv[1024..]);
                }
            }
            if !barrier.wait() {
                return;
            }

            // 2. Parallel GQA over 14 query heads (head_dim = 64, group_size = 7)
            let (hs, he) = split_range(tid, n_workers, 14, 1);
            if hs < he {
                // SAFETY: Read-only `qkv` and `KvCache::layer_slices`; disjoint `[hs*64..he*64)`
                // write into `attn`.
                unsafe {
                    let qkv = SharedBufs::f32_slice(&shared.qkv);
                    let (k_used, v_used) = shared.kv_layer_slices(i, pos + 1);
                    let attn_slice = SharedBufs::f32_slice_mut(&shared.attn, hs * 64, he * 64);
                    for (local_h, dst) in attn_slice.as_chunks_mut::<64>().0.iter_mut().enumerate()
                    {
                        let head = hs + local_h;
                        let kv_off = (head / 7) * 64;
                        gqa_attend_single(
                            &qkv[head * 64..(head + 1) * 64],
                            &k_used[kv_off..],
                            &v_used[kv_off..],
                            pos + 1,
                            1,
                            1,
                            64,
                            128,
                            0.125,
                            &mut scores,
                            dst,
                        );
                    }
                }
            }
            if !barrier.wait() {
                return;
            }

            if tid == 0 {
                // SAFETY: Exclusive worker-0 phase between barriers.
                unsafe {
                    let attn = SharedBufs::f32_slice(&shared.attn);
                    let hi = &mut (&mut *shared.hi.get())[..WIDTH];
                    let lo = &mut (&mut *shared.lo.get())[..WIDTH];
                    *shared.unit.get() = RowQ8::quantize_activation(attn, hi, lo);
                }
            }
            if !barrier.wait() {
                return;
            }

            // 3. Attention output projection (896 rows)
            let (s, e) = split_range(tid, n_workers, WIDTH, 16);
            if s < e {
                // SAFETY: Disjoint `[s..e)` write into `h`; read-only `hi`/`lo`/`unit`.
                unsafe {
                    let hi = SharedBufs::i8_prefix(&shared.hi, WIDTH);
                    let lo = SharedBufs::i8_prefix(&shared.lo, WIDTH);
                    let dst = SharedBufs::f32_slice_mut(&shared.h, s, e);
                    b.out
                        .project_rows_prequant(hi, lo, *shared.unit.get(), s, dst);
                }
            }
            if !barrier.wait() {
                return;
            }

            if tid == 0 {
                // SAFETY: Exclusive worker-0 phase between barriers.
                unsafe {
                    let x = &mut *shared.x.get();
                    let h = &mut *shared.h.get();
                    for (v, a) in x.iter_mut().zip(h.iter()) {
                        *v += a;
                    }
                    ops::rmsnorm(x, &b.post, 1e-6, h);
                    let hi = &mut (&mut *shared.hi.get())[..WIDTH];
                    let lo = &mut (&mut *shared.lo.get())[..WIDTH];
                    *shared.unit.get() = RowQ8::quantize_activation(h, hi, lo);
                }
            }
            if !barrier.wait() {
                return;
            }

            // 4. Gate + Up projection (9728 rows)
            let (s, e) = split_range(tid, n_workers, 2 * FF, 16);
            if s < e {
                // SAFETY: Disjoint `[s..e)` write into `gu`; read-only `hi`/`lo`/`unit`.
                unsafe {
                    let hi = SharedBufs::i8_prefix(&shared.hi, WIDTH);
                    let lo = SharedBufs::i8_prefix(&shared.lo, WIDTH);
                    let dst = SharedBufs::f32_slice_mut(&shared.gu, s, e);
                    b.gate_up
                        .project_rows_prequant(hi, lo, *shared.unit.get(), s, dst);
                }
            }
            if !barrier.wait() {
                return;
            }

            // 5. Parallel SwiGLU (4864 elements)
            let (s, e) = split_range(tid, n_workers, FF, 64);
            if s < e {
                // SAFETY: Read-only `gu`; disjoint `[s..e)` write into `act`.
                unsafe {
                    let gu = SharedBufs::f32_slice(&shared.gu);
                    let dst = SharedBufs::f32_slice_mut(&shared.act, s, e);
                    ops::silu_mul(&gu[s..e], &gu[FF + s..FF + e], dst);
                }
            }
            if !barrier.wait() {
                return;
            }

            if tid == 0 {
                // SAFETY: Exclusive worker-0 phase between barriers.
                unsafe {
                    let act = SharedBufs::f32_slice(&shared.act);
                    *shared.unit.get() = RowQ8::quantize_activation(
                        act,
                        &mut *shared.hi.get(),
                        &mut *shared.lo.get(),
                    );
                }
            }
            if !barrier.wait() {
                return;
            }

            // 6. Down projection (896 rows) + fused residual add
            let (s, e) = split_range(tid, n_workers, WIDTH, 16);
            if s < e {
                // SAFETY: Disjoint `[s..e)` writes into `h` and `x`; read-only `hi`/`lo`/`unit`.
                unsafe {
                    let hi = SharedBufs::i8_prefix(&shared.hi, FF);
                    let lo = SharedBufs::i8_prefix(&shared.lo, FF);
                    let dst = SharedBufs::f32_slice_mut(&shared.h, s, e);
                    b.down
                        .project_rows_prequant(hi, lo, *shared.unit.get(), s, dst);
                    let x_slice = SharedBufs::f32_slice_mut(&shared.x, s, e);
                    for (v, a) in x_slice.iter_mut().zip(dst.iter()) {
                        *v += a;
                    }
                }
            }
            if !barrier.wait() {
                return;
            }
        }
    });

    if cancelled.load(Ordering::Acquire) || cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    let x = shared.x.into_inner();
    if !x.iter().all(|v| v.is_finite()) {
        return Err(TtsError::Internal("invalid Ming hidden state".into()));
    }
    state.cache.advance(1);
    Ok(x)
}
