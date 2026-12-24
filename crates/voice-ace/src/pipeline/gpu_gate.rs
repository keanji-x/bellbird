//! Lowest-ticket-first GPU decode gate and background Vulkan iSTFT worker.

use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    time::Duration,
};
use voice_contract::{CancelToken, TtsError};
use crate::audio::{LatentDecoder, StreamingLatentDecoder};

pub(super) type LatentStreamMsg = (Vec<f32>, bool, Option<usize>);

pub(super) struct GpuDecodeState {
    pub(super) in_use: bool,
    pub(super) waiters: Vec<u64>,
    pub(super) reserved: Vec<(u64, CancelToken, CancelToken)>,
}

/// Lowest-ticket-first (foreground-priority) GPU decode gate with ready-work reservation.
///
/// Each `generate_streaming_*` call allocates a monotonically increasing ticket; earlier
/// (foreground playing) segments always acquire the next `decode_128` call ahead of newer
/// (background prebuffer) segments, including across consecutive ready chunks and queued latent
/// messages via `GpuReadyReservation`. Cancelled waiters and cancelled reservations (via either
/// external `cancel` or worker-local `local_cancel`) vacate promptly without leaking, and
/// blocking PCM backpressure yields the reservation.
pub(super) struct GpuDecodeGate {
    next_ticket: AtomicU64,
    pub(super) state: Mutex<GpuDecodeState>,
    cv: Condvar,
}

pub(super) struct GpuReadyReservation<'a> {
    gate: &'a GpuDecodeGate,
    ticket: u64,
}

impl Drop for GpuReadyReservation<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = st.reserved.iter().position(|(t, _, _)| *t == self.ticket) {
            st.reserved.swap_remove(pos);
        }
        self.gate.cv.notify_all();
    }
}

pub(super) struct GpuDecodeGuard<'a> {
    gate: &'a GpuDecodeGate,
}

impl Drop for GpuDecodeGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.in_use = false;
        self.gate.cv.notify_all();
    }
}

impl GpuDecodeGate {
    pub(super) fn new() -> Self {
        Self {
            next_ticket: AtomicU64::new(0),
            state: Mutex::new(GpuDecodeState {
                in_use: false,
                waiters: Vec::new(),
                reserved: Vec::new(),
            }),
            cv: Condvar::new(),
        }
    }

    pub(super) fn allocate_ticket(&self) -> u64 {
        self.next_ticket.fetch_add(1, Ordering::Relaxed)
    }

    /// Non-blocking exclusive acquisition used by `park_resident_npu()` so a managed
    /// `VkAceDecoder` is never detached while a GPU decode, waiter, or live reservation exists.
    pub(super) fn try_acquire_for_park(&self) -> Result<GpuDecodeGuard<'_>, TtsError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let has_active_reserved = st
            .reserved
            .iter()
            .any(|(_, c, lc)| !c.is_cancelled() && !lc.is_cancelled());
        if st.in_use || !st.waiters.is_empty() || has_active_reserved {
            return Err(TtsError::Internal(
                "AceMusicPipeline GPU decode stage busy".into(),
            ));
        }
        st.in_use = true;
        Ok(GpuDecodeGuard { gate: self })
    }

    pub(super) fn reserve_ready(
        &self,
        ticket: u64,
        cancel: &CancelToken,
        local_cancel: &CancelToken,
    ) -> GpuReadyReservation<'_> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, tok, ltok)) = st.reserved.iter_mut().find(|(t, _, _)| *t == ticket) {
            *tok = cancel.clone();
            *ltok = local_cancel.clone();
        } else {
            st.reserved
                .push((ticket, cancel.clone(), local_cancel.clone()));
        }
        self.cv.notify_all();
        GpuReadyReservation { gate: self, ticket }
    }

    pub(super) fn acquire(
        &self,
        ticket: u64,
        cancel: &CancelToken,
        local_cancel: &CancelToken,
    ) -> Result<GpuDecodeGuard<'_>, TtsError> {
        if cancel.is_cancelled() || local_cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        struct WaiterGuard<'a> {
            gate: &'a GpuDecodeGate,
            ticket: u64,
            armed: bool,
        }
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(pos) = st.waiters.iter().position(|&t| t == self.ticket) {
                        st.waiters.swap_remove(pos);
                    }
                    self.gate.cv.notify_all();
                }
            }
        }
        let mut waiter_guard = WaiterGuard {
            gate: self,
            ticket,
            armed: true,
        };
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.waiters.push(ticket);
        loop {
            if cancel.is_cancelled() || local_cancel.is_cancelled() {
                if let Some(pos) = st.waiters.iter().position(|&t| t == ticket) {
                    st.waiters.swap_remove(pos);
                }
                waiter_guard.armed = false;
                self.cv.notify_all();
                return Err(TtsError::Cancelled);
            }
            let has_lower_reserved = st
                .reserved
                .iter()
                .any(|(t, c, lc)| *t < ticket && !c.is_cancelled() && !lc.is_cancelled());
            if !st.in_use && !has_lower_reserved && st.waiters.iter().min().copied() == Some(ticket)
            {
                if let Some(pos) = st.waiters.iter().position(|&t| t == ticket) {
                    st.waiters.swap_remove(pos);
                }
                st.in_use = true;
                waiter_guard.armed = false;
                return Ok(GpuDecodeGuard { gate: self });
            }
            let (next, _) = self
                .cv
                .wait_timeout(st, Duration::from_millis(10))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }
}

pub(super) struct PrioritizedDecoder {
    pub(super) inner: Arc<dyn LatentDecoder>,
    pub(super) gate: Arc<GpuDecodeGate>,
    pub(super) ticket: u64,
    pub(super) seg_id: u64,
    pub(super) cancel: CancelToken,
    pub(super) local_cancel: CancelToken,
}

impl LatentDecoder for PrioritizedDecoder {
    fn decode_128(&self, latents_128x128: &[f32], spectrum_out: &mut [f32]) -> Result<(), TtsError> {
        let prof = crate::perf::enabled();
        let t_wait = prof.then(std::time::Instant::now);
        let guard = self
            .gate
            .acquire(self.ticket, &self.cancel, &self.local_cancel)?;
        let wait_us = t_wait.map_or(0, crate::perf::elapsed_us);
        let t_run = prof.then(std::time::Instant::now);
        let res = self.inner.decode_128(latents_128x128, spectrum_out);
        let run_us = t_run.map_or(0, crate::perf::elapsed_us);
        drop(guard);
        if prof {
            let ticket = self.ticket;
            let seg_id = self.seg_id;
            let ok = u8::from(res.is_ok());
            crate::perf::emit(|| {
                format!(
                    "ev=gpu_blk t_ms={} seg={seg_id} blk=128 ticket={ticket} wait_ms={:.2} run_ms={:.2} ok={ok}",
                    crate::perf::mono_ms(),
                    crate::perf::us_to_ms(wait_us),
                    crate::perf::us_to_ms(run_us),
                )
            });
        }
        res?;
        if self.cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        Ok(())
    }

    fn supports_256(&self) -> bool {
        self.inner.supports_256()
    }

    fn decode_256(&self, latents_256x128: &[f32], spectrum_out: &mut [f32]) -> Result<(), TtsError> {
        let prof = crate::perf::enabled();
        let t_wait = prof.then(std::time::Instant::now);
        let guard = self
            .gate
            .acquire(self.ticket, &self.cancel, &self.local_cancel)?;
        let wait_us = t_wait.map_or(0, crate::perf::elapsed_us);
        let t_run = prof.then(std::time::Instant::now);
        let res = self.inner.decode_256(latents_256x128, spectrum_out);
        let run_us = t_run.map_or(0, crate::perf::elapsed_us);
        drop(guard);
        if prof {
            let ticket = self.ticket;
            let seg_id = self.seg_id;
            let ok = u8::from(res.is_ok());
            crate::perf::emit(|| {
                format!(
                    "ev=gpu_blk t_ms={} seg={seg_id} blk=256 ticket={ticket} wait_ms={:.2} run_ms={:.2} ok={ok}",
                    crate::perf::mono_ms(),
                    crate::perf::us_to_ms(wait_us),
                    crate::perf::us_to_ms(run_us),
                )
            });
        }
        res?;
        if self.cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gpu_decode_worker<F>(
    scope_lat_rx: mpsc::Receiver<LatentStreamMsg>,
    pcm_tx: mpsc::SyncSender<Result<Vec<f32>, TtsError>>,
    worker_dec: Arc<dyn LatentDecoder>,
    worker_gate: Arc<GpuDecodeGate>,
    worker_ticket: u64,
    seg_id: u64,
    worker_cancel: CancelToken,
    local_cancel: CancelToken,
    mode_256_flag: Option<Arc<std::sync::atomic::AtomicU8>>,
    mut silence_fn: F,
) -> f64
where
    F: FnMut(usize, &mut [f32]) -> Result<(), TtsError>,
{
    let prioritized_dec: Arc<dyn LatentDecoder> = Arc::new(PrioritizedDecoder {
        inner: worker_dec,
        gate: worker_gate.clone(),
        ticket: worker_ticket,
        seg_id,
        cancel: worker_cancel.clone(),
        local_cancel: local_cancel.clone(),
    });
    let mut stream_dec = StreamingLatentDecoder::new(prioritized_dec);
    if let Some(flag) = mode_256_flag {
        stream_dec.set_mode_observer(flag);
    }
    let mut remaining_skip = 0usize;
    let mut worker_decode_ms = 0.0f64;
    let mut ready_res: Option<GpuReadyReservation<'_>> = None;
    loop {
        let msg = match scope_lat_rx.try_recv() {
            Ok(msg) => msg,
            Err(mpsc::TryRecvError::Empty) => {
                // Never hold ready reservation while idle waiting for NPU.
                drop(ready_res.take());
                match scope_lat_rx.recv() {
                    Ok(msg) => msg,
                    Err(_) => break,
                }
            }
            Err(mpsc::TryRecvError::Disconnected) => break,
        };
        let (finalized, is_final, skip_opt) = msg;
        if let Some(s) = skip_opt {
            remaining_skip = s;
        }
        if worker_cancel.is_cancelled() || local_cancel.is_cancelled() {
            drop(ready_res.take());
            if worker_cancel.is_cancelled() {
                let _ = pcm_tx.send(Err(TtsError::Cancelled));
            }
            break;
        }
        if ready_res.is_none() {
            ready_res = Some(worker_gate.reserve_ready(
                worker_ticket,
                &worker_cancel,
                &local_cancel,
            ));
        }
        let mut send_aborted = false;
        let mut send_wait_ms = 0.0f64;
        let mut on_chunk = |chunk: &[f32]| {
            if send_aborted {
                return;
            }
            if worker_cancel.is_cancelled() {
                drop(ready_res.take());
                local_cancel.cancel();
                return;
            }
            let slice = if remaining_skip >= chunk.len() {
                remaining_skip -= chunk.len();
                return;
            } else if remaining_skip > 0 {
                let s = &chunk[remaining_skip..];
                remaining_skip = 0;
                s
            } else {
                chunk
            };
            if !slice.is_empty() {
                match pcm_tx.try_send(Ok(slice.to_vec())) {
                    Ok(()) => {}
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        drop(ready_res.take());
                        send_aborted = true;
                        local_cancel.cancel();
                    }
                    Err(mpsc::TrySendError::Full(returned)) => {
                        // Yield ready reservation while backpressured on blocking PCM send
                        // so background decoding is not starved.
                        drop(ready_res.take());
                        let ts = std::time::Instant::now();
                        if pcm_tx.send(returned).is_err() {
                            send_aborted = true;
                            local_cancel.cancel();
                        }
                        send_wait_ms += ts.elapsed().as_secs_f64() * 1000.0;
                        if !send_aborted
                            && !worker_cancel.is_cancelled()
                            && !local_cancel.is_cancelled()
                        {
                            ready_res = Some(worker_gate.reserve_ready(
                                worker_ticket,
                                &worker_cancel,
                                &local_cancel,
                            ));
                        }
                    }
                }
            }
        };
        let td = std::time::Instant::now();
        let res = stream_dec.push_finalized_latents(
            &finalized,
            is_final,
            &mut silence_fn,
            &local_cancel,
            &mut on_chunk,
        );
        drop(on_chunk);
        // Exclude channel backpressure wait from GPU compute decode_ms.
        worker_decode_ms += (td.elapsed().as_secs_f64() * 1000.0 - send_wait_ms).max(0.0);
        if let Err(err) = res {
            drop(ready_res.take());
            if !send_aborted {
                let _ = pcm_tx.send(Err(err));
            }
            break;
        }
        if send_aborted || is_final {
            drop(ready_res.take());
            break;
        }
    }
    drop(ready_res);
    worker_decode_ms
}
