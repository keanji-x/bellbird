//! Streaming orchestration and bounded/unbounded backpressure queue for `MusicStreamHandle`.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use voice_contract::{CancelToken, ChunkMeta, TtsError};
use voice_runtime::NpuLeaseGuard;

use crate::ActiveStreamGuard;

use super::{
    f32_stereo_to_pcm16_le, normalize_lyrics_for_hash, normalized_rolling_session_id,
    serialize_lyric_alignment_json, sha256_hex, AnchorNodeKind, BellbirdMusicProgress,
    MusicRequestParams, MusicRunner, MusicStreamHooks, RollingAnchorStore, RollingLatentAnchor,
    RollingLatentTail, MUSIC_CHANNEL_DEPTH, MUSIC_FLAG_DECODER_256,
    MUSIC_FLAG_LYRIC_ALIGNMENT_READY, MUSIC_FLAG_NPU_RELEASED, MUSIC_FRAME_BYTES, MUSIC_STAGE_DONE,
    ROLLING_LATENT_DIM,
};

enum MusicStreamMsg {
    Pcm(Vec<u8>),
    Err(TtsError),
    Eof(Option<RollingLatentAnchor>),
}

struct MusicQueueState {
    buf: VecDeque<MusicStreamMsg>,
    npu_released: bool,
    reader_closed: bool,
    producer_closed: bool,
}

/// Cancellable stream queue that buffers without blocking while the producer holds the NPU
/// (breaking cross-stream backpressure deadlocks), then applies bounded backpressure with
/// prompt 5ms cancel wakeups during GPU drain.
struct MusicStreamQueue {
    state: Mutex<MusicQueueState>,
    cv: Condvar,
    bound: usize,
}

impl MusicStreamQueue {
    fn new(bound: usize) -> Self {
        Self {
            state: Mutex::new(MusicQueueState {
                buf: VecDeque::new(),
                npu_released: false,
                reader_closed: false,
                producer_closed: false,
            }),
            cv: Condvar::new(),
            bound: bound.max(1),
        }
    }

    fn mark_npu_released(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.npu_released = true;
        self.cv.notify_all();
    }

    fn close_reader(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.reader_closed = true;
        st.buf.clear();
        self.cv.notify_all();
    }

    fn close_producer(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.producer_closed = true;
        self.cv.notify_all();
    }

    fn push_pcm(&self, bytes: Vec<u8>, cancel: &CancelToken) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if st.reader_closed || cancel.is_cancelled() {
                return false;
            }
            if !st.npu_released || st.buf.len() < self.bound {
                st.buf.push_back(MusicStreamMsg::Pcm(bytes));
                self.cv.notify_all();
                return true;
            }
            let (next, _) = self
                .cv
                .wait_timeout(st, Duration::from_millis(5))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }

    fn push_terminal(&self, msg: MusicStreamMsg) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.reader_closed {
            st.buf.push_back(msg);
        }
        st.producer_closed = true;
        self.cv.notify_all();
    }

    fn pop(&self, cancel: &CancelToken) -> Option<MusicStreamMsg> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(msg) = st.buf.pop_front() {
                self.cv.notify_all();
                return Some(msg);
            }
            if st.producer_closed || st.reader_closed || cancel.is_cancelled() {
                return None;
            }
            let (next, _) = self
                .cv
                .wait_timeout(st, Duration::from_millis(5))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }
}

struct WorkerRollbackGuard<'a> {
    anchor_store: Option<&'a Arc<Mutex<RollingAnchorStore>>>,
    my_seq: Option<u64>,
    queue: &'a Arc<MusicStreamQueue>,
    armed: bool,
}

impl Drop for WorkerRollbackGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let (Some(store), Some(seq)) = (self.anchor_store, self.my_seq) {
            if let Ok(mut guard) = store.lock() {
                guard.rollback(seq);
            }
        }
        self.queue.mark_npu_released();
        self.queue.close_producer();
    }
}

struct MusicReaderState {
    rolling_anchor: Option<Arc<Mutex<RollingAnchorStore>>>,
    my_seq: Option<u64>,
    pending: Vec<u8>,
    pending_off: usize,
    finished: bool,
    eof_committed: bool,
}

#[derive(Default)]
pub(super) struct StreamProgressState {
    pub(super) progress: BellbirdMusicProgress,
    pub(super) lyric_alignment_json: Option<String>,
}

#[cfg(test)]
type BeforeAlignCommitHook = Box<dyn FnOnce() + Send>;

#[cfg(test)]
std::thread_local! {
    pub(super) static BEFORE_ALIGN_COMMIT_HOOK: std::cell::RefCell<Option<BeforeAlignCommitHook>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn set_before_align_commit_hook(hook: Option<BeforeAlignCommitHook>) {
    BEFORE_ALIGN_COMMIT_HOOK.with(|slot| *slot.borrow_mut() = hook);
}

/// Opaque Pull-mode 48 kHz stereo music generation stream.
///
/// Field declaration order guarantees `reader` and `worker` drop BEFORE `_npu_lease`, and
/// `_npu_lease` drops BEFORE `_active_guard`, so the worker exits and exclusive NPU ownership
/// is released strictly BEFORE `active_streams` decrements to zero.
pub struct MusicStreamHandle {
    queue: Arc<MusicStreamQueue>,
    reader: Mutex<MusicReaderState>,
    cancel: CancelToken,
    pub(super) progress_state: Arc<Mutex<StreamProgressState>>,
    worker: Option<JoinHandle<()>>,
    _npu_lease: Option<NpuLeaseGuard>,
    _active_guard: Option<ActiveStreamGuard>,
}

impl MusicStreamHandle {
    pub(crate) fn spawn(
        runner: Arc<dyn MusicRunner>,
        params: MusicRequestParams,
        cancel: CancelToken,
        rolling_anchor: Option<Arc<Mutex<RollingAnchorStore>>>,
        lease: Option<NpuLeaseGuard>,
    ) -> Result<Self, TtsError> {
        let queue = Arc::new(MusicStreamQueue::new(MUSIC_CHANNEL_DEPTH));
        let worker_queue = Arc::clone(&queue);
        let progress_state = Arc::new(Mutex::new(StreamProgressState::default()));
        let worker_progress_state = Arc::clone(&progress_state);
        let lyrics_sha256 = sha256_hex(normalize_lyrics_for_hash(&params.lyrics).as_bytes());
        let is_warmup = params.warmup_only;
        let worker_anchor_arc = if is_warmup {
            None
        } else {
            rolling_anchor.as_ref().map(Arc::clone)
        };
        let worker_cancel = cancel.clone();
        let active_sid = if is_warmup {
            None
        } else {
            normalized_rolling_session_id(params.rolling_session_id.as_deref())
                .map(str::to_owned)
        };
        let node_kind = if is_warmup {
            AnchorNodeKind::Neutral
        } else if active_sid.is_some() {
            AnchorNodeKind::RollingSet
        } else if !params.continue_rolling {
            AnchorNodeKind::ClearOnEof
        } else {
            AnchorNodeKind::Neutral
        };
        let my_seq = worker_anchor_arc.as_ref().and_then(|store| {
            store
                .lock()
                .ok()
                .map(|mut g| g.register_stream(active_sid.clone(), cancel.clone(), node_kind))
        });

        let window_frames_hook = runner.window_frames();
        let worker = std::thread::Builder::new()
            .name("bellbird-music".into())
            .spawn(move || {
                // Guarantees rollback + queue close even if the runner panics.
                let mut rollback_guard = WorkerRollbackGuard {
                    anchor_store: worker_anchor_arc.as_ref(),
                    my_seq,
                    queue: &worker_queue,
                    armed: true,
                };
                if is_warmup {
                    match runner.warmup(&params, &worker_cancel) {
                        Ok(()) if !worker_cancel.is_cancelled() => {
                            if let Ok(mut guard) = worker_progress_state.lock() {
                                guard.progress.stage = MUSIC_STAGE_DONE;
                                guard.progress.flags |= MUSIC_FLAG_NPU_RELEASED;
                                if guard.progress.total > 0 {
                                    guard.progress.current = guard.progress.total;
                                }
                            }
                            worker_queue.mark_npu_released();
                            worker_queue.push_terminal(MusicStreamMsg::Eof(None));
                            rollback_guard.armed = false;
                        }
                        Ok(_) => {
                            worker_queue.mark_npu_released();
                            worker_queue.push_terminal(MusicStreamMsg::Err(TtsError::Cancelled));
                            rollback_guard.armed = false;
                        }
                        Err(err) => {
                            worker_queue.mark_npu_released();
                            worker_queue.push_terminal(MusicStreamMsg::Err(err));
                            rollback_guard.armed = false;
                        }
                    }
                    return;
                }
                let mut resolve_reference = || -> Option<Vec<f32>> {
                    if !params.continue_rolling {
                        return None;
                    }
                    let (store, seq) = (worker_anchor_arc.as_ref()?, my_seq?);
                    store.lock().ok()?.resolve_reference(seq)
                };
                let mut on_progress = |stage: u8, current: u32, total: u32| {
                    if let Ok(mut guard) = worker_progress_state.lock() {
                        guard.progress.stage = stage;
                        guard.progress.current = current;
                        guard.progress.total = total;
                        if !runner.decoder_supports_256() {
                            guard.progress.flags &= !MUSIC_FLAG_DECODER_256;
                        }
                    }
                };
                let mut aborted_send = false;
                let mut on_pcm_f32 = |samples: &[f32]| {
                    if aborted_send || worker_cancel.is_cancelled() {
                        return;
                    }
                    let mut bytes = Vec::with_capacity(samples.len() * 2);
                    f32_stereo_to_pcm16_le(samples, &mut bytes);
                    if bytes.is_empty() {
                        return;
                    }
                    let added_samples = (bytes.len() / 2) as u64;
                    if !worker_queue.push_pcm(bytes, &worker_cancel) {
                        aborted_send = true;
                        worker_cancel.cancel();
                        return;
                    }
                    if let Ok(mut guard) = worker_progress_state.lock() {
                        guard.progress.emitted_samples =
                            guard.progress.emitted_samples.saturating_add(added_samples);
                        if !runner.decoder_supports_256() {
                            guard.progress.flags &= !MUSIC_FLAG_DECODER_256;
                        }
                    }
                };
                let mut on_npu_released = |latents: &[f32]| {
                    if worker_cancel.is_cancelled() {
                        return;
                    }
                    // Publish speculative Pending / PendingClear BEFORE setting NPU_RELEASED flag
                    // or unblocking bounded GPU backpressure so any waiter sees the boundary atomically.
                    if let (Some(store), Some(seq)) = (worker_anchor_arc.as_ref(), my_seq) {
                        if let Some(sid) = active_sid.as_deref() {
                            if let Some(tail) = RollingLatentTail::from_full_latents(
                                latents,
                                latents.len() / ROLLING_LATENT_DIM,
                                window_frames_hook,
                            ) {
                                let candidate = RollingLatentAnchor {
                                    session_id: sid.to_owned(),
                                    latents: tail.latents,
                                    frames: tail.frames,
                                };
                                if let Ok(mut guard) = store.lock() {
                                    guard.publish_pending(seq, candidate);
                                }
                            }
                        } else if node_kind == AnchorNodeKind::ClearOnEof {
                            if let Ok(mut guard) = store.lock() {
                                guard.publish_pending_clear(seq);
                            }
                        }
                    }
                    if !worker_cancel.is_cancelled() {
                        if let Ok(mut guard) = worker_progress_state.lock() {
                            guard.progress.flags |= MUSIC_FLAG_NPU_RELEASED;
                        }
                        worker_queue.mark_npu_released();
                    }
                };
                let mut on_decoder_mode_256 = |is_256: bool| {
                    if let Ok(mut guard) = worker_progress_state.lock() {
                        if is_256 {
                            guard.progress.flags |= MUSIC_FLAG_DECODER_256;
                        } else {
                            guard.progress.flags &= !MUSIC_FLAG_DECODER_256;
                        }
                    }
                };
                let mut on_lyric_alignment =
                    |timeline: &voice_align::lyric_align::LyricAlignmentTimeline| {
                        if worker_cancel.is_cancelled() || timeline.lines.is_empty() {
                            return;
                        }
                        let Some(json) = serialize_lyric_alignment_json(timeline, &lyrics_sha256)
                        else {
                            return;
                        };
                        #[cfg(test)]
                        if let Some(hook) = BEFORE_ALIGN_COMMIT_HOOK.with(|s| s.borrow_mut().take()) {
                            hook();
                        }
                        if let Ok(mut guard) = worker_progress_state.lock() {
                            if !worker_cancel.is_cancelled() {
                                guard.lyric_alignment_json = Some(json);
                                guard.progress.flags |= MUSIC_FLAG_LYRIC_ALIGNMENT_READY;
                            }
                        }
                    };
                let mut hooks = MusicStreamHooks::new(&mut on_progress, &mut on_pcm_f32)
                    .with_deferred_ref(&mut resolve_reference)
                    .with_npu_released(&mut on_npu_released)
                    .with_decoder_mode_256(&mut on_decoder_mode_256)
                    .with_lyric_alignment(&mut on_lyric_alignment);
                let res = runner.run_streaming(&params, &worker_cancel, &mut hooks);
                match res {
                    Ok(tail_opt) if !worker_cancel.is_cancelled() => {
                        let candidate = match (active_sid.as_ref(), tail_opt) {
                            (Some(sid), Some(tail)) => Some(RollingLatentAnchor {
                                session_id: sid.clone(),
                                latents: tail.latents,
                                frames: tail.frames,
                            })
                            .filter(RollingLatentAnchor::is_valid),
                            _ => None,
                        };
                        if let Ok(mut guard) = worker_progress_state.lock() {
                            guard.progress.stage = MUSIC_STAGE_DONE;
                            if guard.progress.total > 0 {
                                guard.progress.current = guard.progress.total;
                            }
                        }
                        worker_queue.mark_npu_released();
                        worker_queue.push_terminal(MusicStreamMsg::Eof(candidate));
                        rollback_guard.armed = false;
                    }
                    Ok(_) => {
                        if let (Some(store), Some(seq)) = (worker_anchor_arc.as_ref(), my_seq) {
                            if let Ok(mut guard) = store.lock() {
                                guard.rollback(seq);
                            }
                        }
                        worker_queue.mark_npu_released();
                        worker_queue.push_terminal(MusicStreamMsg::Err(TtsError::Cancelled));
                        rollback_guard.armed = false;
                    }
                    Err(err) => {
                        if let (Some(store), Some(seq)) = (worker_anchor_arc.as_ref(), my_seq) {
                            if let Ok(mut guard) = store.lock() {
                                guard.rollback(seq);
                            }
                        }
                        worker_queue.mark_npu_released();
                        worker_queue.push_terminal(MusicStreamMsg::Err(err));
                        rollback_guard.armed = false;
                    }
                }
            })
            .map_err(|e| {
                if let (Some(store), Some(seq)) = (rolling_anchor.as_ref(), my_seq) {
                    if let Ok(mut guard) = store.lock() {
                        guard.rollback(seq);
                    }
                }
                TtsError::Internal(format!("spawn music worker failed: {e}"))
            })?;

        Ok(Self {
            queue,
            reader: Mutex::new(MusicReaderState {
                rolling_anchor: if is_warmup { None } else { rolling_anchor },
                my_seq,
                pending: Vec::new(),
                pending_off: 0,
                finished: false,
                eof_committed: false,
            }),
            cancel,
            progress_state,
            worker: Some(worker),
            _npu_lease: lease,
            _active_guard: None,
        })
    }

    pub(crate) fn set_active_stream_guard(&mut self, guard: ActiveStreamGuard) {
        self._active_guard = Some(guard);
    }

    fn rollback_if_uncommitted(&self, reader: &MusicReaderState) {
        if reader.eof_committed {
            return;
        }
        if let (Some(store), Some(seq)) = (reader.rolling_anchor.as_ref(), reader.my_seq) {
            if let Ok(mut guard) = store.lock() {
                guard.rollback(seq);
            }
        }
    }

    pub fn progress(&self) -> BellbirdMusicProgress {
        self.progress_state
            .lock()
            .map(|g| {
                let mut p = g.progress;
                if self.cancel.is_cancelled() {
                    p.flags &= !MUSIC_FLAG_LYRIC_ALIGNMENT_READY;
                }
                p
            })
            .unwrap_or_default()
    }

    pub fn lyric_alignment_json(&self) -> Option<String> {
        self.progress_state.lock().ok().and_then(|g| {
            if !self.cancel.is_cancelled()
                && (g.progress.flags & MUSIC_FLAG_LYRIC_ALIGNMENT_READY) != 0
            {
                g.lyric_alignment_json.clone()
            } else {
                None
            }
        })
    }

    /// Pull 48 kHz stereo PCM16 LE bytes using interior mutability (`&self`) so concurrent
    /// `progress(&self)` polling never creates overlapping `&mut`/`&` borrows across FFI.
    pub fn read_pcm_into(&self, out_buf: &mut [u8]) -> Result<Option<ChunkMeta>, TtsError> {
        if out_buf.len() < MUSIC_FRAME_BYTES {
            return Err(TtsError::InvalidArgument(
                "out_buf must hold at least one stereo PCM16 frame (4 bytes)".into(),
            ));
        }
        let mut reader = self
            .reader
            .lock()
            .map_err(|_| TtsError::Internal("music reader mutex poisoned".into()))?;
        if reader.finished {
            return Ok(None);
        }
        if self.cancel.is_cancelled() {
            reader.finished = true;
            self.rollback_if_uncommitted(&reader);
            return Err(TtsError::Cancelled);
        }
        let max_bytes = (out_buf.len() / MUSIC_FRAME_BYTES) * MUSIC_FRAME_BYTES;
        let mut written = 0usize;

        while written < max_bytes {
            let avail = reader.pending.len().saturating_sub(reader.pending_off);
            if avail > 0 {
                let take = (max_bytes - written).min(avail);
                let aligned_take = (take / MUSIC_FRAME_BYTES) * MUSIC_FRAME_BYTES;
                if aligned_take == 0 {
                    break;
                }
                let off = reader.pending_off;
                out_buf[written..written + aligned_take]
                    .copy_from_slice(&reader.pending[off..off + aligned_take]);
                reader.pending_off += aligned_take;
                written += aligned_take;
                if reader.pending_off >= reader.pending.len() {
                    reader.pending.clear();
                    reader.pending_off = 0;
                }
                continue;
            }
            if written > 0 {
                // Return already-buffered bytes immediately for low latency.
                break;
            }
            match self.queue.pop(&self.cancel) {
                Some(MusicStreamMsg::Pcm(chunk)) => {
                    if self.cancel.is_cancelled() {
                        reader.finished = true;
                        self.rollback_if_uncommitted(&reader);
                        return Err(TtsError::Cancelled);
                    }
                    reader.pending = chunk;
                    reader.pending_off = 0;
                }
                Some(MusicStreamMsg::Err(err)) => {
                    reader.finished = true;
                    self.rollback_if_uncommitted(&reader);
                    return Err(err);
                }
                Some(MusicStreamMsg::Eof(tail_candidate)) => {
                    reader.finished = true;
                    if self.cancel.is_cancelled() {
                        self.rollback_if_uncommitted(&reader);
                        return Err(TtsError::Cancelled);
                    }
                    // Commit rolling anchor mutation strictly upon clean EOF consumption,
                    // re-checking cancellation atomically under the store lock.
                    if let (Some(store), Some(seq)) =
                        (reader.rolling_anchor.as_ref(), reader.my_seq)
                    {
                        if let Ok(mut guard) = store.lock() {
                            guard.commit_eof(seq, tail_candidate, &self.cancel)?;
                        }
                    }
                    reader.eof_committed = true;
                    return Ok(None);
                }
                None => {
                    reader.finished = true;
                    self.rollback_if_uncommitted(&reader);
                    return Err(if self.cancel.is_cancelled() {
                        TtsError::Cancelled
                    } else {
                        TtsError::Internal("music worker terminated unexpectedly".into())
                    });
                }
            }
        }

        if self.cancel.is_cancelled() {
            reader.finished = true;
            self.rollback_if_uncommitted(&reader);
            return Err(TtsError::Cancelled);
        }
        let bytes_written = u32::try_from(written).unwrap_or(u32::MAX);
        Ok(Some(ChunkMeta {
            bytes_written,
            is_final: false,
        }))
    }
}

impl Drop for MusicStreamHandle {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.queue.close_reader();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        if let Ok(reader) = self.reader.lock() {
            self.rollback_if_uncommitted(&reader);
        }
        // Release the NPU lease strictly before `_active_guard` drops so a concurrent
        // `unload_model`/`reset_default_engine` observing `active_streams == 0` never sees
        // a still-held NPU lease and transiently clears `DEFAULT_MUSIC_SLOT`.
        drop(self._npu_lease.take());
    }
}
