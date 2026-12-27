//! Pull-mode PCM streams, admission, producer backpressure, and terminal state.
use crate::buffering::{duration, BufferState, Buffering};
use crate::observation::Observation;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;
use voice_contract::{CancelToken, ChunkMeta, ThermalLevel, TtsError, AUDIO_BYTES_PER_SAMPLE};

/// Pull-mode PCM stream returned by any Voice pipeline.
pub trait PcmStream: Send {
    fn observation(&self) -> Option<&Observation> {
        None
    }

    /// Configure a queued stream before its first read. On-demand sources have no queue.
    fn configure_buffering(&mut self, _: Buffering) -> Result<(), TtsError> {
        Ok(())
    }

    fn read_pcm_into(&mut self, out_buf: &mut [u8]) -> Result<Option<ChunkMeta>, TtsError>;
}

/// Metadata for one pulled PCM chunk from a batched multi-sentence stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchChunkMeta {
    /// Number of valid PCM16 bytes written into caller's buffer (even, 2 bytes per sample).
    pub bytes_written: u32,
    /// Zero-based index into the caller-supplied sentence list for this chunk.
    pub sentence_index: u32,
    /// True if this chunk completes `sentence_index`.
    pub sentence_done: bool,
    /// True if this chunk completes the entire batch stream (or stream was cancelled cleanly).
    pub is_final: bool,
}

/// Pull-mode multi-sentence PCM stream returned by batched pipelines (e.g. Hybrid B=4).
///
/// Guarantees a single `read_pcm_into` call never mixes audio from two different sentences.
pub trait BatchPcmStream: Send {
    /// Remaining playable wall time. Explicit fixed-width users omit this feedback.
    fn report_runway(&mut self, _seconds: f64) {}

    fn read_pcm_into(&mut self, out_buf: &mut [u8]) -> Result<Option<BatchChunkMeta>, TtsError>;
}

pub const STREAM_CHANNEL_CAPACITY: usize = 64;

/// Monotonic `Mutex<u64> + Condvar` epoch signal for lost-wakeup-free cancellable waits.
pub struct SignalEpoch {
    epoch: std::sync::Mutex<u64>,
    changed: std::sync::Condvar,
}

impl Default for SignalEpoch {
    fn default() -> Self {
        Self::new()
    }
}

impl SignalEpoch {
    pub const fn new() -> Self {
        Self {
            epoch: std::sync::Mutex::new(0),
            changed: std::sync::Condvar::new(),
        }
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        *self.epoch.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    pub fn notify(&self) {
        let mut g = self.epoch.lock().unwrap_or_else(|e| e.into_inner());
        *g = g.wrapping_add(1);
        self.changed.notify_all();
    }

    /// Block until the epoch advances past `seen` or `timeout` elapses; returns the latest epoch.
    pub fn wait_timeout_since(&self, seen: u64, timeout: Duration) -> u64 {
        let g = self.epoch.lock().unwrap_or_else(|e| e.into_inner());
        if *g != seen {
            return *g;
        }
        let (g, _) = self
            .changed
            .wait_timeout_while(g, timeout, |cur| *cur == seen)
            .unwrap_or_else(|e| e.into_inner());
        *g
    }
}

static PERMIT_SIGNAL: SignalEpoch = SignalEpoch::new();

/// Process-wide signal notified whenever a [`WorkerPermit`] is released.
#[inline]
pub fn worker_permit_signal() -> &'static SignalEpoch {
    &PERMIT_SIGNAL
}

/// Bound real inference workers across pipelines before allocating their queues and pools.
/// Allow simultaneous system TTS and preview while cool. Existing streams survive a level change.
pub struct WorkerPermit(&'static AtomicUsize);

impl WorkerPermit {
    pub fn acquire_with_cap(
        status: &AtomicU8,
        max_concurrent: usize,
    ) -> Result<Self, TtsError> {
        static ACTIVE: AtomicUsize = AtomicUsize::new(0);
        Self::reserve(
            &ACTIVE,
            ThermalLevel::from(status.load(Ordering::Acquire)),
            max_concurrent.max(1),
        )
    }

    fn reserve(
        active: &'static AtomicUsize,
        level: ThermalLevel,
        max_concurrent: usize,
    ) -> Result<Self, TtsError> {
        let thermal_limit = if level >= ThermalLevel::Moderate {
            1
        } else {
            2
        };
        let limit = thermal_limit.min(max_concurrent.max(1));
        let mut n = active.load(Ordering::Acquire);
        while n < limit {
            match active.compare_exchange_weak(n, n + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(Self(active)),
                Err(actual) => n = actual,
            }
        }
        Err(TtsError::Internal("synthesis workers busy".into()))
    }
}

impl Drop for WorkerPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
        PERMIT_SIGNAL.notify();
    }
}

pub enum StreamItem {
    PcmBytes(Vec<u8>),
    Error(TtsError),
    Done,
}

/// Bytes ready inside Rust, including the partially consumed block. Android's
/// playback position is unknown. Permit one oversized block on an empty queue.
pub struct PcmBudget {
    rate: NonZeroU32,
    state: std::sync::Mutex<BudgetState>,
    changed: std::sync::Condvar,
    #[cfg(test)]
    space_waits: AtomicUsize,
}

struct BudgetState {
    bytes: usize,
    paused: bool,
    // Terminal event or full channel before the byte target was reached.
    release_start: bool,
    // Incremented on consumer recv / release / drop so full-channel senders avoid lost wakeups.
    tx_gen: u64,
    config: Buffering,
}

#[cfg(test)]
impl Default for PcmBudget {
    fn default() -> Self {
        Self::new(NonZeroU32::new(voice_contract::AUDIO_SAMPLE_RATE).unwrap())
    }
}

impl PcmBudget {
    fn new(rate: NonZeroU32) -> Self {
        Self {
            rate,
            state: std::sync::Mutex::new(BudgetState {
                bytes: 0,
                paused: false,
                release_start: false,
                tx_gen: 0,
                config: Buffering::immediate(),
            }),
            changed: std::sync::Condvar::new(),
            #[cfg(test)]
            space_waits: AtomicUsize::new(0),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, BudgetState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reserve(&self, n: usize, cancel: &CancelToken) -> Result<(), TtsError> {
        let mut q = self.lock_state();
        loop {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let state = BufferState {
                queued: duration(q.bytes, self.rate),
                incoming: duration(n, self.rate),
                paused: q.paused,
            };
            let fits = duration(q.bytes.saturating_add(n), self.rate) <= q.config.capacity;
            // A faulty custom policy must not poison the lock or unwind through FFI.
            let wait = q.bytes != 0
                && (!fits
                    || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        q.config.policy.should_wait(state)
                    }))
                    .map_err(|_| TtsError::Internal("backpressure policy panicked".into()))?);
            if !wait {
                q.bytes += n;
                q.paused = false;
                self.changed.notify_all();
                return Ok(());
            }
            if !q.paused {
                q.paused = true;
                self.changed.notify_all();
            }
            // External C cancellation is atomic and does not take this mutex.
            q = self
                .changed
                .wait_timeout(q, Duration::from_millis(10))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    fn release(&self, n: usize) {
        let mut q = self.lock_state();
        q.bytes = q.bytes.saturating_sub(n);
        q.tx_gen = q.tx_gen.wrapping_add(1);
        self.changed.notify_all();
    }

    fn release_start(&self) {
        let mut q = self.lock_state();
        q.release_start = true;
        // Do NOT increment `tx_gen`: full-channel senders call `release_start()` themselves
        // before waiting for space, and bumping `tx_gen` here would cause a 100% CPU busy-spin.
        self.changed.notify_all();
    }

    fn space_epoch(&self) -> u64 {
        self.lock_state().tx_gen
    }

    pub fn notify_space(&self) {
        let mut q = self.lock_state();
        q.tx_gen = q.tx_gen.wrapping_add(1);
        self.changed.notify_all();
    }

    fn wait_for_space_since(&self, seen: u64, cancel: &CancelToken, timeout: Duration) {
        let q = self.lock_state();
        if q.tx_gen != seen || cancel.is_cancelled() {
            return;
        }
        #[cfg(test)]
        self.space_waits.fetch_add(1, Ordering::Relaxed);
        // External C cancellation is atomic and cannot directly notify this Condvar; bound wait.
        let _ = self
            .changed
            .wait_timeout_while(q, timeout, |s| s.tx_gen == seen && !cancel.is_cancelled())
            .unwrap_or_else(|e| e.into_inner());
    }

    fn wait_for_start(&self, cancel: &CancelToken, worker: &JoinHandle<()>) {
        let mut q = self.lock_state();
        // A producer blocked on either limit needs the reader to make progress.
        // A finished worker may have queued a short utterance, error or no Done.
        while duration(q.bytes, self.rate) < q.config.startup
            && !q.paused
            && !q.release_start
            && !cancel.is_cancelled()
            && !worker.is_finished()
        {
            q = self
                .changed
                .wait_timeout(q, Duration::from_millis(10))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

#[derive(Clone)]
pub struct StreamSender {
    tx: SyncSender<StreamItem>,
    budget: Arc<PcmBudget>,
}

impl StreamSender {
    pub fn new(tx: SyncSender<StreamItem>, output_hz: u32) -> Result<Self, TtsError> {
        let rate = NonZeroU32::new(output_hz)
            .ok_or_else(|| TtsError::InvalidArgument("zero PCM output rate".into()))?;
        Ok(Self {
            tx,
            budget: Arc::new(PcmBudget::new(rate)),
        })
    }

    pub fn budget(&self) -> Arc<PcmBudget> {
        self.budget.clone()
    }

    pub fn send(&self, item: StreamItem, cancel: &CancelToken) -> Result<(), TtsError> {
        let n = match &item {
            StreamItem::PcmBytes(bytes) => bytes.len(),
            _ => {
                self.budget.release_start();
                return send_stream_item_cancellable(&self.tx, item, cancel, &self.budget);
            }
        };
        self.budget.reserve(n, cancel)?;
        let result = send_stream_item_cancellable(&self.tx, item, cancel, &self.budget);
        if result.is_err() {
            self.budget.release(n);
        }
        result
    }
}

enum ReadState {
    Data,
    PendingError(TtsError),
    Done,
    Cancelled,
}

/// Shared pull protocol for background model workers. Only `StreamItem::Done` is a successful EOF.
pub struct WorkerPcmStream {
    budget: Arc<PcmBudget>,
    rx: Option<Receiver<StreamItem>>,
    cancel: CancelToken,
    pending: Vec<u8>,
    observation: Option<Observation>,
    pending_pos: usize,
    started: bool,
    state: ReadState,
    worker: Option<JoinHandle<()>>,
}

impl Drop for WorkerPcmStream {
    fn drop(&mut self) {
        // Cancel AND disconnect the receiver BEFORE joining the worker thread so a full
        // bounded sync_channel can NEVER deadlock `voice_stream_free`.
        self.cancel.cancel();
        drop(self.rx.take());
        self.budget.notify_space();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl WorkerPcmStream {
    pub fn new(
        rx: Receiver<StreamItem>,
        cancel: CancelToken,
        worker: JoinHandle<()>,
        budget: Arc<PcmBudget>,
    ) -> Self {
        Self {
            budget,
            rx: Some(rx),
            cancel,
            pending: Vec::new(),
            observation: None,
            pending_pos: 0,
            started: false,
            state: ReadState::Data,
            worker: Some(worker),
        }
    }

    pub fn observed(mut self, obs: Observation) -> Self {
        self.observation = Some(obs);
        self
    }

    fn receive(&mut self, timeout: Duration) {
        let rx = self.rx.as_ref().expect("receiver present until drop");
        match rx.recv_timeout(timeout) {
            Ok(StreamItem::PcmBytes(bytes)) => {
                self.pending = bytes;
                self.pending_pos = 0;
                self.budget.notify_space();
            }
            Ok(StreamItem::Done) => {
                self.state = ReadState::Done;
                self.budget.notify_space();
            }
            Ok(StreamItem::Error(TtsError::Cancelled)) => {
                self.state = ReadState::Cancelled;
                self.budget.notify_space();
            }
            Ok(StreamItem::Error(err)) => {
                self.state = ReadState::PendingError(err);
                self.budget.notify_space();
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                self.state = if self.cancel.is_cancelled() {
                    ReadState::Cancelled
                } else {
                    ReadState::PendingError(TtsError::Internal(
                        "PCM worker disconnected before Done".into(),
                    ))
                };
            }
        }
    }
}

impl PcmStream for WorkerPcmStream {
    fn observation(&self) -> Option<&Observation> {
        self.observation.as_ref()
    }

    fn configure_buffering(&mut self, config: Buffering) -> Result<(), TtsError> {
        if self.started {
            return Err(TtsError::InvalidArgument("stream already started".into()));
        }
        let mut q = self.budget.lock_state();
        q.config = config;
        q.paused = false;
        self.budget.changed.notify_all();
        Ok(())
    }

    fn read_pcm_into(&mut self, out_buf: &mut [u8]) -> Result<Option<ChunkMeta>, TtsError> {
        let max_bytes =
            out_buf.len().min(u32::MAX as usize) / AUDIO_BYTES_PER_SAMPLE * AUDIO_BYTES_PER_SAMPLE;
        loop {
            match &self.state {
                ReadState::PendingError(err) => return Err(err.clone()),
                ReadState::Done => return Ok(None),
                ReadState::Cancelled => return Err(TtsError::Cancelled),
                ReadState::Data => {}
            }
            if self.cancel.is_cancelled() {
                self.state = ReadState::Cancelled;
                return Err(TtsError::Cancelled);
            }
            if max_bytes == 0 {
                return Err(TtsError::InvalidArgument(
                    "buffer must fit one PCM16 sample".into(),
                ));
            }
            if !self.started {
                self.started = true;
                self.budget
                    .wait_for_start(&self.cancel, self.worker.as_ref().unwrap());
                continue;
            }
            if self.pending_pos < self.pending.len() {
                break;
            }
            self.receive(Duration::from_millis(5));
        }

        let n = max_bytes.min(self.pending.len() - self.pending_pos);
        out_buf[..n].copy_from_slice(&self.pending[self.pending_pos..self.pending_pos + n]);
        if let Some(obs) = &self.observation {
            obs.update(|s| s.pcm(&out_buf[..n], self.pending_pos == 0));
        }
        self.pending_pos += n;
        self.budget.release(n);
        if self.pending_pos == self.pending.len() {
            // Preserve a peeked error across the successful delivery of these bytes.
            self.receive(Duration::ZERO);
        }
        Ok(Some(ChunkMeta {
            bytes_written: n as u32,
            is_final: matches!(self.state, ReadState::Done),
        }))
    }
}

pub fn send_stream_item_cancellable(
    tx: &SyncSender<StreamItem>,
    mut item: StreamItem,
    cancel: &CancelToken,
    budget: &PcmBudget,
) -> Result<(), TtsError> {
    loop {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let seen = budget.space_epoch();
        match tx.try_send(item) {
            Ok(()) => return Ok(()),
            Err(TrySendError::Full(returned)) => {
                budget.release_start();
                item = returned;
                budget.wait_for_space_since(seen, cancel, Duration::from_millis(10));
            }
            Err(TrySendError::Disconnected(_)) => {
                return Err(TtsError::Cancelled);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn stream_rejects_zero_output_rate() {
        let (tx, _rx) = mpsc::sync_channel(1);
        assert!(matches!(
            StreamSender::new(tx, 0),
            Err(TtsError::InvalidArgument(_))
        ));
    }

    #[test]
    fn byte_budget_allows_large_first_chunk_and_unblocks_on_cancel() {
        let budget = Arc::new(PcmBudget::default());
        let token = CancelToken::new();
        let max = 3 * 48_000;
        budget.state.lock().unwrap().config.capacity = Duration::from_secs(3);
        budget.reserve(max + 2, &token).unwrap();
        let other = budget.clone();
        let stop = token.clone();
        let waiter = std::thread::spawn(move || other.reserve(2, &stop));
        budget.release(2);
        token.cancel();
        assert_eq!(waiter.join().unwrap(), Err(TtsError::Cancelled));
        budget.release(2);
        budget.reserve(2, &CancelToken::new()).unwrap();
        assert_eq!(budget.state.lock().unwrap().bytes, max);
    }

    #[test]
    fn admission_releases_worker_slot_and_respects_heat() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let one = WorkerPermit::reserve(&COUNT, ThermalLevel::None, 2).unwrap();
        assert!(WorkerPermit::reserve(&COUNT, ThermalLevel::Moderate, 2).is_err());
        // Exclusive cap (e.g. Full-NPU stateful LM) rejects a second stream even while cool.
        assert!(WorkerPermit::reserve(&COUNT, ThermalLevel::None, 1).is_err());
        let two = WorkerPermit::reserve(&COUNT, ThermalLevel::Light, 2).unwrap();
        assert!(WorkerPermit::reserve(&COUNT, ThermalLevel::None, 2).is_err());
        drop((one, two));
        assert!(WorkerPermit::reserve(&COUNT, ThermalLevel::Critical, 2).is_ok());
        assert_eq!(COUNT.load(Ordering::Acquire), 0);
    }

    #[test]
    fn shared_stream_drop_unblocks_full_pcm_and_terminal_queues() {
        for terminal in [
            StreamItem::PcmBytes(vec![3, 4]),
            StreamItem::Done,
            StreamItem::Error(TtsError::Internal("worker failed".into())),
        ] {
            let token = CancelToken::new();
            let worker_token = token.clone();
            let (tx, rx) = mpsc::sync_channel(1);
            tx.send(StreamItem::PcmBytes(vec![1, 2])).unwrap();
            let (ready_tx, ready_rx) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                let Err(TrySendError::Full(item)) = tx.try_send(terminal) else {
                    panic!("expected full queue")
                };
                ready_tx.send(()).unwrap();
                assert_eq!(
                    send_stream_item_cancellable(&tx, item, &worker_token, &PcmBudget::default()),
                    Err(TtsError::Cancelled)
                );
            });
            let stream = WorkerPcmStream::new(rx, token.clone(), worker, Arc::default());
            ready_rx.recv().unwrap();
            let (done_tx, done_rx) = mpsc::channel();
            let dropper = std::thread::spawn(move || {
                drop(stream);
                done_tx.send(()).unwrap();
            });
            done_rx
                .recv_timeout(Duration::from_millis(200))
                .expect("stream drop blocked");
            dropper.join().unwrap();
            assert!(token.is_cancelled());
        }
    }

    #[test]
    fn shared_stream_preserves_peeked_error_even_after_cancellation() {
        let (tx, rx) = mpsc::sync_channel(2);
        let token = CancelToken::new();
        let error = TtsError::Internal("decoder failed".into());
        tx.send(StreamItem::PcmBytes(vec![1, 2, 3, 4])).unwrap();
        tx.send(StreamItem::Error(error.clone())).unwrap();
        let mut stream =
            WorkerPcmStream::new(rx, token.clone(), std::thread::spawn(|| {}), Arc::default());
        let mut buf = [0; 3];
        for pair in [[1, 2], [3, 4]] {
            assert_eq!(
                stream.read_pcm_into(&mut buf),
                Ok(Some(ChunkMeta {
                    bytes_written: 2,
                    is_final: false
                }))
            );
            assert_eq!(buf[..2], pair);
        }
        token.cancel();
        assert_eq!(stream.read_pcm_into(&mut buf), Err(error));
    }

    #[test]
    fn shared_stream_requires_explicit_done() {
        for done in [false, true] {
            let (tx, rx) = mpsc::sync_channel(1);
            if done {
                tx.send(StreamItem::Done).unwrap();
            }
            drop(tx);
            let mut stream = WorkerPcmStream::new(
                rx,
                CancelToken::new(),
                std::thread::spawn(|| {}),
                Arc::default(),
            );
            let result = stream.read_pcm_into(&mut [0; 2]);
            if done {
                assert_eq!(result, Ok(None));
            } else {
                assert!(matches!(result, Err(TtsError::Internal(_))));
            }
        }
    }

    fn queued_stream(
        slots: usize,
        config: Buffering,
        run: impl FnOnce(StreamSender, CancelToken) + Send + 'static,
    ) -> WorkerPcmStream {
        let (tx, rx) = mpsc::sync_channel(slots);
        let tx = StreamSender::new(tx, voice_contract::AUDIO_SAMPLE_RATE).unwrap();
        let budget = tx.budget();
        let cancel = CancelToken::new();
        let token = cancel.clone();
        let worker = std::thread::spawn(move || run(tx, token));
        let mut stream = WorkerPcmStream::new(rx, cancel, worker, budget);
        stream.configure_buffering(config).unwrap();
        stream
    }

    #[test]
    fn only_delivered_block_edges_count_as_seams() {
        let obs = Observation::default();
        let mut stream = queued_stream(3, Buffering::immediate(), |tx, token| {
            for block in [vec![0, 0, 0, 64], vec![0, 0]] {
                tx.send(StreamItem::PcmBytes(block), &token).unwrap();
            }
            tx.send(StreamItem::Done, &token).unwrap();
        })
        .observed(obs.clone());
        for expected in [0, 0, 1] {
            stream.read_pcm_into(&mut [0; 2]).unwrap().unwrap();
            assert_eq!(obs.update(|s| s.boundary), expected);
        }
    }

    #[test]
    fn faulty_policy_returns_error_and_does_not_poison_the_reader() {
        use crate::buffering::BackpressurePolicy;
        struct Fault;
        impl BackpressurePolicy for Fault {
            fn should_wait(&self, _: BufferState) -> bool {
                panic!("injected policy fault")
            }
        }
        let budget = PcmBudget::default();
        budget.lock_state().config =
            Buffering::new(Duration::ZERO, Duration::from_secs(1), Fault).unwrap();
        let token = CancelToken::new();
        budget.reserve(2, &token).unwrap();
        assert!(matches!(
            budget.reserve(2, &token),
            Err(TtsError::Internal(_))
        ));
        assert!(!budget.state.is_poisoned());
        budget.release(2);
        assert_eq!(budget.lock_state().bytes, 0);
    }

    #[test]
    fn initial_gate_only_blocks_until_target_and_only_once() {
        let (go, wait) = mpsc::channel();
        let (sent, ready) = mpsc::channel();
        let mut stream = queued_stream(4, Buffering::audiobook(), move |tx, token| {
            tx.send(StreamItem::PcmBytes(vec![1; 4 * 48_000]), &token)
                .unwrap();
            sent.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(2)).unwrap();
            tx.send(StreamItem::PcmBytes(vec![2; 48_000]), &token)
                .unwrap();
            wait.recv_timeout(Duration::from_secs(2)).unwrap();
            tx.send(StreamItem::Done, &token).unwrap();
        });
        ready.recv().unwrap();
        let (send, recv) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            let mut out = vec![0; 4 * 48_000];
            for _ in 0..2 {
                let n = stream
                    .read_pcm_into(&mut out)
                    .unwrap()
                    .unwrap()
                    .bytes_written;
                send.send((out[0], n)).unwrap();
            }
            assert!(stream.configure_buffering(Buffering::audiobook()).is_err());
            assert_eq!(stream.read_pcm_into(&mut out), Ok(None));
        });
        assert_eq!(
            recv.recv_timeout(Duration::from_millis(30)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        go.send(()).unwrap();
        assert_eq!(
            recv.recv_timeout(Duration::from_secs(1)).unwrap(),
            (1, 192_000)
        );
        assert_eq!(
            recv.recv_timeout(Duration::from_secs(1)).unwrap(),
            (2, 48_000)
        );
        go.send(()).unwrap();
        reader.join().unwrap();
    }

    #[test]
    fn short_eof_full_channel_and_oversized_next_block_release_gate() {
        for (slots, sizes) in [(4, vec![4]), (1, vec![2, 4, 6]), (4, vec![2, 15 * 48_000])] {
            let expected: usize = sizes.iter().sum();
            let mut stream = queued_stream(slots, Buffering::audiobook(), move |tx, token| {
                for size in sizes {
                    tx.send(StreamItem::PcmBytes(vec![42; size]), &token)
                        .unwrap();
                }
                tx.send(StreamItem::Done, &token).unwrap();
            });
            let (send, recv) = mpsc::channel();
            let reader = std::thread::spawn(move || {
                let mut out = [0; 9600];
                let mut total = 0;
                while let Some(meta) = stream.read_pcm_into(&mut out).unwrap() {
                    let n = meta.bytes_written as usize;
                    assert!(out[..n].iter().all(|&x| x == 42));
                    total += n;
                }
                send.send(total).unwrap();
            });
            assert_eq!(recv.recv_timeout(Duration::from_secs(2)).unwrap(), expected);
            reader.join().unwrap();
        }
    }

    #[test]
    fn cancellation_and_failure_wake_initial_read() {
        let mut stream = queued_stream(2, Buffering::audiobook(), |tx, token| {
            tx.send(
                StreamItem::Error(TtsError::Internal("decoder".into())),
                &token,
            )
            .unwrap();
        });
        assert_eq!(
            stream.read_pcm_into(&mut [0; 2]),
            Err(TtsError::Internal("decoder".into()))
        );
        let mut stream = queued_stream(2, Buffering::audiobook(), |_tx, token| {
            while !token.is_cancelled() {
                std::thread::sleep(Duration::from_millis(2));
            }
        });
        let token = stream.cancel.clone();
        let (send, recv) = mpsc::channel();
        let reader =
            std::thread::spawn(move || send.send(stream.read_pcm_into(&mut [0; 2])).unwrap());
        std::thread::sleep(Duration::from_millis(20));
        token.cancel();
        assert_eq!(
            recv.recv_timeout(Duration::from_secs(1)).unwrap(),
            Err(TtsError::Cancelled)
        );
        reader.join().unwrap();
    }

    #[test]
    fn watermark_waits_for_low_while_fixed_resumes_as_soon_as_it_fits() {
        use crate::buffering::FixedBudget;
        check_watermarks(24_000);
        check_watermarks(44_100);
        check_watermarks(48_000);
        assert!(
            Buffering::new(Duration::from_secs(5), Duration::from_secs(3), FixedBudget).is_err()
        );
        let imm = Buffering::immediate();
        assert_eq!(imm.startup, Duration::ZERO);
        assert_eq!(imm.capacity, Duration::from_secs(10));
    }

    fn check_watermarks(hz: u32) {
        use crate::buffering::FixedBudget;
        let second = hz as usize * AUDIO_BYTES_PER_SAMPLE;
        for hysteresis in [true, false] {
            let b = Arc::new(PcmBudget::new(NonZeroU32::new(hz).unwrap()));
            b.state.lock().unwrap().config = if hysteresis {
                Buffering::audiobook()
            } else {
                Buffering::new(Duration::ZERO, Duration::from_secs(15), FixedBudget).unwrap()
            };
            let cancel = CancelToken::new();
            b.reserve(15 * second, &cancel).unwrap();
            let worker = b.clone();
            let (send, recv) = mpsc::channel();
            let join =
                std::thread::spawn(move || send.send(worker.reserve(second, &cancel)).unwrap());
            let q = b.state.lock().unwrap();
            let (q, _) = b
                .changed
                .wait_timeout_while(q, Duration::from_secs(1), |q| !q.paused)
                .unwrap();
            assert!(q.paused);
            drop(q);
            b.release(second);
            if hysteresis {
                assert_eq!(
                    recv.recv_timeout(Duration::from_millis(30)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                );
                b.release(9 * second);
            }
            assert_eq!(recv.recv_timeout(Duration::from_secs(1)).unwrap(), Ok(()));
            join.join().unwrap();
        }
    }

    #[test]
    fn send_stream_item_cancellable_wakes_on_space_notify_and_cancel() {
        let (tx, rx) = mpsc::sync_channel(1);
        let budget = Arc::new(PcmBudget::default());
        let cancel = CancelToken::new();
        // Fill the channel so the next send blocks on the Condvar.
        send_stream_item_cancellable(&tx, StreamItem::PcmBytes(vec![1, 2]), &cancel, &budget)
            .unwrap();

        // 1. Consumer drain + notify_space wakes sender promptly without busy-spinning.
        let seen_before = budget.space_epoch();
        budget.release_start();
        assert_eq!(
            budget.space_epoch(),
            seen_before,
            "release_start must not advance tx_gen"
        );
        let tx_w = tx.clone();
        let b_w = Arc::clone(&budget);
        let c_w = cancel.clone();
        let (done_tx, done_rx) = mpsc::channel();
        let sender = std::thread::spawn(move || {
            let res = send_stream_item_cancellable(
                &tx_w,
                StreamItem::PcmBytes(vec![3, 4]),
                &c_w,
                &b_w,
            );
            done_tx.send(res).unwrap();
        });
        assert_eq!(
            done_rx.recv_timeout(Duration::from_millis(55)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        let waits = budget.space_waits.load(Ordering::Relaxed);
        assert!(
            (1..=12).contains(&waits),
            "expected bounded Condvar waits over 55ms (no busy-spin), got {waits}"
        );
        assert!(matches!(rx.recv(), Ok(StreamItem::PcmBytes(v)) if v == [1, 2]));
        budget.notify_space();
        assert_eq!(done_rx.recv_timeout(Duration::from_secs(1)).unwrap(), Ok(()));
        sender.join().unwrap();

        // 2. External cancel unblocks a full-channel sender promptly.
        let c2 = CancelToken::new();
        let c2_w = c2.clone();
        let b_w2 = Arc::clone(&budget);
        let (done_tx2, done_rx2) = mpsc::channel();
        let sender2 = std::thread::spawn(move || {
            let res = send_stream_item_cancellable(
                &tx,
                StreamItem::PcmBytes(vec![5, 6]),
                &c2_w,
                &b_w2,
            );
            done_tx2.send(res).unwrap();
        });
        assert_eq!(
            done_rx2.recv_timeout(Duration::from_millis(25)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        c2.cancel();
        assert_eq!(
            done_rx2.recv_timeout(Duration::from_secs(1)).unwrap(),
            Err(TtsError::Cancelled)
        );
        sender2.join().unwrap();
    }

    #[test]
    fn worker_permit_drop_notifies_signal_epoch() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let sig = worker_permit_signal();
        let permit = WorkerPermit::reserve(&COUNT, ThermalLevel::None, 1).unwrap();
        let seen = sig.epoch();
        let (ready_tx, ready_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            ready_tx.send(()).unwrap();
            let next = sig.wait_timeout_since(seen, Duration::from_secs(5));
            done_tx.send(next).unwrap();
        });
        ready_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        let t0 = std::time::Instant::now();
        drop(permit);
        let next = done_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_ne!(next, seen);
        assert!(t0.elapsed() < Duration::from_millis(500));
        waiter.join().unwrap();
    }
}
