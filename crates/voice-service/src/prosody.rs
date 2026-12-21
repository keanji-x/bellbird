//! Decoupled lifecycle, epoch-guarded hot-swap, and single-worker scheduling for optional
//! System 1 prosody direction (`GLOBAL_PROSODY`).
//!
//! Guarantees:
//! - Strict single-model residency by construction: one lazily spawned persistent
//!   `"prosody-sys1"` worker thread exclusively owns the resident `Option<ActiveDirector>`.
//! - Short-lock snapshots only: model loading, inference, `Drop` (unmap + pool join), and
//!   proxy handle unregistration NEVER execute while holding the state mutex.
//! - Monotonic `epoch` prevents slow background loads from resurrecting after a newer `OFF`
//!   toggle, intensity change, or model switch.
//! - Honest `Unloading` state: `set_config(Off)` and `unload()` only transition to `Off`/`Unloaded`
//!   once the worker has dropped the resident model and returned to idle.
//! - Separates read-only TTS `CancelToken` from independent classifier `task_cancel: AtomicBool`
//!   so `OFF`, model switch, or timeout NEVER cancels the active TTS audio stream.
//! - Never logs raw book text.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use voice_contract::{
    CancelToken, ModelSource, ProsodyDecision, ProsodyDecisionSource, ProsodyIntensity,
    ProsodyMode, ProsodyModelSummary, ProsodyRequest, ProsodyResolver, ProsodyState, ThermalLevel,
    TtsError,
};
use voice_hal::DeviceProfile;
use voice_prosody::{
    inspect_prosody_qtts, validate_prosody_qtts_streaming, ProsodyDirector, QttsProsodyDirector,
    RulesOnlyDirector,
};
use voice_runtime::{LoadedModel, MemoryFootprint, NpuPolicy, ProtectedHandle, ResidencyState};

use crate::source_key::ModelSourceKey;

/// Lightweight metadata-only proxy registered with [`crate::EngineRuntime`] so external callers
/// can observe prosody residency without obtaining a strong `Arc<QttsProsodyDirector>` that could
/// outlive `ProsodyManager`'s single-residency worker ownership.
struct ProsodyRegistryProxy {
    model_id: String,
    mmap_bytes: u64,
}

impl LoadedModel for ProsodyRegistryProxy {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn arch(&self) -> &str {
        "prosody_lm"
    }

    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::CoResident
    }

    fn residency(&self) -> ResidencyState {
        ResidencyState::Active
    }

    fn memory_footprint(&self) -> MemoryFootprint {
        MemoryFootprint {
            mmap_bytes: self.mmap_bytes,
            cpu_ram_bytes: 0,
            npu_bytes: 0,
        }
    }

    fn park_npu(&self) -> Result<(), TtsError> {
        Ok(())
    }

    fn activate_npu(&self) -> Result<(), TtsError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn into_any_arc(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync> {
        self
    }
}

/// RAII guard unregistering a service-owned [`ProsodyRegistryProxy`] handle on `Drop`.
///
/// Because [`ProsodyRegistryProxy`] is [`NpuPolicy::CoResident`], `unload_protected` bypasses
/// `TransitionGuard` and is guaranteed to succeed even during concurrent exclusive NPU transitions.
struct ProsodyHandleGuard(Option<ProtectedHandle>);

impl ProsodyHandleGuard {
    fn new(token: ProtectedHandle) -> Self {
        Self(Some(token))
    }
}

impl Drop for ProsodyHandleGuard {
    fn drop(&mut self) {
        if let Some(token) = self.0.take() {
            let _ = crate::runtime().unload_protected(token);
        }
    }
}

/// Status snapshot exported to Settings UI via `bellbird_prosody_status_json`.
#[derive(Debug, Clone)]
pub struct ProsodyStatusSnapshot {
    pub mode: ProsodyMode,
    pub intensity: ProsodyIntensity,
    pub state: ProsodyState,
    pub epoch: u64,
    pub active_path: Option<String>,
    pub model: Option<ProsodyModelSummary>,
    pub last_error: Option<String>,
    pub auto_hits: u64,
    pub rules_hits: u64,
    pub fallbacks: u64,
    pub timeouts: u64,
}

struct ActiveDirector {
    director: Arc<dyn ProsodyDirector>,
    handle: Option<ProsodyHandleGuard>,
}

impl Drop for ActiveDirector {
    fn drop(&mut self) {
        // Unregister proxy handle first, then drop the underlying director.
        drop(self.handle.take());
    }
}

type JobDoneCell = Arc<(Mutex<Option<Option<ProsodyDecision>>>, Condvar)>;

struct ClassifyTask {
    raw_text: String,
    intensity: ProsodyIntensity,
    stream_cancel: CancelToken,
    task_cancel: Arc<AtomicBool>,
    epoch_cancel: Arc<AtomicBool>,
    done: JobDoneCell,
}

struct PendingPrefetch {
    stream_id: u64,
    sentence_index: usize,
    epoch: u64,
    task_cancel: Arc<AtomicBool>,
    done: JobDoneCell,
}

struct ProsodySlot {
    /// Monotonic config/work epoch (bumped on mode, intensity, unload, load, or unexpected exit).
    epoch: u64,
    /// Lifecycle load epoch (bumped ONLY on mode change, unload, load, or unexpected exit;
    /// intensity-only changes do NOT abort an in-flight model load).
    load_epoch: u64,
    mode: ProsodyMode,
    intensity: ProsodyIntensity,
    state: ProsodyState,
    active_key: Option<ModelSourceKey>,
    active_path: Option<String>,
    active_summary: Option<ProsodyModelSummary>,
    last_error: Option<String>,
    epoch_cancel: Arc<AtomicBool>,
    load_cancel: Arc<AtomicBool>,
    prefetch: Option<PendingPrefetch>,
    /// Freshly loaded director handed off to the persistent worker thread.
    /// Written only while `!director_resident && !worker_busy && !unload_requested`.
    pending_install: Option<ActiveDirector>,
    /// Single-slot queued classification request for the persistent worker thread.
    pending_task: Option<ClassifyTask>,
    /// Cancellation flag for the task currently executing on the worker thread (if any).
    active_task_cancel: Option<Arc<AtomicBool>>,
    /// Monotonic identifier of the currently active worker thread (`None` when stopped).
    /// Exiting workers only mutate `slot` if `slot.worker_id == Some(my_worker_id)`.
    worker_id: Option<u64>,
    /// True from the moment a director is handed to the worker until the worker finishes `Drop`.
    director_resident: bool,
    /// True while the worker is executing `direct_sentence` or `Drop` outside the mutex.
    worker_busy: bool,
    /// Signals the worker to drop any resident or pending director before accepting new work.
    unload_requested: bool,
    /// Signals the worker to terminate after draining any resident or pending director.
    shutdown: bool,
    loading_active: bool,
    auto_hits: u64,
    rules_hits: u64,
    fallbacks: u64,
    timeouts: u64,
}

impl Default for ProsodySlot {
    fn default() -> Self {
        Self {
            epoch: 0,
            load_epoch: 0,
            mode: ProsodyMode::Off,
            intensity: ProsodyIntensity::Standard,
            state: ProsodyState::Off,
            active_key: None,
            active_path: None,
            active_summary: None,
            last_error: None,
            epoch_cancel: Arc::new(AtomicBool::new(false)),
            load_cancel: Arc::new(AtomicBool::new(false)),
            prefetch: None,
            pending_install: None,
            pending_task: None,
            active_task_cancel: None,
            worker_id: None,
            director_resident: false,
            worker_busy: false,
            unload_requested: false,
            shutdown: false,
            loading_active: false,
            auto_hits: 0,
            rules_hits: 0,
            fallbacks: 0,
            timeouts: 0,
        }
    }
}

impl ProsodySlot {
    fn is_drained(&self) -> bool {
        !self.director_resident
            && !self.worker_busy
            && !self.unload_requested
            && self.pending_install.is_none()
    }

    fn settle_idle_state_if_drained(&mut self) {
        if self.is_drained()
            && !self.loading_active
            && matches!(self.state, ProsodyState::Unloading | ProsodyState::Loading)
        {
            self.state = match self.mode {
                ProsodyMode::Off => ProsodyState::Off,
                ProsodyMode::RulesOnly => ProsodyState::Ready,
                ProsodyMode::AutoModel => ProsodyState::Unloaded,
            };
        }
    }

    /// Bump the work epoch and cancel cached prefetch / active classification tasks without
    /// aborting an in-flight model load (used for intensity-only updates).
    fn bump_epoch_and_cancel_work(&mut self) -> Option<Arc<AtomicBool>> {
        self.epoch = self.epoch.wrapping_add(1);
        let new_cancel = Arc::new(AtomicBool::new(false));
        let prev_cancel = std::mem::replace(&mut self.epoch_cancel, new_cancel);
        prev_cancel.store(true, Ordering::Release);
        let old_pf = self.prefetch.take().map(|p| p.task_cancel);
        if let Some(queued) = self.pending_task.take() {
            queued.task_cancel.store(true, Ordering::Release);
            complete_job(&queued.done, None);
        }
        if let Some(active_cancel) = self.active_task_cancel.take() {
            active_cancel.store(true, Ordering::Release);
        }
        old_pf
    }

    /// Bump both work and load epochs, cancelling in-flight tasks AND any active model load.
    fn bump_load_epoch_and_cancel_all(&mut self) -> (Arc<AtomicBool>, Option<Arc<AtomicBool>>) {
        let old_pf = self.bump_epoch_and_cancel_work();
        self.load_epoch = self.load_epoch.wrapping_add(1);
        let new_load_cancel = Arc::new(AtomicBool::new(false));
        let prev_load_cancel = std::mem::replace(&mut self.load_cancel, Arc::clone(&new_load_cancel));
        prev_load_cancel.store(true, Ordering::Release);
        (new_load_cancel, old_pf)
    }
}

fn complete_job(done: &JobDoneCell, res: Option<ProsodyDecision>) {
    let (lock, cv) = &**done;
    let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
    *g = Some(res);
    cv.notify_all();
}

/// Deterministic worker teardown:
/// 1. Drops `active` (director + proxy handle) and any `pending_install` strictly outside `slot` lock.
/// 2. Mutates `slot` ONLY if `slot.worker_id == Some(worker_id)` so an exiting old worker can never
///    clobber a newer worker.
/// 3. Strictly LAST: signals `queued_task` and `pending_done` so callers wake only after teardown
///    is 100% complete.
fn teardown_worker_and_notify(
    slot: &Arc<(Mutex<ProsodySlot>, Condvar)>,
    worker_id: u64,
    active: Option<ActiveDirector>,
    pending_done: Option<JobDoneCell>,
    unexpected: bool,
) {
    // 1. Drop resident director & unregister runtime proxy handle strictly outside `slot` lock.
    if let Some(a) = active {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(a)));
    }

    // Drain any un-installed director owned by this worker before marking `director_resident = false`.
    let pending_dir = {
        let (lock, _) = &**slot;
        let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
        if s.worker_id == Some(worker_id) {
            s.pending_install.take()
        } else {
            None
        }
    };
    if let Some(p) = pending_dir {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(p)));
    }

    // 2. Clean up `slot` ONLY if this worker is still the registered worker.
    let (queued_task, old_pf) = {
        let (lock, cv) = &**slot;
        let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
        if s.worker_id != Some(worker_id) {
            (None, None)
        } else {
            s.worker_id = None;
            s.worker_busy = false;
            s.active_task_cancel = None;
            s.director_resident = false;
            s.unload_requested = false;
            let queued = s.pending_task.take();
            let old_pf = if unexpected {
                s.active_key = None;
                s.active_path = None;
                s.active_summary = None;
                let old_pf = s.bump_epoch_and_cancel_work();
                if !s.shutdown && !s.loading_active {
                    if s.mode == ProsodyMode::Off {
                        s.state = ProsodyState::Off;
                    } else {
                        s.state = ProsodyState::Error;
                        s.last_error = Some("prosody worker exited unexpectedly".into());
                    }
                } else {
                    s.settle_idle_state_if_drained();
                }
                old_pf
            } else {
                let pf = s.prefetch.take().map(|p| p.task_cancel);
                s.settle_idle_state_if_drained();
                pf
            };
            cv.notify_all();
            (queued, old_pf)
        }
    };

    if let Some(pf) = old_pf {
        pf.store(true, Ordering::Release);
    }
    if let Some(q) = queued_task {
        q.task_cancel.store(true, Ordering::Release);
        complete_job(&q.done, None);
    }

    // 3. Strictly LAST: wake the in-flight caller only after drop & slot cleanup are finished.
    if let Some(done) = pending_done {
        complete_job(&done, None);
    }
}

/// Fallback guard keyed by `worker_id` in case anything outside `catch_unwind` ever unwinds.
struct WorkerExitGuard {
    slot: Arc<(Mutex<ProsodySlot>, Condvar)>,
    worker_id: u64,
    active: Option<ActiveDirector>,
    pending_done: Option<JobDoneCell>,
    clean_exit: bool,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        if self.clean_exit {
            return;
        }
        let active = self.active.take();
        let pending_done = self.pending_done.take();
        teardown_worker_and_notify(&self.slot, self.worker_id, active, pending_done, true);
    }
}

/// Persistent worker loop that exclusively owns the resident [`ActiveDirector`].
fn prosody_worker_loop(slot: Arc<(Mutex<ProsodySlot>, Condvar)>, worker_id: u64) {
    let mut exit_guard = WorkerExitGuard {
        slot: Arc::clone(&slot),
        worker_id,
        active: None,
        pending_done: None,
        clean_exit: false,
    };

    loop {
        enum WorkerAction {
            DropActive(Vec<ActiveDirector>),
            Run(ClassifyTask),
            Exit,
        }

        let action = {
            let (lock, cv) = &*slot;
            let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if s.unload_requested || s.shutdown {
                    let mut to_drop = Vec::new();
                    if let Some(a) = exit_guard.active.take() {
                        to_drop.push(a);
                    }
                    if let Some(p) = s.pending_install.take() {
                        to_drop.push(p);
                    }
                    if !to_drop.is_empty() {
                        s.worker_busy = true;
                        break WorkerAction::DropActive(to_drop);
                    }
                    s.director_resident = false;
                    s.unload_requested = false;
                    s.worker_busy = false;
                    s.settle_idle_state_if_drained();
                    cv.notify_all();
                    if s.shutdown {
                        break WorkerAction::Exit;
                    }
                    continue;
                }

                if let Some(installed) = s.pending_install.take() {
                    debug_assert!(exit_guard.active.is_none());
                    exit_guard.active = Some(installed);
                }

                if let Some(task) = s.pending_task.take() {
                    s.active_task_cancel = Some(Arc::clone(&task.task_cancel));
                    s.worker_busy = true;
                    break WorkerAction::Run(task);
                }

                s = cv.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };

        match action {
            WorkerAction::DropActive(to_drop) => {
                // Drop strictly outside `slot` mutex so concurrent status/cancel calls never block.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(to_drop)));
                let (lock, cv) = &*slot;
                let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
                s.director_resident = false;
                s.unload_requested = false;
                s.worker_busy = false;
                s.settle_idle_state_if_drained();
                cv.notify_all();
            }
            WorkerAction::Run(task) => {
                exit_guard.pending_done = Some(Arc::clone(&task.done));
                let run_res = if task.task_cancel.load(Ordering::Acquire)
                    || task.epoch_cancel.load(Ordering::Acquire)
                    || task.stream_cancel.is_cancelled()
                {
                    Ok(None)
                } else if let Some(ref cur) = exit_guard.active {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        cur.director
                            .direct_sentence(
                                &task.raw_text,
                                task.intensity,
                                &task.stream_cancel,
                                &task.task_cancel,
                            )
                            .ok()
                            .flatten()
                    }))
                } else {
                    Ok(None)
                };

                match run_res {
                    Ok(res) => {
                        // 1. Clear busy state & notify slot waiters FIRST.
                        {
                            let (lock, cv) = &*slot;
                            let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
                            s.active_task_cancel = None;
                            s.worker_busy = false;
                            if !s.unload_requested && !s.shutdown {
                                s.settle_idle_state_if_drained();
                            }
                            cv.notify_all();
                        }
                        // 2. Wake the classify caller AFTER slot reflects idle.
                        if let Some(done) = exit_guard.pending_done.take() {
                            complete_job(&done, res);
                        }
                    }
                    Err(_) => {
                        // Deterministic panic teardown: drop director -> clean slot -> wake caller LAST.
                        let active = exit_guard.active.take();
                        let pending_done = exit_guard.pending_done.take();
                        exit_guard.clean_exit = true;
                        teardown_worker_and_notify(&slot, worker_id, active, pending_done, true);
                        break;
                    }
                }
            }
            WorkerAction::Exit => {
                let active = exit_guard.active.take();
                let pending_done = exit_guard.pending_done.take();
                exit_guard.clean_exit = true;
                teardown_worker_and_notify(&slot, worker_id, active, pending_done, false);
                break;
            }
        }
    }
}

pub struct ProsodyManager {
    slot: Arc<(Mutex<ProsodySlot>, Condvar)>,
    /// Serializes model loads so two loaders NEVER map two models simultaneously.
    load_mutex: Mutex<()>,
    /// Lazily spawned single persistent worker thread exclusively owning the resident director.
    worker: Mutex<Option<JoinHandle<()>>>,
    /// Monotonic ID counter assigned to each spawned worker thread.
    worker_seq: AtomicU64,
    /// Fast lock-free mirror of `slot.mode` so `ProsodyMode::Off` short-circuits in 1 atomic read.
    mode_fast: AtomicU8,
    rules_director: RulesOnlyDirector,
    stream_seq: AtomicU64,
}

impl Default for ProsodyManager {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ProsodyManager {
    fn drop(&mut self) {
        let old_pf = {
            let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
            let (_, old_pf) = s.bump_load_epoch_and_cancel_all();
            s.shutdown = true;
            if s.director_resident || s.pending_install.is_some() || s.worker_busy {
                s.unload_requested = true;
            }
            self.slot.1.notify_all();
            old_pf
        };
        if let Some(pf) = old_pf {
            pf.store(true, Ordering::Release);
        }
        if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

impl ProsodyManager {
    pub fn new() -> Self {
        Self {
            slot: Arc::new((Mutex::new(ProsodySlot::default()), Condvar::new())),
            load_mutex: Mutex::new(()),
            worker: Mutex::new(None),
            worker_seq: AtomicU64::new(1),
            mode_fast: AtomicU8::new(ProsodyMode::Off as u8),
            rules_director: RulesOnlyDirector::new(),
            stream_seq: AtomicU64::new(1),
        }
    }

    pub fn next_stream_id(&self) -> u64 {
        self.stream_seq.fetch_add(1, Ordering::Relaxed)
    }

    fn ensure_worker_started(&self) -> Result<(), TtsError> {
        let mut guard = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() {
            let alive = self
                .slot
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .worker_id
                .is_some();
            if alive {
                return Ok(());
            }
            if let Some(dead) = guard.take() {
                let _ = dead.join();
            }
        }
        let my_worker_id = self.worker_seq.fetch_add(1, Ordering::Relaxed);
        let slot_arc = Arc::clone(&self.slot);
        self.slot
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .worker_id = Some(my_worker_id);
        match std::thread::Builder::new()
            .name("prosody-sys1".into())
            .spawn(move || prosody_worker_loop(slot_arc, my_worker_id))
        {
            Ok(handle) => {
                *guard = Some(handle);
                Ok(())
            }
            Err(e) => {
                let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
                if s.worker_id == Some(my_worker_id) {
                    s.worker_id = None;
                }
                Err(TtsError::Internal(format!(
                    "failed to spawn prosody worker: {e}"
                )))
            }
        }
    }

    /// Wait up to `max_wait_ms` for the worker to drop any resident model and finish any in-flight
    /// loader. Does NOT fake state transitions if a slow worker is still running: `state` honestly
    /// stays `Unloading` until the worker completes draining.
    fn wait_drained_bounded(&self, max_wait_ms: u64) {
        let (lock, cv) = &*self.slot;
        let deadline = Instant::now() + Duration::from_millis(max_wait_ms);
        let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !s.is_drained() || s.loading_active {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (g, _) = cv
                .wait_timeout(s, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            s = g;
        }
        s.settle_idle_state_if_drained();
    }

    /// Update mode and intensity.
    /// - Any mode OR intensity change bumps `epoch` and cancels stale prefetch jobs.
    /// - Setting `ProsodyMode::Off` or `RulesOnly` instructs the worker to drop any loaded model
    ///   outside the lock and keeps state as `Unloading` until draining finishes.
    pub fn set_config(&self, mode: ProsodyMode, intensity: ProsodyIntensity) {
        let (old_prefetch_cancel, should_wait_drain) = {
            let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
            let mode_changed = s.mode != mode;
            let intensity_changed = s.intensity != intensity;
            if !mode_changed && !intensity_changed {
                return;
            }
            s.intensity = intensity;
            if !mode_changed {
                let old_pf = s.bump_epoch_and_cancel_work();
                self.slot.1.notify_all();
                (old_pf, false)
            } else {
                let (_, old_pf) = s.bump_load_epoch_and_cancel_all();
                s.mode = mode;
                self.mode_fast.store(mode as u8, Ordering::Release);
                if mode == ProsodyMode::Off || mode == ProsodyMode::RulesOnly {
                    s.active_key = None;
                    s.active_path = None;
                    s.active_summary = None;
                    s.last_error = None;
                    let needs_unload = s.director_resident
                        || s.pending_install.is_some()
                        || s.worker_busy
                        || s.unload_requested;
                    if needs_unload {
                        s.unload_requested = true;
                        s.state = ProsodyState::Unloading;
                    } else if s.loading_active {
                        s.state = ProsodyState::Unloading;
                    } else if mode == ProsodyMode::Off {
                        s.state = ProsodyState::Off;
                    } else {
                        s.state = ProsodyState::Ready;
                    }
                    self.slot.1.notify_all();
                    (old_pf, true)
                } else {
                    // AutoModel
                    if s.director_resident && !s.unload_requested {
                        s.state = ProsodyState::Ready;
                    } else if !s.is_drained() || s.loading_active {
                        s.state = ProsodyState::Unloading;
                    } else {
                        s.state = ProsodyState::Unloaded;
                    }
                    self.slot.1.notify_all();
                    (old_pf, false)
                }
            }
        };
        if let Some(pf) = old_prefetch_cancel {
            pf.store(true, Ordering::Release);
        }
        if should_wait_drain {
            self.wait_drained_bounded(500);
        }
    }

    /// Explicitly unload any resident model and wait for the worker to cancel & drain.
    pub fn unload(&self) {
        let old_pf = {
            let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
            let (_, old_pf) = s.bump_load_epoch_and_cancel_all();
            s.active_key = None;
            s.active_path = None;
            s.active_summary = None;
            s.last_error = None;
            let needs_unload = s.director_resident
                || s.pending_install.is_some()
                || s.worker_busy
                || s.unload_requested;
            if needs_unload || s.loading_active {
                if needs_unload {
                    s.unload_requested = true;
                }
                s.state = ProsodyState::Unloading;
            } else {
                s.state = match s.mode {
                    ProsodyMode::Off => ProsodyState::Off,
                    ProsodyMode::RulesOnly => ProsodyState::Ready,
                    ProsodyMode::AutoModel => ProsodyState::Unloaded,
                };
            }
            self.slot.1.notify_all();
            old_pf
        };
        if let Some(pf) = old_pf {
            pf.store(true, Ordering::Release);
        }
        self.wait_drained_bounded(500);
    }

    /// Load or atomically hot-swap a System 1 director using a custom loader closure.
    ///
    /// Strict guarantees:
    /// 1. Refuses to load when `mode != ProsodyMode::AutoModel`.
    /// 2. Immediately bumps `epoch` and cancels any prior in-flight load/worker before waiting on
    ///    `load_mutex` so rapid `A -> B -> C` switches abort `A` and `B` promptly.
    /// 3. Holds `load_mutex`, requests unload on the persistent worker, and waits WITHOUT timeout
    ///    bypass until the old director has been completely dropped by the worker so TWO models
    ///    NEVER coexist in RAM.
    /// 4. Drops the loaded director outside `slot` if superseded by a newer epoch before commit.
    pub fn load_with<F>(
        &self,
        path_label: Option<String>,
        loader: F,
    ) -> Result<ProsodyModelSummary, TtsError>
    where
        F: FnOnce(&AtomicBool) -> Result<Arc<dyn ProsodyDirector>, TtsError>,
    {
        let key = path_label.clone().map(ModelSourceKey::Path);
        self.load_with_key(key, path_label, loader)
    }

    pub(crate) fn load_with_key<F>(
        &self,
        source_key: Option<ModelSourceKey>,
        path_label: Option<String>,
        loader: F,
    ) -> Result<ProsodyModelSummary, TtsError>
    where
        F: FnOnce(&AtomicBool) -> Result<Arc<dyn ProsodyDirector>, TtsError>,
    {
        self.load_with_key_and_handle(source_key, path_label, |cancel| {
            Ok((loader(cancel)?, None))
        })
    }

    fn load_with_key_and_handle<F>(
        &self,
        source_key: Option<ModelSourceKey>,
        path_label: Option<String>,
        loader: F,
    ) -> Result<ProsodyModelSummary, TtsError>
    where
        F: FnOnce(
            &AtomicBool,
        ) -> Result<(Arc<dyn ProsodyDirector>, Option<ProsodyHandleGuard>), TtsError>,
    {
        // Phase 1: Validate mode, fast-path identity check, and cancel any in-flight loader/worker
        // BEFORE waiting on `load_mutex` so a newer switch interrupts an older slow load right away.
        let (my_load_epoch, load_cancel, old_pf) = {
            let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
            if s.mode != ProsodyMode::AutoModel {
                return Err(TtsError::InvalidArgument(
                    "cannot load prosody model when mode is not AutoModel".into(),
                ));
            }
            if source_key.is_some()
                && s.active_key == source_key
                && s.director_resident
                && !s.unload_requested
                && s.state == ProsodyState::Ready
                && !s.loading_active
            {
                if let Some(sum) = s.active_summary.clone() {
                    return Ok(sum);
                }
            }
            let (new_load_cancel, old_pf) = s.bump_load_epoch_and_cancel_all();
            let my_load_epoch = s.load_epoch;
            s.active_key = None;
            s.active_path = None;
            s.active_summary = None;
            s.last_error = None;
            let needs_unload = s.director_resident
                || s.pending_install.is_some()
                || s.worker_busy
                || s.unload_requested;
            if needs_unload {
                s.unload_requested = true;
                s.state = ProsodyState::Unloading;
            } else if s.loading_active {
                s.state = ProsodyState::Unloading;
            } else {
                s.state = ProsodyState::Loading;
            }
            self.slot.1.notify_all();
            (my_load_epoch, new_load_cancel, old_pf)
        };

        if let Some(pf) = old_pf {
            pf.store(true, Ordering::Release);
        }

        // Phase 2: Acquire serialized load lock so only ONE loader runs at any time.
        let _load_guard = self.load_mutex.lock().unwrap_or_else(|e| e.into_inner());

        // Phase 3: Wait WITHOUT timeout bypass until the persistent worker has finished any active
        // inference and dropped any previous director (guaranteed zero dual-residency).
        {
            let (lock, cv) = &*self.slot;
            let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !s.is_drained() {
                if s.load_epoch != my_load_epoch || s.mode != ProsodyMode::AutoModel {
                    return Err(TtsError::Cancelled);
                }
                s = cv.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            if s.load_epoch != my_load_epoch || s.mode != ProsodyMode::AutoModel {
                s.settle_idle_state_if_drained();
                return Err(TtsError::Cancelled);
            }
            s.loading_active = true;
            s.state = ProsodyState::Loading;
        }

        // Guard ensures `loading_active` is always cleared even on panic or early return.
        struct LoadingGuard {
            slot: Arc<(Mutex<ProsodySlot>, Condvar)>,
        }
        impl Drop for LoadingGuard {
            fn drop(&mut self) {
                let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
                s.loading_active = false;
                s.settle_idle_state_if_drained();
                self.slot.1.notify_all();
            }
        }
        let _loading_guard = LoadingGuard {
            slot: Arc::clone(&self.slot),
        };

        // Phase 4: Execute heavy disk/mmap/KV-build strictly OUTSIDE `slot` mutex.
        let loaded = loader(&load_cancel).and_then(|(new_dir, new_handle)| {
            if load_cancel.load(Ordering::Acquire) {
                drop(new_handle);
                drop(new_dir);
                return Err(TtsError::Cancelled);
            }
            match self.ensure_worker_started() {
                Ok(()) => Ok((new_dir, new_handle)),
                Err(err) => {
                    drop(new_handle);
                    drop(new_dir);
                    Err(err)
                }
            }
        });

        match loaded {
            Ok((new_dir, new_handle)) => {
                let summary = new_dir.summary().clone();
                let mut discard: Option<ActiveDirector> = None;
                let commit_ok = {
                    let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
                    if s.load_epoch != my_load_epoch || s.mode != ProsodyMode::AutoModel {
                        discard = Some(ActiveDirector {
                            director: new_dir,
                            handle: new_handle,
                        });
                        false
                    } else {
                        s.pending_install = Some(ActiveDirector {
                            director: new_dir,
                            handle: new_handle,
                        });
                        s.director_resident = true;
                        s.active_key = source_key;
                        s.active_path = path_label;
                        s.active_summary = Some(summary.clone());
                        s.last_error = None;
                        s.state = ProsodyState::Ready;
                        self.slot.1.notify_all();
                        true
                    }
                };
                // Drop stale director strictly OUTSIDE lock if superseded.
                drop(discard);
                if commit_ok {
                    Ok(summary)
                } else {
                    Err(TtsError::Cancelled)
                }
            }
            Err(err) => {
                let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
                if s.load_epoch == my_load_epoch {
                    if matches!(err, TtsError::Cancelled) {
                        s.state = match s.mode {
                            ProsodyMode::Off => ProsodyState::Off,
                            ProsodyMode::RulesOnly => ProsodyState::Ready,
                            ProsodyMode::AutoModel => ProsodyState::Unloaded,
                        };
                    } else {
                        s.state = ProsodyState::Error;
                        s.last_error = Some(err.to_string());
                    }
                }
                Err(err)
            }
        }
    }

    pub fn load_from_source(
        &self,
        source: ModelSource,
        path_label: Option<String>,
        device: DeviceProfile,
    ) -> Result<ProsodyModelSummary, TtsError> {
        let key = ModelSourceKey::from_regular_file_source(&source)?;
        self.load_with_key_and_handle(Some(key), path_label, move |cancel| {
            let dir = Arc::new(QttsProsodyDirector::open(&source, &device, cancel)?);
            let summary = dir.summary();
            let proxy = Arc::new(ProsodyRegistryProxy {
                model_id: summary.model_id.clone(),
                mmap_bytes: summary.file_size_bytes,
            });
            let handle = crate::runtime().register_protected(proxy)?;
            Ok((
                dir as Arc<dyn ProsodyDirector>,
                Some(ProsodyHandleGuard::new(handle)),
            ))
        })
    }

    pub fn status(&self) -> ProsodyStatusSnapshot {
        let s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
        ProsodyStatusSnapshot {
            mode: s.mode,
            intensity: s.intensity,
            state: s.state,
            epoch: s.epoch,
            active_path: s.active_path.clone(),
            model: s.active_summary.clone(),
            last_error: s.last_error.clone(),
            auto_hits: s.auto_hits,
            rules_hits: s.rules_hits,
            fallbacks: s.fallbacks,
            timeouts: s.timeouts,
        }
    }

    /// Lock-free check for whether prosody is currently enabled (`RulesOnly` or `AutoModel`).
    pub fn is_enabled(&self) -> bool {
        self.mode_fast.load(Ordering::Acquire) != ProsodyMode::Off as u8
    }

    fn record_outcome(&self, source: Option<ProsodyDecisionSource>, timed_out: bool) {
        let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
        if timed_out {
            s.timeouts += 1;
            s.fallbacks += 1;
            return;
        }
        match source {
            Some(ProsodyDecisionSource::AutoModel) => s.auto_hits += 1,
            Some(ProsodyDecisionSource::Rules) => s.rules_hits += 1,
            _ => s.fallbacks += 1,
        }
    }

    fn wait_for_job(
        done: &JobDoneCell,
        stream_cancel: &CancelToken,
        task_cancel: &AtomicBool,
        epoch_cancel: &AtomicBool,
        timeout_ms: u64,
    ) -> (Option<ProsodyDecision>, bool) {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
        let (lock, cv) = &**done;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if stream_cancel.is_cancelled() || epoch_cancel.load(Ordering::Acquire) {
                task_cancel.store(true, Ordering::Release);
                return (None, false);
            }
            let now = Instant::now();
            if now >= deadline {
                // Deadline expired BEFORE accepting result: cancel ONLY classifier job,
                // NEVER the TTS stream CancelToken!
                task_cancel.store(true, Ordering::Release);
                return (None, true);
            }
            if let Some(res) = guard.take() {
                if epoch_cancel.load(Ordering::Acquire) || stream_cancel.is_cancelled() {
                    return (None, false);
                }
                return (res, false);
            }
            // Wake every <= 15ms to observe external CancelToken / epoch_cancel promptly.
            let step = (deadline - now).min(Duration::from_millis(15));
            let (g, _) = cv
                .wait_timeout(guard, step)
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        }
    }
}

/// Lightweight `ProsodyResolver` handle passed into `VoicePipeline` (holds NO model `Arc`).
/// When `ProsodyMode::Off`, `resolve` and `prefetch` exit in 1 lock-free atomic read.
pub struct ServiceProsodyResolver {
    mgr: &'static ProsodyManager,
}

impl ServiceProsodyResolver {
    pub fn new(mgr: &'static ProsodyManager) -> Self {
        Self { mgr }
    }
}

impl ProsodyResolver for ServiceProsodyResolver {
    fn resolve(&self, req: &ProsodyRequest<'_>) -> Option<ProsodyDecision> {
        if req.cancel.is_cancelled() || !self.mgr.is_enabled() {
            return None;
        }

        enum ResolveAction {
            Off,
            Rules {
                epoch: u64,
                intensity: ProsodyIntensity,
                cancel_pf: Option<Arc<AtomicBool>>,
            },
            WaitJob {
                epoch: u64,
                epoch_cancel: Arc<AtomicBool>,
                task_cancel: Arc<AtomicBool>,
                done: JobDoneCell,
            },
            NoModel,
        }

        let action = {
            let mut s = self.mgr.slot.0.lock().unwrap_or_else(|e| e.into_inner());
            if s.mode == ProsodyMode::Off {
                ResolveAction::Off
            } else if s.mode == ProsodyMode::RulesOnly
                || (s.mode == ProsodyMode::AutoModel && req.thermal >= ThermalLevel::Moderate)
            {
                let cancel_pf = s.prefetch.take().map(|p| p.task_cancel);
                ResolveAction::Rules {
                    epoch: s.epoch,
                    intensity: s.intensity,
                    cancel_pf,
                }
            } else {
                // AutoModel path
                let matched = if let Some(pf) = s.prefetch.as_ref() {
                    if pf.stream_id == req.stream_id
                        && pf.sentence_index == req.sentence_index
                        && pf.epoch == s.epoch
                    {
                        s.prefetch.take()
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(job) = matched {
                    ResolveAction::WaitJob {
                        epoch: s.epoch,
                        epoch_cancel: Arc::clone(&s.epoch_cancel),
                        task_cancel: job.task_cancel,
                        done: job.done,
                    }
                } else if !s.director_resident
                    || s.unload_requested
                    || s.worker_busy
                    || s.pending_task.is_some()
                {
                    // Single-task admission control: do not stack concurrent classifier jobs.
                    ResolveAction::NoModel
                } else {
                    let task_cancel = Arc::new(AtomicBool::new(false));
                    let epoch_cancel = Arc::clone(&s.epoch_cancel);
                    let done = Arc::new((Mutex::new(None), Condvar::new()));
                    s.pending_task = Some(ClassifyTask {
                        raw_text: req.raw_text.to_owned(),
                        intensity: s.intensity,
                        stream_cancel: req.cancel.clone(),
                        task_cancel: Arc::clone(&task_cancel),
                        epoch_cancel: Arc::clone(&epoch_cancel),
                        done: Arc::clone(&done),
                    });
                    self.mgr.slot.1.notify_all();
                    ResolveAction::WaitJob {
                        epoch: s.epoch,
                        epoch_cancel,
                        task_cancel,
                        done,
                    }
                }
            }
        };

        match action {
            ResolveAction::Off => None,
            ResolveAction::NoModel => {
                self.mgr.record_outcome(None, false);
                None
            }
            ResolveAction::Rules {
                epoch,
                intensity,
                cancel_pf,
            } => {
                if let Some(pf) = cancel_pf {
                    pf.store(true, Ordering::Release);
                }
                let dummy_cancel = AtomicBool::new(false);
                let res = self
                    .mgr
                    .rules_director
                    .direct_sentence(req.raw_text, intensity, req.cancel, &dummy_cancel)
                    .ok()
                    .flatten();
                let epoch_ok =
                    self.mgr.slot.0.lock().unwrap_or_else(|e| e.into_inner()).epoch == epoch;
                let final_res = if epoch_ok { res } else { None };
                self.mgr
                    .record_outcome(final_res.as_ref().map(|d| d.source), false);
                final_res
            }
            ResolveAction::WaitJob {
                epoch,
                epoch_cancel,
                task_cancel,
                done,
            } => {
                let (res, timed_out) = ProsodyManager::wait_for_job(
                    &done,
                    req.cancel,
                    &task_cancel,
                    &epoch_cancel,
                    req.timeout_ms,
                );
                let epoch_ok =
                    self.mgr.slot.0.lock().unwrap_or_else(|e| e.into_inner()).epoch == epoch;
                let final_res = if epoch_ok { res } else { None };
                self.mgr
                    .record_outcome(final_res.as_ref().map(|d| d.source), timed_out);
                final_res
            }
        }
    }

    fn prefetch(&self, req: &ProsodyRequest<'_>) {
        if req.cancel.is_cancelled()
            || req.thermal >= ThermalLevel::Moderate
            || !self.mgr.is_enabled()
        {
            return;
        }
        let old_pf = {
            let mut s = self.mgr.slot.0.lock().unwrap_or_else(|e| e.into_inner());
            if s.mode != ProsodyMode::AutoModel
                || !s.director_resident
                || s.unload_requested
                || s.worker_busy
                || s.pending_task.is_some()
            {
                return;
            }
            let old = s.prefetch.take().map(|p| p.task_cancel);
            let task_cancel = Arc::new(AtomicBool::new(false));
            let epoch_cancel = Arc::clone(&s.epoch_cancel);
            let done = Arc::new((Mutex::new(None), Condvar::new()));
            s.pending_task = Some(ClassifyTask {
                raw_text: req.raw_text.to_owned(),
                intensity: s.intensity,
                stream_cancel: req.cancel.clone(),
                task_cancel: Arc::clone(&task_cancel),
                epoch_cancel,
                done: Arc::clone(&done),
            });
            s.prefetch = Some(PendingPrefetch {
                stream_id: req.stream_id,
                sentence_index: req.sentence_index,
                epoch: s.epoch,
                task_cancel,
                done,
            });
            self.mgr.slot.1.notify_all();
            old
        };
        if let Some(old_c) = old_pf {
            old_c.store(true, Ordering::Release);
        }
    }
}

static GLOBAL_PROSODY: OnceLock<ProsodyManager> = OnceLock::new();

pub fn global_prosody() -> &'static ProsodyManager {
    GLOBAL_PROSODY.get_or_init(ProsodyManager::new)
}

/// Returns the lightweight zero-model `ServiceProsodyResolver` handle for `FollowSettings` streams.
/// When prosody is `Off`, calls exit in 1 lock-free atomic check; if toggled ON mid-stream, the
/// next sentence automatically picks up the updated setting.
pub fn service_resolver() -> Arc<dyn ProsodyResolver> {
    Arc::new(ServiceProsodyResolver::new(global_prosody()))
}

pub fn inspect_model_file(path: &Path) -> Result<ProsodyModelSummary, TtsError> {
    inspect_prosody_qtts(path)
}

pub fn validate_model_file_streaming(
    path: &Path,
) -> Result<(ProsodyModelSummary, [u8; 16]), TtsError> {
    validate_prosody_qtts_streaming(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Barrier;

    struct FakeDirector {
        summary: ProsodyModelSummary,
        delay_ms: u64,
        control: Option<String>,
        dropped: Arc<AtomicUsize>,
        entered: Option<Arc<Barrier>>,
        release: Option<Arc<AtomicBool>>,
    }

    impl Drop for FakeDirector {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl ProsodyDirector for FakeDirector {
        fn summary(&self) -> &ProsodyModelSummary {
            &self.summary
        }

        fn direct_sentence(
            &self,
            _raw: &str,
            _intensity: ProsodyIntensity,
            stream_cancel: &CancelToken,
            task_cancel: &AtomicBool,
        ) -> Result<Option<ProsodyDecision>, TtsError> {
            if let Some(ref b) = self.entered {
                b.wait();
            }
            if let Some(ref rel) = self.release {
                while !rel.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(2));
                }
                return Ok(None);
            }
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(self.delay_ms) {
                if stream_cancel.is_cancelled() || task_cancel.load(Ordering::Acquire) {
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(Some(ProsodyDecision {
                control_prompt: self.control.clone(),
                pause_after_ms: 260,
                gain_db: 0.0,
                source: ProsodyDecisionSource::AutoModel,
            }))
        }
    }

    fn fake_summary(id: &str) -> ProsodyModelSummary {
        ProsodyModelSummary {
            model_id: id.into(),
            display_name: id.into(),
            backbone: "qwen3".into(),
            quant: "q8_0_g32".into(),
            schema_version: 1,
            file_size_bytes: 1024,
            label_count: 6,
        }
    }

    #[test]
    fn refuses_load_when_mode_is_off_or_rules_only() {
        let mgr = ProsodyManager::new();
        assert!(mgr
            .load_with(Some("a.qtts".into()), |_| {
                unreachable!("loader must not run in Off")
            })
            .is_err());

        mgr.set_config(ProsodyMode::RulesOnly, ProsodyIntensity::Standard);
        assert!(mgr
            .load_with(Some("a.qtts".into()), |_| {
                unreachable!("loader must not run in RulesOnly")
            })
            .is_err());
    }

    #[test]
    fn slow_load_cannot_resurrect_after_off() {
        let mgr = Arc::new(ProsodyManager::new());
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);
        let dropped = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(AtomicBool::new(false));

        let mgr_bg = Arc::clone(&mgr);
        let dropped_bg = Arc::clone(&dropped);
        let entered_bg = Arc::clone(&entered);
        let h = std::thread::spawn(move || {
            mgr_bg.load_with(Some("slow.qtts".into()), move |cancel| {
                entered_bg.store(true, Ordering::Release);
                while !cancel.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Ok(Arc::new(FakeDirector {
                    summary: fake_summary("slow"),
                    delay_ms: 5,
                    control: Some("愤怒".into()),
                    dropped: dropped_bg,
                    entered: None,
                    release: None,
                }) as Arc<dyn ProsodyDirector>)
            })
        });

        while !entered.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(2));
        }
        mgr.set_config(ProsodyMode::Off, ProsodyIntensity::Standard);
        let res = h.join().unwrap();
        assert!(matches!(res, Err(TtsError::Cancelled)));
        assert_eq!(mgr.status().state, ProsodyState::Off);
        assert!(mgr.status().model.is_none());
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn hot_swap_waits_strictly_past_250ms_for_slow_worker_before_loading_new() {
        let mgr: &'static ProsodyManager = Box::leak(Box::new(ProsodyManager::new()));
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);
        let dropped_a = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Barrier::new(2));
        let release_worker = Arc::new(AtomicBool::new(false));

        mgr.load_with(Some("a.qtts".into()), {
            let dropped_a = Arc::clone(&dropped_a);
            let entered = Arc::clone(&entered);
            let release_worker = Arc::clone(&release_worker);
            move |_| {
                Ok(Arc::new(FakeDirector {
                    summary: fake_summary("A"),
                    delay_ms: 0,
                    control: Some("温柔".into()),
                    dropped: dropped_a,
                    entered: Some(entered),
                    release: Some(release_worker),
                }))
            }
        })
        .unwrap();

        // Start a prefetch job on A that holds the worker until `release_worker` flips true (>300ms)
        let resolver = ServiceProsodyResolver::new(mgr);
        let stream_cancel = CancelToken::new();
        let pf_req = ProsodyRequest {
            raw_text: "慢句",
            spoken_text: "慢句",
            stream_id: 7,
            sentence_index: 1,
            thermal: ThermalLevel::None,
            cancel: &stream_cancel,
            timeout_ms: 50,
        };
        resolver.prefetch(&pf_req);
        entered.wait(); // Worker is definitely running inside A now

        // Start hot-swap A -> B in background; it MUST NOT run loader B while worker still holds A!
        let loader_b_started = Arc::new(AtomicBool::new(false));
        let da_check = Arc::clone(&dropped_a);
        let lb_flag = Arc::clone(&loader_b_started);
        let swap_thread = std::thread::spawn(move || {
            mgr.load_with(Some("b.qtts".into()), move |_| {
                lb_flag.store(true, Ordering::SeqCst);
                assert_eq!(
                    da_check.load(Ordering::SeqCst),
                    1,
                    "A must be fully dropped before B loader starts (no timeout bypass!)"
                );
                Ok(Arc::new(FakeDirector {
                    summary: fake_summary("B"),
                    delay_ms: 2,
                    control: Some("开心".into()),
                    dropped: Arc::new(AtomicUsize::new(0)),
                    entered: None,
                    release: None,
                }))
            })
        });

        // Wait 320ms (> old 250ms timeout) and verify B has STILL NOT started while A is busy!
        std::thread::sleep(Duration::from_millis(320));
        assert!(
            !loader_b_started.load(Ordering::SeqCst),
            "loader B must wait strictly for A's worker to drop"
        );
        assert_eq!(mgr.status().state, ProsodyState::Unloading);

        // Now release A's worker -> A drops -> B loads cleanly!
        release_worker.store(true, Ordering::Release);
        swap_thread.join().unwrap().unwrap();
        assert!(loader_b_started.load(Ordering::SeqCst));
        assert_eq!(mgr.status().model.unwrap().model_id, "B");
    }

    #[test]
    fn concurrent_a_b_a_loads_never_coexist_in_memory() {
        let mgr = Arc::new(ProsodyManager::new());
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);
        let live_models = Arc::new(AtomicUsize::new(0));
        let peak_models = Arc::new(AtomicUsize::new(0));

        struct CountingDirector {
            summary: ProsodyModelSummary,
            live: Arc<AtomicUsize>,
        }
        impl Drop for CountingDirector {
            fn drop(&mut self) {
                self.live.fetch_sub(1, Ordering::SeqCst);
            }
        }
        impl ProsodyDirector for CountingDirector {
            fn summary(&self) -> &ProsodyModelSummary {
                &self.summary
            }
            fn direct_sentence(
                &self,
                _raw: &str,
                _intensity: ProsodyIntensity,
                _sc: &CancelToken,
                _tc: &AtomicBool,
            ) -> Result<Option<ProsodyDecision>, TtsError> {
                Ok(None)
            }
        }

        let mut handles = Vec::new();
        for (idx, name) in ["A", "B", "A2"].iter().enumerate() {
            let mgr_c = Arc::clone(&mgr);
            let live_c = Arc::clone(&live_models);
            let peak_c = Arc::clone(&peak_models);
            let id = (*name).to_string();
            handles.push(std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis((idx as u64) * 5));
                let _ = mgr_c.load_with(Some(format!("{id}.qtts")), move |_cancel| {
                    let cur = live_c.fetch_add(1, Ordering::SeqCst) + 1;
                    peak_c.fetch_max(cur, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(20));
                    Ok(Arc::new(CountingDirector {
                        summary: fake_summary(&id),
                        live: live_c,
                    }) as Arc<dyn ProsodyDirector>)
                });
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(
            peak_models.load(Ordering::SeqCst),
            1,
            "peak concurrent models must never exceed 1"
        );
        mgr.unload();
        assert_eq!(live_models.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn intensity_change_invalidates_prefetch_and_timeout_does_not_cancel_stream() {
        let mgr: &'static ProsodyManager = Box::leak(Box::new(ProsodyManager::new()));
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);
        let dropped_a = Arc::new(AtomicUsize::new(0));

        mgr.load_with(Some("a.qtts".into()), {
            let dropped_a = Arc::clone(&dropped_a);
            move |_| {
                Ok(Arc::new(FakeDirector {
                    summary: fake_summary("A"),
                    delay_ms: 120,
                    control: Some("温柔".into()),
                    dropped: dropped_a,
                    entered: None,
                    release: None,
                }))
            }
        })
        .unwrap();

        let resolver = ServiceProsodyResolver::new(mgr);
        let stream_cancel = CancelToken::new();
        let req = ProsodyRequest {
            raw_text: "测试",
            spoken_text: "测试",
            stream_id: 1,
            sentence_index: 0,
            thermal: ThermalLevel::None,
            cancel: &stream_cancel,
            timeout_ms: 20,
        };
        assert!(resolver.resolve(&req).is_none());
        assert!(!stream_cancel.is_cancelled());
        assert_eq!(mgr.status().timeouts, 1);

        let ep0 = mgr.status().epoch;
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Dramatic);
        assert!(mgr.status().epoch > ep0, "intensity change must bump epoch");

        mgr.unload();
        assert_eq!(dropped_a.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn retiring_director_drop_blocks_concurrent_load_c_and_off_settlement() {
        let mgr = Arc::new(ProsodyManager::new());
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);

        struct BlockingDropDirector {
            summary: ProsodyModelSummary,
            drop_entered: Arc<Barrier>,
            drop_release: Arc<Barrier>,
            drop_finished: Arc<AtomicBool>,
        }
        impl Drop for BlockingDropDirector {
            fn drop(&mut self) {
                self.drop_entered.wait();
                self.drop_release.wait();
                self.drop_finished.store(true, Ordering::SeqCst);
            }
        }
        impl ProsodyDirector for BlockingDropDirector {
            fn summary(&self) -> &ProsodyModelSummary {
                &self.summary
            }
            fn direct_sentence(
                &self,
                _raw: &str,
                _intensity: ProsodyIntensity,
                _sc: &CancelToken,
                _tc: &AtomicBool,
            ) -> Result<Option<ProsodyDecision>, TtsError> {
                Ok(None)
            }
        }

        let drop_entered = Arc::new(Barrier::new(2));
        let drop_release = Arc::new(Barrier::new(2));
        let drop_finished = Arc::new(AtomicBool::new(false));

        // Load A so slot is Ready with 0 active inference jobs.
        mgr.load_with(Some("a.qtts".into()), {
            let de = Arc::clone(&drop_entered);
            let dr = Arc::clone(&drop_release);
            let df = Arc::clone(&drop_finished);
            move |_| {
                Ok(Arc::new(BlockingDropDirector {
                    summary: fake_summary("A"),
                    drop_entered: de,
                    drop_release: dr,
                    drop_finished: df,
                }) as Arc<dyn ProsodyDirector>)
            }
        })
        .unwrap();

        // Thread 1 starts switching A -> B: worker drops A and blocks inside A::drop.
        let mgr_b = Arc::clone(&mgr);
        let t_b = std::thread::spawn(move || {
            let _ = mgr_b.load_with(Some("b.qtts".into()), |_| {
                Ok(Arc::new(FakeDirector {
                    summary: fake_summary("B"),
                    delay_ms: 1,
                    control: None,
                    dropped: Arc::new(AtomicUsize::new(0)),
                    entered: None,
                    release: None,
                }) as Arc<dyn ProsodyDirector>)
            });
        });

        // Wait until A is definitely blocked mid-Drop.
        drop_entered.wait();

        // Thread 2 concurrently attempts to load C: MUST NOT start loader C while A is still dropping!
        let c_loader_started = Arc::new(AtomicBool::new(false));
        let df_check = Arc::clone(&drop_finished);
        let c_flag = Arc::clone(&c_loader_started);
        let mgr_c = Arc::clone(&mgr);
        let t_c = std::thread::spawn(move || {
            let _ = mgr_c.load_with(Some("c.qtts".into()), move |_| {
                c_flag.store(true, Ordering::SeqCst);
                assert!(
                    df_check.load(Ordering::SeqCst),
                    "loader C must NEVER run before retiring A finishes Drop!"
                );
                Ok(Arc::new(FakeDirector {
                    summary: fake_summary("C"),
                    delay_ms: 1,
                    control: None,
                    dropped: Arc::new(AtomicUsize::new(0)),
                    entered: None,
                    release: None,
                }) as Arc<dyn ProsodyDirector>)
            });
        });

        std::thread::sleep(Duration::from_millis(60));
        assert!(
            !c_loader_started.load(Ordering::SeqCst),
            "loader C must wait for retiring A drop barrier"
        );

        // Thread 3 calls OFF while A is still mid-Drop: state MUST remain Unloading (NOT Off!).
        let mgr_off = Arc::clone(&mgr);
        let t_off = std::thread::spawn(move || {
            mgr_off.set_config(ProsodyMode::Off, ProsodyIntensity::Standard);
        });
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(
            mgr.status().state,
            ProsodyState::Unloading,
            "OFF must stay Unloading until retiring A finishes Drop"
        );

        // Release A::drop -> all threads complete cleanly and final state settles to Off.
        drop_release.wait();
        t_b.join().unwrap();
        t_c.join().unwrap();
        t_off.join().unwrap();
        assert!(drop_finished.load(Ordering::SeqCst));
        assert_eq!(mgr.status().state, ProsodyState::Off);
    }

    #[test]
    fn prosody_manager_uses_protected_proxy_handles_and_cleans_up_on_drop() {
        let _serial = crate::TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mgr = ProsodyManager::new();
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);
        let dropped_a = Arc::new(AtomicUsize::new(0));
        let dropped_b = Arc::new(AtomicUsize::new(0));

        let mut ha_cell = None;
        mgr.load_with_key_and_handle(
            Some(ModelSourceKey::Path("p4_a".into())),
            Some("p4_a".into()),
            |_| {
                let tok = crate::runtime()
                    .register_protected(Arc::new(ProsodyRegistryProxy {
                        model_id: "p4_prosody_a".into(),
                        mmap_bytes: 128,
                    }))
                    .unwrap();
                ha_cell = Some(tok.handle());
                Ok((
                    Arc::new(FakeDirector {
                        summary: ProsodyModelSummary {
                            model_id: "p4_prosody_a".into(),
                            display_name: "A".into(),
                            backbone: "qwen3".into(),
                            quant: "q8_0_g32".into(),
                            schema_version: 1,
                            file_size_bytes: 128,
                            label_count: 6,
                        },
                        delay_ms: 0,
                        control: None,
                        dropped: Arc::clone(&dropped_a),
                        entered: None,
                        release: None,
                    }) as Arc<dyn ProsodyDirector>,
                    Some(ProsodyHandleGuard::new(tok)),
                ))
            },
        )
        .unwrap();
        let ha = ha_cell.unwrap();
        assert!(crate::runtime().get_model(ha).is_ok());
        assert!(crate::runtime()
            .get_typed::<QttsProsodyDirector>(ha)
            .is_err());
        assert!(matches!(
            crate::runtime().unload(ha),
            Err(TtsError::InvalidArgument(_))
        ));

        // Hot-swap to B must unload A's proxy handle from EngineRuntime.
        let mut hb_cell = None;
        mgr.load_with_key_and_handle(
            Some(ModelSourceKey::Path("p4_b".into())),
            Some("p4_b".into()),
            |_| {
                let tok = crate::runtime()
                    .register_protected(Arc::new(ProsodyRegistryProxy {
                        model_id: "p4_prosody_b".into(),
                        mmap_bytes: 256,
                    }))
                    .unwrap();
                hb_cell = Some(tok.handle());
                Ok((
                    Arc::new(FakeDirector {
                        summary: ProsodyModelSummary {
                            model_id: "p4_prosody_b".into(),
                            display_name: "B".into(),
                            backbone: "qwen3".into(),
                            quant: "q8_0_g32".into(),
                            schema_version: 1,
                            file_size_bytes: 256,
                            label_count: 6,
                        },
                        delay_ms: 0,
                        control: None,
                        dropped: Arc::clone(&dropped_b),
                        entered: None,
                        release: None,
                    }) as Arc<dyn ProsodyDirector>,
                    Some(ProsodyHandleGuard::new(tok)),
                ))
            },
        )
        .unwrap();
        let hb = hb_cell.unwrap();
        assert!(crate::runtime().get_model(ha).is_err());
        assert_eq!(dropped_a.load(Ordering::SeqCst), 1);
        assert!(crate::runtime().get_model(hb).is_ok());

        // Dropping the local ProsodyManager directly must join the worker and unregister B's proxy handle.
        drop(mgr);
        assert!(crate::runtime().get_model(hb).is_err());
        assert_eq!(dropped_b.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn prosody_proxy_cleanup_succeeds_during_exclusive_npu_transition() {
        struct BlockingExclusiveModel {
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
            residency: AtomicU8,
        }
        impl LoadedModel for BlockingExclusiveModel {
            fn model_id(&self) -> &str {
                "prosody_test_blocking_ex"
            }
            fn arch(&self) -> &str {
                "npu"
            }
            fn npu_policy(&self) -> NpuPolicy {
                NpuPolicy::ExclusiveNpu
            }
            fn residency(&self) -> ResidencyState {
                match self.residency.load(Ordering::Acquire) {
                    0 => ResidencyState::Active,
                    1 => ResidencyState::Parked,
                    _ => ResidencyState::Unloaded,
                }
            }
            fn memory_footprint(&self) -> MemoryFootprint {
                MemoryFootprint::default()
            }
            fn park_npu(&self) -> Result<(), TtsError> {
                self.entered.wait();
                self.release.wait();
                self.residency
                    .store(ResidencyState::Parked as u8, Ordering::Release);
                Ok(())
            }
            fn activate_npu(&self) -> Result<(), TtsError> {
                self.residency
                    .store(ResidencyState::Active as u8, Ordering::Release);
                Ok(())
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn into_any_arc(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync> {
                self
            }
        }

        let _serial = crate::TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let ex_handle = crate::runtime()
            .register_loaded(Arc::new(BlockingExclusiveModel {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
                residency: AtomicU8::new(ResidencyState::Active as u8),
            }))
            .unwrap();
        let proxy_tok = crate::runtime()
            .register_protected(Arc::new(ProsodyRegistryProxy {
                model_id: "p4_prosody_concurrent".into(),
                mmap_bytes: 64,
            }))
            .unwrap();
        let proxy_handle = proxy_tok.handle();
        let guard = ProsodyHandleGuard::new(proxy_tok);

        let park_thread = std::thread::spawn(move || crate::runtime().park(ex_handle));
        entered.wait(); // Exclusive NPU TransitionGuard is actively held.

        // Dropping ProsodyHandleGuard MUST succeed immediately without waiting on TransitionGuard.
        drop(guard);
        assert!(crate::runtime().get_model(proxy_handle).is_err());

        release.wait();
        park_thread.join().unwrap().unwrap();
        crate::runtime().unload(ex_handle).unwrap();
    }

    #[test]
    fn single_worker_thread_reused_across_classifications_and_unload_cancels_inflight() {
        struct RecordingDirector {
            summary: ProsodyModelSummary,
            thread_ids: Arc<Mutex<Vec<std::thread::ThreadId>>>,
            dropped: Arc<AtomicUsize>,
            entered: Option<Arc<Barrier>>,
            saw_cancel: Arc<AtomicBool>,
            block_until_cancel: bool,
        }
        impl Drop for RecordingDirector {
            fn drop(&mut self) {
                self.dropped.fetch_add(1, Ordering::SeqCst);
            }
        }
        impl ProsodyDirector for RecordingDirector {
            fn summary(&self) -> &ProsodyModelSummary {
                &self.summary
            }
            fn direct_sentence(
                &self,
                _raw: &str,
                _intensity: ProsodyIntensity,
                stream_cancel: &CancelToken,
                task_cancel: &AtomicBool,
            ) -> Result<Option<ProsodyDecision>, TtsError> {
                assert_eq!(std::thread::current().name(), Some("prosody-sys1"));
                self.thread_ids
                    .lock()
                    .unwrap()
                    .push(std::thread::current().id());
                if let Some(ref b) = self.entered {
                    b.wait();
                }
                if self.block_until_cancel {
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while Instant::now() < deadline {
                        if task_cancel.load(Ordering::Acquire) || stream_cancel.is_cancelled() {
                            self.saw_cancel.store(true, Ordering::Release);
                            return Ok(None);
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    return Ok(None);
                }
                Ok(Some(ProsodyDecision {
                    control_prompt: Some("沉稳".into()),
                    pause_after_ms: 200,
                    gain_db: 0.0,
                    source: ProsodyDecisionSource::AutoModel,
                }))
            }
        }

        let mgr: &'static ProsodyManager = Box::leak(Box::new(ProsodyManager::new()));
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);
        let thread_ids = Arc::new(Mutex::new(Vec::new()));
        let dropped_a = Arc::new(AtomicUsize::new(0));
        let saw_cancel = Arc::new(AtomicBool::new(false));

        mgr.load_with(Some("reuse_a.qtts".into()), {
            let tids = Arc::clone(&thread_ids);
            let dropped = Arc::clone(&dropped_a);
            let sc = Arc::clone(&saw_cancel);
            move |_| {
                Ok(Arc::new(RecordingDirector {
                    summary: fake_summary("reuse_A"),
                    thread_ids: tids,
                    dropped,
                    entered: None,
                    saw_cancel: sc,
                    block_until_cancel: false,
                }))
            }
        })
        .unwrap();

        let resolver = ServiceProsodyResolver::new(mgr);
        let stream_cancel = CancelToken::new();
        for idx in 0..4 {
            let req = ProsodyRequest {
                raw_text: "句子",
                spoken_text: "句子",
                stream_id: 1,
                sentence_index: idx,
                thermal: ThermalLevel::None,
                cancel: &stream_cancel,
                timeout_ms: 500,
            };
            let decision = resolver.resolve(&req).expect("expected AutoModel decision");
            assert_eq!(decision.source, ProsodyDecisionSource::AutoModel);
        }
        {
            let tids = thread_ids.lock().unwrap();
            assert_eq!(tids.len(), 4);
            assert!(
                tids.iter().all(|&id| id == tids[0]),
                "all sequential classifications must reuse the single worker thread: {tids:?}"
            );
        }

        // Now load a second director that blocks until cancelled and unload mid-flight.
        let entered = Arc::new(Barrier::new(2));
        let dropped_b = Arc::new(AtomicUsize::new(0));
        let saw_cancel_b = Arc::new(AtomicBool::new(false));
        mgr.load_with(Some("reuse_b.qtts".into()), {
            let tids = Arc::clone(&thread_ids);
            let dropped = Arc::clone(&dropped_b);
            let entered = Arc::clone(&entered);
            let sc = Arc::clone(&saw_cancel_b);
            move |_| {
                Ok(Arc::new(RecordingDirector {
                    summary: fake_summary("reuse_B"),
                    thread_ids: tids,
                    dropped,
                    entered: Some(entered),
                    saw_cancel: sc,
                    block_until_cancel: true,
                }))
            }
        })
        .unwrap();
        assert_eq!(dropped_a.load(Ordering::SeqCst), 1);

        let pf_req = ProsodyRequest {
            raw_text: "阻塞句",
            spoken_text: "阻塞句",
            stream_id: 2,
            sentence_index: 0,
            thermal: ThermalLevel::None,
            cancel: &stream_cancel,
            timeout_ms: 500,
        };
        resolver.prefetch(&pf_req);
        entered.wait();

        let t0 = Instant::now();
        mgr.unload();
        assert!(t0.elapsed() < Duration::from_millis(500), "unload must cancel in-flight job promptly");
        assert!(!stream_cancel.is_cancelled(), "unload must never cancel the TTS stream token");
        assert!(saw_cancel_b.load(Ordering::Acquire), "in-flight job must observe cancellation");
        assert_eq!(dropped_b.load(Ordering::SeqCst), 1);
        assert_eq!(mgr.status().state, ProsodyState::Unloaded);

        let tids = thread_ids.lock().unwrap();
        assert_eq!(tids.len(), 5);
        assert!(
            tids.iter().all(|&id| id == tids[0]),
            "worker thread must stay identical across hot-swap: {tids:?}"
        );
    }

    #[test]
    fn worker_panic_wakes_caller_promptly_and_recovers_on_unload_and_reload() {
        struct PanickingDirector {
            summary: ProsodyModelSummary,
            dropped: Arc<AtomicUsize>,
        }
        impl Drop for PanickingDirector {
            fn drop(&mut self) {
                self.dropped.fetch_add(1, Ordering::SeqCst);
            }
        }
        impl ProsodyDirector for PanickingDirector {
            fn summary(&self) -> &ProsodyModelSummary {
                &self.summary
            }
            fn direct_sentence(
                &self,
                _raw: &str,
                _intensity: ProsodyIntensity,
                _stream_cancel: &CancelToken,
                _task_cancel: &AtomicBool,
            ) -> Result<Option<ProsodyDecision>, TtsError> {
                panic!("simulated director panic");
            }
        }

        let mgr: &'static ProsodyManager = Box::leak(Box::new(ProsodyManager::new()));
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);
        let dropped_panic = Arc::new(AtomicUsize::new(0));
        mgr.load_with(Some("panic.qtts".into()), {
            let dropped = Arc::clone(&dropped_panic);
            move |_| {
                Ok(Arc::new(PanickingDirector {
                    summary: fake_summary("panic_model"),
                    dropped,
                }))
            }
        })
        .unwrap();

        let resolver = ServiceProsodyResolver::new(mgr);
        let stream_cancel = CancelToken::new();
        let req = ProsodyRequest {
            raw_text: "触发崩溃",
            spoken_text: "触发崩溃",
            stream_id: 1,
            sentence_index: 0,
            thermal: ThermalLevel::None,
            cancel: &stream_cancel,
            timeout_ms: 5_000,
        };
        let t0 = Instant::now();
        assert!(resolver.resolve(&req).is_none());
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "panicking worker must wake caller immediately instead of timing out"
        );
        // Director drop and slot cleanup are guaranteed complete BEFORE caller wakes.
        assert_eq!(dropped_panic.load(Ordering::SeqCst), 1);
        assert_eq!(mgr.status().state, ProsodyState::Error);
        assert!(mgr.status().model.is_none());
        assert!(mgr.status().last_error.is_some());

        // Subsequent unload must return cleanly without hanging.
        mgr.unload();
        assert_eq!(mgr.status().state, ProsodyState::Unloaded);

        // Subsequent load spawns a fresh worker thread and serves classifications cleanly.
        let dropped_ok = Arc::new(AtomicUsize::new(0));
        mgr.load_with(Some("recovered.qtts".into()), {
            let dropped = Arc::clone(&dropped_ok);
            move |_| {
                Ok(Arc::new(FakeDirector {
                    summary: fake_summary("recovered"),
                    delay_ms: 1,
                    control: Some("平稳".into()),
                    dropped,
                    entered: None,
                    release: None,
                }))
            }
        })
        .unwrap();
        let recovered = resolver
            .resolve(&ProsodyRequest {
                raw_text: "恢复句",
                spoken_text: "恢复句",
                stream_id: 2,
                sentence_index: 0,
                thermal: ThermalLevel::None,
                cancel: &stream_cancel,
                timeout_ms: 500,
            })
            .expect("fresh worker after panic must resolve cleanly");
        assert_eq!(recovered.source, ProsodyDecisionSource::AutoModel);
        mgr.unload();
        assert_eq!(dropped_ok.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn intensity_change_during_loading_does_not_abort_or_wedge_loading_state() {
        let mgr = Arc::new(ProsodyManager::new());
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);
        let load_entered = Arc::new(Barrier::new(2));
        let load_release = Arc::new(Barrier::new(2));
        let dropped = Arc::new(AtomicUsize::new(0));

        let mgr_bg = Arc::clone(&mgr);
        let le = Arc::clone(&load_entered);
        let lr = Arc::clone(&load_release);
        let dr = Arc::clone(&dropped);
        let loader_thread = std::thread::spawn(move || {
            mgr_bg.load_with(Some("loading_int.qtts".into()), move |cancel| {
                le.wait();
                lr.wait();
                assert!(
                    !cancel.load(Ordering::Acquire),
                    "intensity-only change must not cancel active model load"
                );
                Ok(Arc::new(FakeDirector {
                    summary: fake_summary("loaded_after_intensity"),
                    delay_ms: 1,
                    control: None,
                    dropped: dr,
                    entered: None,
                    release: None,
                }) as Arc<dyn ProsodyDirector>)
            })
        });

        load_entered.wait();
        assert_eq!(mgr.status().state, ProsodyState::Loading);
        let ep_before = mgr.status().epoch;
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Dramatic);
        assert!(mgr.status().epoch > ep_before, "intensity change must bump work epoch");
        assert_eq!(mgr.status().intensity, ProsodyIntensity::Dramatic);

        load_release.wait();
        let summary = loader_thread
            .join()
            .unwrap()
            .expect("load must commit cleanly after intensity-only change");
        assert_eq!(summary.model_id, "loaded_after_intensity");
        assert_eq!(mgr.status().state, ProsodyState::Ready);
        mgr.unload();
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn concurrent_load_during_panicking_worker_teardown_commits_cleanly() {
        struct PanicBlockingDropDirector {
            summary: ProsodyModelSummary,
            drop_entered: Arc<Barrier>,
            drop_release: Arc<Barrier>,
            drop_finished: Arc<AtomicBool>,
        }
        impl Drop for PanicBlockingDropDirector {
            fn drop(&mut self) {
                self.drop_entered.wait();
                self.drop_release.wait();
                self.drop_finished.store(true, Ordering::SeqCst);
            }
        }
        impl ProsodyDirector for PanicBlockingDropDirector {
            fn summary(&self) -> &ProsodyModelSummary {
                &self.summary
            }
            fn direct_sentence(
                &self,
                _raw: &str,
                _intensity: ProsodyIntensity,
                _stream_cancel: &CancelToken,
                _task_cancel: &AtomicBool,
            ) -> Result<Option<ProsodyDecision>, TtsError> {
                panic!("simulated panic before blocking drop");
            }
        }

        let mgr: &'static ProsodyManager = Box::leak(Box::new(ProsodyManager::new()));
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);
        let drop_entered = Arc::new(Barrier::new(2));
        let drop_release = Arc::new(Barrier::new(2));
        let drop_finished = Arc::new(AtomicBool::new(false));

        mgr.load_with(Some("panic_drop_a.qtts".into()), {
            let de = Arc::clone(&drop_entered);
            let dr = Arc::clone(&drop_release);
            let df = Arc::clone(&drop_finished);
            move |_| {
                Ok(Arc::new(PanicBlockingDropDirector {
                    summary: fake_summary("panic_drop_a"),
                    drop_entered: de,
                    drop_release: dr,
                    drop_finished: df,
                }))
            }
        })
        .unwrap();

        let resolver = ServiceProsodyResolver::new(mgr);
        let stream_cancel = CancelToken::new();
        resolver.prefetch(&ProsodyRequest {
            raw_text: "触发崩溃卸载",
            spoken_text: "触发崩溃卸载",
            stream_id: 1,
            sentence_index: 0,
            thermal: ThermalLevel::None,
            cancel: &stream_cancel,
            timeout_ms: 5_000,
        });

        // Wait until the panicking worker is definitely blocked inside A::drop().
        drop_entered.wait();

        // Start a concurrent load B while A is still tearing down.
        let dropped_b = Arc::new(AtomicUsize::new(0));
        let df_check = Arc::clone(&drop_finished);
        let db = Arc::clone(&dropped_b);
        let load_b_thread = std::thread::spawn(move || {
            mgr.load_with(Some("after_panic_swap.qtts".into()), move |cancel| {
                assert!(
                    df_check.load(Ordering::SeqCst),
                    "old panicked director must finish dropping before loader B starts"
                );
                assert!(
                    !cancel.load(Ordering::Acquire),
                    "old panicking worker teardown must not cancel incoming load B"
                );
                Ok(Arc::new(FakeDirector {
                    summary: fake_summary("after_panic_swap"),
                    delay_ms: 1,
                    control: None,
                    dropped: db,
                    entered: None,
                    release: None,
                }) as Arc<dyn ProsodyDirector>)
            })
        });

        // Give load B time to register its load_epoch and block on drain.
        std::thread::sleep(Duration::from_millis(40));
        drop_release.wait();

        let summary = load_b_thread
            .join()
            .unwrap()
            .expect("incoming load B must commit cleanly despite old worker panic");
        assert_eq!(summary.model_id, "after_panic_swap");
        assert_eq!(mgr.status().state, ProsodyState::Ready);
        assert!(mgr.status().last_error.is_none());

        mgr.unload();
        assert_eq!(dropped_b.load(Ordering::SeqCst), 1);
    }
}
