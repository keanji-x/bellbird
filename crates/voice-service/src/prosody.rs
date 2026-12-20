//! Decoupled lifecycle, epoch-guarded hot-swap, and bounded async scheduling for optional
//! System 1 prosody direction (`GLOBAL_PROSODY`).
//!
//! Guarantees:
//! - Short-lock snapshots only: model loading, inference, `Drop` (unmap + pool join), and JNI
//!   callbacks NEVER execute while holding the state mutex.
//! - Monotonic `epoch` prevents slow background loads from resurrecting after a newer `OFF`
//!   toggle, intensity change, or model switch.
//! - Strict single-model residency: `load_mutex` serializes loads, `active_leases` tracks every
//!   live worker holding an `Arc<dyn ProsodyDirector>`, and `load_with` waits WITHOUT timeout
//!   bypass until `active_leases == 0` before invoking `loader`.
//! - Honest `Unloading` state: `set_config(Off)` and `unload()` only transition to `Off`/`Unloaded`
//!   once `active_leases == 0 && !loading_active`.
//! - Separates read-only TTS `CancelToken` from independent classifier `task_cancel: AtomicBool`
//!   so `OFF`, model switch, or timeout NEVER cancels the active TTS audio stream.
//! - Never logs raw book text.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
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

/// Lightweight metadata-only proxy registered with [`crate::EngineRuntime`] so external callers
/// can observe prosody residency without obtaining a strong `Arc<QttsProsodyDirector>` that could
/// outlive `ProsodyManager`'s single-residency `retiring_drops` discipline.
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

/// Canonical identity of a loaded prosody model source (used for safe fast-path deduplication
/// instead of trusting caller-provided label strings).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProsodySourceKey {
    Label(String),
    #[cfg(unix)]
    Region {
        dev: u64,
        ino: u64,
        offset: u64,
        len: u64,
    },
}

impl ProsodySourceKey {
    pub fn from_source(source: &ModelSource) -> Result<Self, TtsError> {
        match source {
            ModelSource::FilePath(path) if path.is_empty() => {
                Err(TtsError::InvalidArgument("empty prosody model path".into()))
            }
            ModelSource::FilePath(path) => {
                let meta = std::fs::metadata(path).map_err(|e| {
                    TtsError::InvalidModel(format!("cannot stat prosody model {path}: {e}"))
                })?;
                if !meta.is_file() {
                    return Err(TtsError::InvalidModel(
                        "prosody model path must be a regular file".into(),
                    ));
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    Ok(Self::Region {
                        dev: meta.dev(),
                        ino: meta.ino(),
                        offset: 0,
                        len: meta.len(),
                    })
                }
                #[cfg(not(unix))]
                {
                    Ok(Self::Label(path.clone()))
                }
            }
            #[cfg(unix)]
            ModelSource::MemoryMappedFd { fd, offset, len } => {
                use std::os::fd::FromRawFd;
                use std::os::unix::fs::MetadataExt;
                unsafe extern "C" {
                    fn dup(fd: i32) -> i32;
                }
                let copy = unsafe { dup(*fd) };
                if copy < 0 {
                    return Err(TtsError::InvalidArgument("invalid prosody model fd".into()));
                }
                // SAFETY: dup succeeded, transferring ownership of a fresh descriptor.
                let file = unsafe { std::fs::File::from_raw_fd(copy) };
                let meta = file
                    .metadata()
                    .map_err(|e| TtsError::InvalidArgument(e.to_string()))?;
                if !meta.is_file() {
                    return Err(TtsError::InvalidModel(
                        "prosody model fd must reference a regular file".into(),
                    ));
                }
                if *len == 0 || offset.checked_add(*len).is_none_or(|end| end > meta.len()) {
                    return Err(TtsError::InvalidArgument(
                        "invalid prosody model fd region".into(),
                    ));
                }
                Ok(Self::Region {
                    dev: meta.dev(),
                    ino: meta.ino(),
                    offset: *offset,
                    len: *len,
                })
            }
            #[cfg(not(unix))]
            ModelSource::MemoryMappedFd { .. } => Err(TtsError::InvalidArgument(
                "unsupported prosody model fd".into(),
            )),
        }
    }
}

struct PendingJob {
    stream_id: u64,
    sentence_index: usize,
    epoch: u64,
    task_cancel: Arc<AtomicBool>,
    done: Arc<(Mutex<Option<Option<ProsodyDecision>>>, Condvar)>,
}

struct ProsodySlot {
    epoch: u64,
    mode: ProsodyMode,
    intensity: ProsodyIntensity,
    state: ProsodyState,
    active_key: Option<ProsodySourceKey>,
    active_path: Option<String>,
    active_summary: Option<ProsodyModelSummary>,
    active_handle: Option<ProsodyHandleGuard>,
    last_error: Option<String>,
    director: Option<Arc<dyn ProsodyDirector>>,
    epoch_cancel: Arc<AtomicBool>,
    prefetch: Option<PendingJob>,
    active_leases: usize,
    /// Counts taken `Arc<dyn ProsodyDirector>` instances currently being dropped outside `slot`.
    /// Every load/unload/OFF settlement waits for `retiring_drops == 0` so an old model's `Drop`
    /// can NEVER overlap with a new model's `mmap` load or let `OFF` settle prematurely.
    retiring_drops: usize,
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
            mode: ProsodyMode::Off,
            intensity: ProsodyIntensity::Standard,
            state: ProsodyState::Off,
            active_key: None,
            active_path: None,
            active_summary: None,
            active_handle: None,
            last_error: None,
            director: None,
            epoch_cancel: Arc::new(AtomicBool::new(false)),
            prefetch: None,
            active_leases: 0,
            retiring_drops: 0,
            loading_active: false,
            auto_hits: 0,
            rules_hits: 0,
            fallbacks: 0,
            timeouts: 0,
        }
    }
}

impl ProsodySlot {
    fn settle_idle_state_if_drained(&mut self) {
        if self.director.is_none()
            && self.active_leases == 0
            && self.retiring_drops == 0
            && !self.loading_active
            && self.state == ProsodyState::Unloading
        {
            self.state = match self.mode {
                ProsodyMode::Off => ProsodyState::Off,
                ProsodyMode::RulesOnly => ProsodyState::Ready,
                ProsodyMode::AutoModel => ProsodyState::Unloaded,
            };
        }
    }
}

/// Ensures a taken `Arc<dyn ProsodyDirector>` (and its optional [`ModelHandle`] registered in
/// [`crate::runtime`]) is unloaded/dropped strictly OUTSIDE `slot` while keeping
/// `slot.retiring_drops > 0` until the `Drop` finishes, then decrements and wakes all waiters.
struct RetiringDropGuard {
    slot: Arc<(Mutex<ProsodySlot>, Condvar)>,
    handle: Option<ProsodyHandleGuard>,
    director: Option<Arc<dyn ProsodyDirector>>,
}

impl Drop for RetiringDropGuard {
    fn drop(&mut self) {
        drop(self.handle.take());
        drop(self.director.take());
        let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
        s.retiring_drops = s.retiring_drops.saturating_sub(1);
        s.settle_idle_state_if_drained();
        if s.retiring_drops == 0 && s.active_leases == 0 {
            self.slot.1.notify_all();
        }
    }
}

pub struct ProsodyManager {
    slot: Arc<(Mutex<ProsodySlot>, Condvar)>,
    /// Serializes model loads so two loaders NEVER map two models simultaneously.
    load_mutex: Mutex<()>,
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

impl ProsodyManager {
    pub fn new() -> Self {
        Self {
            slot: Arc::new((Mutex::new(ProsodySlot::default()), Condvar::new())),
            load_mutex: Mutex::new(()),
            mode_fast: AtomicU8::new(ProsodyMode::Off as u8),
            rules_director: RulesOnlyDirector::new(),
            stream_seq: AtomicU64::new(1),
        }
    }

    pub fn next_stream_id(&self) -> u64 {
        self.stream_seq.fetch_add(1, Ordering::Relaxed)
    }

    /// Wait up to `max_wait_ms` for active leases and any in-flight loader to finish draining.
    /// Does NOT fake state transitions if a slow worker is still running: `state` honestly stays
    /// `Unloading` until the final lease/loader exits and calls `settle_idle_state_if_drained`.
    fn wait_drained_bounded(&self, max_wait_ms: u64) {
        let (lock, cv) = &*self.slot;
        let deadline = Instant::now() + Duration::from_millis(max_wait_ms);
        let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
        while s.active_leases > 0 || s.retiring_drops > 0 || s.loading_active {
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

    fn take_retiring_guard(&self, s: &mut ProsodySlot) -> Option<RetiringDropGuard> {
        let handle = s.active_handle.take();
        let director = s.director.take();
        if director.is_some() || handle.is_some() {
            s.retiring_drops += 1;
            Some(RetiringDropGuard {
                slot: Arc::clone(&self.slot),
                handle,
                director,
            })
        } else {
            None
        }
    }

    /// Update mode and intensity.
    /// - Any mode OR intensity change bumps `epoch` and cancels stale prefetch jobs.
    /// - Setting `ProsodyMode::Off` or `RulesOnly` drops any loaded model OUTSIDE the lock and
    ///   keeps state as `Unloading` until all active leases & loaders have truly released the model.
    pub fn set_config(&self, mode: ProsodyMode, intensity: ProsodyIntensity) {
        let (old_director, old_prefetch_cancel, should_wait_drain) = {
            let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
            let mode_changed = s.mode != mode;
            let intensity_changed = s.intensity != intensity;
            if !mode_changed && !intensity_changed {
                return;
            }
            s.intensity = intensity;
            s.epoch = s.epoch.wrapping_add(1);
            let prev_cancel =
                std::mem::replace(&mut s.epoch_cancel, Arc::new(AtomicBool::new(false)));
            prev_cancel.store(true, Ordering::Release);
            let old_pf = s.prefetch.take().map(|p| p.task_cancel);
            if !mode_changed {
                self.slot.1.notify_all();
                (None, old_pf, false)
            } else {
                s.mode = mode;
                self.mode_fast.store(mode as u8, Ordering::Release);
                let old_dir = if mode == ProsodyMode::Off || mode == ProsodyMode::RulesOnly {
                    s.active_key = None;
                    s.active_path = None;
                    s.active_summary = None;
                    s.last_error = None;
                    let taken = self.take_retiring_guard(&mut s);
                    if taken.is_some()
                        || s.active_leases > 0
                        || s.retiring_drops > 0
                        || s.loading_active
                    {
                        s.state = ProsodyState::Unloading;
                    } else if mode == ProsodyMode::Off {
                        s.state = ProsodyState::Off;
                    } else {
                        s.state = ProsodyState::Ready;
                    }
                    taken
                } else {
                    // AutoModel
                    if s.director.is_some() {
                        s.state = ProsodyState::Ready;
                    } else if s.active_leases > 0 || s.retiring_drops > 0 || s.loading_active {
                        s.state = ProsodyState::Unloading;
                    } else {
                        s.state = ProsodyState::Unloaded;
                    }
                    None
                };
                self.slot.1.notify_all();
                (
                    old_dir,
                    old_pf,
                    mode == ProsodyMode::Off || mode == ProsodyMode::RulesOnly,
                )
            }
        };
        if let Some(pf) = old_prefetch_cancel {
            pf.store(true, Ordering::Release);
        }
        // Drop director (munmap + pool join) strictly OUTSIDE lock!
        drop(old_director);
        if should_wait_drain {
            self.wait_drained_bounded(500);
        }
    }

    /// Explicitly unload any resident model and wait for all active leases to drain.
    pub fn unload(&self) {
        let (old_dir, old_pf) = {
            let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
            s.epoch = s.epoch.wrapping_add(1);
            let prev_cancel =
                std::mem::replace(&mut s.epoch_cancel, Arc::new(AtomicBool::new(false)));
            prev_cancel.store(true, Ordering::Release);
            let old_pf = s.prefetch.take().map(|p| p.task_cancel);
            let old_dir = self.take_retiring_guard(&mut s);
            s.active_key = None;
            s.active_path = None;
            s.active_summary = None;
            s.last_error = None;
            if old_dir.is_some()
                || s.active_leases > 0
                || s.retiring_drops > 0
                || s.loading_active
            {
                s.state = ProsodyState::Unloading;
            } else {
                s.state = match s.mode {
                    ProsodyMode::Off => ProsodyState::Off,
                    ProsodyMode::RulesOnly => ProsodyState::Ready,
                    ProsodyMode::AutoModel => ProsodyState::Unloaded,
                };
            }
            self.slot.1.notify_all();
            (old_dir, old_pf)
        };
        if let Some(pf) = old_pf {
            pf.store(true, Ordering::Release);
        }
        drop(old_dir);
        self.wait_drained_bounded(500);
    }

    /// Load or atomically hot-swap a System 1 director using a custom loader closure.
    ///
    /// Strict guarantees:
    /// 1. Refuses to load when `mode != ProsodyMode::AutoModel`.
    /// 2. Immediately bumps `epoch` and cancels any prior in-flight load/worker before waiting on
    ///    `load_mutex` so rapid `A -> B -> C` switches abort `A` and `B` promptly.
    /// 3. Holds `load_mutex`, drops any previous director outside `slot`, and waits WITHOUT
    ///    timeout bypass until `active_leases == 0` so TWO models NEVER coexist in RAM.
    /// 4. Drops the loaded director outside `slot` if superseded by a newer epoch before commit.
    pub fn load_with<F>(
        &self,
        path_label: Option<String>,
        loader: F,
    ) -> Result<ProsodyModelSummary, TtsError>
    where
        F: FnOnce(&AtomicBool) -> Result<Arc<dyn ProsodyDirector>, TtsError>,
    {
        let key = path_label.clone().map(ProsodySourceKey::Label);
        self.load_with_key(key, path_label, loader)
    }

    pub fn load_with_key<F>(
        &self,
        source_key: Option<ProsodySourceKey>,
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
        source_key: Option<ProsodySourceKey>,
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
        let (my_epoch, load_cancel, old_dir, old_pf) = {
            let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
            if s.mode != ProsodyMode::AutoModel {
                return Err(TtsError::InvalidArgument(
                    "cannot load prosody model when mode is not AutoModel".into(),
                ));
            }
            if source_key.is_some()
                && s.active_key == source_key
                && s.director.is_some()
                && s.state == ProsodyState::Ready
                && !s.loading_active
            {
                if let Some(sum) = s.active_summary.clone() {
                    return Ok(sum);
                }
            }
            s.epoch = s.epoch.wrapping_add(1);
            let my_epoch = s.epoch;
            let new_cancel = Arc::new(AtomicBool::new(false));
            let prev_cancel = std::mem::replace(&mut s.epoch_cancel, Arc::clone(&new_cancel));
            prev_cancel.store(true, Ordering::Release);
            let old_pf = s.prefetch.take().map(|p| p.task_cancel);
            let old_dir = self.take_retiring_guard(&mut s);
            s.active_key = None;
            s.active_path = None;
            s.active_summary = None;
            s.last_error = None;
            s.state = if old_dir.is_some()
                || s.active_leases > 0
                || s.retiring_drops > 0
                || s.loading_active
            {
                ProsodyState::Unloading
            } else {
                ProsodyState::Loading
            };
            self.slot.1.notify_all();
            (my_epoch, new_cancel, old_dir, old_pf)
        };

        if let Some(pf) = old_pf {
            pf.store(true, Ordering::Release);
        }
        drop(old_dir);

        // Phase 2: Acquire serialized load lock so only ONE loader runs at any time.
        let _load_guard = self.load_mutex.lock().unwrap_or_else(|e| e.into_inner());

        // Phase 3: Wait WITHOUT timeout bypass until ALL active classifier workers AND any
        // in-flight retiring director drops have finished (guaranteed zero dual-residency).
        {
            let (lock, cv) = &*self.slot;
            let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
            while s.active_leases > 0 || s.retiring_drops > 0 {
                if s.epoch != my_epoch || s.mode != ProsodyMode::AutoModel {
                    return Err(TtsError::Cancelled);
                }
                s = cv.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            if s.epoch != my_epoch || s.mode != ProsodyMode::AutoModel {
                s.settle_idle_state_if_drained();
                return Err(TtsError::Cancelled);
            }
            // Drop any director that could have been present (defensive)
            debug_assert!(s.director.is_none());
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
        let loaded = loader(&load_cancel);

        match loaded {
            Ok((new_dir, new_handle)) => {
                let summary = new_dir.summary().clone();
                let mut discard: Option<Arc<dyn ProsodyDirector>> = None;
                let mut discard_handle: Option<ProsodyHandleGuard> = None;
                let commit_ok = {
                    let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
                    if s.epoch != my_epoch || s.mode != ProsodyMode::AutoModel {
                        discard = Some(new_dir);
                        discard_handle = new_handle;
                        false
                    } else {
                        s.director = Some(new_dir);
                        s.active_handle = new_handle;
                        s.active_key = source_key;
                        s.active_path = path_label;
                        s.active_summary = Some(summary.clone());
                        s.last_error = None;
                        s.state = ProsodyState::Ready;
                        true
                    }
                };
                // Unload proxy handle and drop stale director strictly OUTSIDE lock if superseded
                drop(discard_handle);
                drop(discard);
                if commit_ok {
                    Ok(summary)
                } else {
                    Err(TtsError::Cancelled)
                }
            }
            Err(err) => {
                let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
                if s.epoch == my_epoch {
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
        let key = ProsodySourceKey::from_source(&source)?;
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

    /// Spawn a background classifier worker. Caller MUST have already incremented
    /// `slot.active_leases` under `slot.0` before cloning `director`, and passes ownership of
    /// that lease directly into this function so the TTS thread NEVER holds an `Arc`.
    fn spawn_classify_job_with_lease(
        &self,
        director: Arc<dyn ProsodyDirector>,
        raw_text: String,
        intensity: ProsodyIntensity,
        stream_cancel: CancelToken,
        task_cancel: Arc<AtomicBool>,
        epoch_cancel: Arc<AtomicBool>,
    ) -> Arc<(Mutex<Option<Option<ProsodyDecision>>>, Condvar)> {
        let done = Arc::new((Mutex::new(None), Condvar::new()));
        let done_bg = Arc::clone(&done);
        let slot_arc = Arc::clone(&self.slot);

        struct LeaseGuard {
            slot: Arc<(Mutex<ProsodySlot>, Condvar)>,
            director: Option<Arc<dyn ProsodyDirector>>,
        }
        impl Drop for LeaseGuard {
            fn drop(&mut self) {
                // Drop director (munmap/pool join if last ref) strictly BEFORE acquiring slot lock
                // and decrementing `active_leases`, so `active_leases == 0` guarantees the model
                // has already been completely released!
                drop(self.director.take());
                let mut s = self.slot.0.lock().unwrap_or_else(|e| e.into_inner());
                s.active_leases = s.active_leases.saturating_sub(1);
                s.settle_idle_state_if_drained();
                if s.active_leases == 0 {
                    self.slot.1.notify_all();
                }
            }
        }

        let lease_guard = LeaseGuard {
            slot: slot_arc,
            director: Some(director),
        };

        let spawned = std::thread::Builder::new()
            .name("prosody-sys1".into())
            .spawn(move || {
                let guard = lease_guard;
                let res = if task_cancel.load(Ordering::Acquire)
                    || epoch_cancel.load(Ordering::Acquire)
                {
                    None
                } else if let Some(dir) = guard.director.as_ref() {
                    dir.direct_sentence(&raw_text, intensity, &stream_cancel, &task_cancel)
                        .ok()
                        .flatten()
                } else {
                    None
                };
                // Drop lease_guard (drops director outside lock + decrements active_leases) BEFORE
                // signalling waiter so any subsequent unload/switch sees zero leases immediately.
                drop(guard);
                let (lock, cv) = &*done_bg;
                let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                *g = Some(res);
                cv.notify_all();
            });
        if spawned.is_err() {
            // Ensure waiter wakes immediately with None (LeaseGuard was dropped inside spawn err).
            let (lock, cv) = &*done;
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            *g = Some(None);
            cv.notify_all();
        }
        done
    }

    fn wait_for_job(
        done: &Arc<(Mutex<Option<Option<ProsodyDecision>>>, Condvar)>,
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
            // Wake every <= 15ms to observe external CancelToken / epoch_cancel promptly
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
            WaitPrefetch {
                epoch: u64,
                epoch_cancel: Arc<AtomicBool>,
                job: PendingJob,
            },
            SpawnModel {
                epoch: u64,
                intensity: ProsodyIntensity,
                epoch_cancel: Arc<AtomicBool>,
                director: Arc<dyn ProsodyDirector>,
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
                    ResolveAction::WaitPrefetch {
                        epoch: s.epoch,
                        epoch_cancel: Arc::clone(&s.epoch_cancel),
                        job,
                    }
                } else if s.active_leases >= 1 {
                    // Single-task admission control: do not stack concurrent classifier threads.
                    ResolveAction::NoModel
                } else if let Some(dir) = s.director.clone() {
                    // Acquire lease atomically under the same lock before returning director!
                    s.active_leases += 1;
                    ResolveAction::SpawnModel {
                        epoch: s.epoch,
                        intensity: s.intensity,
                        epoch_cancel: Arc::clone(&s.epoch_cancel),
                        director: dir,
                    }
                } else {
                    ResolveAction::NoModel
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
            ResolveAction::WaitPrefetch {
                epoch,
                epoch_cancel,
                job,
            } => {
                let (res, timed_out) = ProsodyManager::wait_for_job(
                    &job.done,
                    req.cancel,
                    &job.task_cancel,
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
            ResolveAction::SpawnModel {
                epoch,
                intensity,
                epoch_cancel,
                director,
            } => {
                let task_cancel = Arc::new(AtomicBool::new(false));
                let done = self.mgr.spawn_classify_job_with_lease(
                    director,
                    req.raw_text.to_owned(),
                    intensity,
                    req.cancel.clone(),
                    Arc::clone(&task_cancel),
                    Arc::clone(&epoch_cancel),
                );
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
        let (epoch, intensity, director, epoch_cancel, old_pf) = {
            let mut s = self.mgr.slot.0.lock().unwrap_or_else(|e| e.into_inner());
            if s.mode != ProsodyMode::AutoModel || s.active_leases >= 1 {
                return;
            }
            let Some(dir) = s.director.clone() else {
                return;
            };
            s.active_leases += 1;
            let old = s.prefetch.take().map(|p| p.task_cancel);
            (s.epoch, s.intensity, dir, Arc::clone(&s.epoch_cancel), old)
        };
        if let Some(old_c) = old_pf {
            old_c.store(true, Ordering::Release);
        }

        let task_cancel = Arc::new(AtomicBool::new(false));
        let done = self.mgr.spawn_classify_job_with_lease(
            director,
            req.raw_text.to_owned(),
            intensity,
            req.cancel.clone(),
            Arc::clone(&task_cancel),
            Arc::clone(&epoch_cancel),
        );

        let mut s = self.mgr.slot.0.lock().unwrap_or_else(|e| e.into_inner());
        if s.epoch == epoch && s.mode == ProsodyMode::AutoModel {
            s.prefetch = Some(PendingJob {
                stream_id: req.stream_id,
                sentence_index: req.sentence_index,
                epoch,
                task_cancel,
                done,
            });
        } else {
            task_cancel.store(true, Ordering::Release);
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
            .load_with(Some("a.qtts".into()), |_| unreachable!("loader must not run in Off"))
            .is_err());

        mgr.set_config(ProsodyMode::RulesOnly, ProsodyIntensity::Standard);
        assert!(mgr
            .load_with(Some("a.qtts".into()), |_| unreachable!("loader must not run in RulesOnly"))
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

        // Start a prefetch job on A that holds a lease until `release_worker` flips true (>300ms)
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

        // Wait 320ms (> old 250ms timeout) and verify B has STILL NOT started while A is leased!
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

        // Load A so slot is Ready with 0 active inference leases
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

        // Thread 1 starts switching A -> B: takes A from slot and blocks inside A::drop BEFORE load_mutex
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

        // Wait until A is definitely blocked mid-Drop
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

        // Thread 3 calls OFF while A is still mid-Drop: state MUST remain Unloading (NOT Off!)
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

        // Release A::drop -> all threads complete cleanly and final state settles to Off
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
            Some(ProsodySourceKey::Label("p4_a".into())),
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
        // External callers only see the lightweight proxy (never QttsProsodyDirector) and
        // cannot unload the protected proxy handle behind ProsodyManager's back.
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
            Some(ProsodySourceKey::Label("p4_b".into())),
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

        // Dropping the local ProsodyManager directly must automatically unregister B's proxy handle.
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
}
