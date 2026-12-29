//! Unified, mutually-exclusive stage-scoped CoreML residency coordinator.
//!
//! Ensures `initModel` opens zero [`CoreMlModel`] handles and that ACE Music stages
//! (`Text`, `Lm`, `Dit`, `VocoderFront`, `VocoderTail`, `VocoderMono`, `Vocoder128`) never
//! overlap in RAM on any Apple device (single unconditional path — no RAM-tier branching).
//!
//! ## Single-Lock + Condvar Lease Discipline
//!
//! Uses a single `state_mu: Mutex<StageState<M>>` paired with `cv: Condvar` and RAII
//! [`StagedModelLease<M>`] handles:
//! - `state_mu` is NEVER held across `open_fn()`, `predict()`, `drop(M)`, or telemetry emission.
//! - Stage transitions wait until `opening == false`, `models.is_empty()`, AND `in_use == 0`,
//!   guaranteeing true cross-stage mutual exclusion even under concurrent callers and in-flight
//!   evictions/drops.
//! - `release_stage()`, `evict_keys()`, and `clear()` NEVER wait on `cv` (safe to call from
//!   `Drop`), always dropping detached handles outside `state_mu` under an [`InUseGuard`].

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Deref;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

thread_local! {
    static ACTIVE_RESIDENCY_CALLBACKS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn residency_callback_key<M>(residency: &StageResidency<M>) -> usize {
    residency as *const StageResidency<M> as usize
}

fn is_in_residency_callback<M>(residency: &StageResidency<M>) -> bool {
    let key = residency_callback_key(residency);
    ACTIVE_RESIDENCY_CALLBACKS.with(|active| active.borrow().contains(&key))
}

struct CallbackReentrantGuard {
    key: usize,
}

impl CallbackReentrantGuard {
    fn enter<M>(residency: &StageResidency<M>) -> Self {
        let key = residency_callback_key(residency);
        ACTIVE_RESIDENCY_CALLBACKS.with(|active| active.borrow_mut().push(key));
        Self { key }
    }
}

impl Drop for CallbackReentrantGuard {
    fn drop(&mut self) {
        ACTIVE_RESIDENCY_CALLBACKS.with(|active| {
            let mut list = active.borrow_mut();
            if let Some(pos) = list.iter().rposition(|&k| k == self.key) {
                list.remove(pos);
            }
        });
    }
}

#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    static TEST_STATE_MU_DEPTH: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
struct TestLockDepthGuard;

#[cfg(test)]
impl TestLockDepthGuard {
    fn enter() -> Self {
        TEST_STATE_MU_DEPTH.with(|d| d.set(d.get() + 1));
        Self
    }
}

#[cfg(test)]
impl Drop for TestLockDepthGuard {
    fn drop(&mut self) {
        TEST_STATE_MU_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

#[cfg(test)]
struct TrackedStateGuard<'a, M> {
    guard: Option<std::sync::MutexGuard<'a, StageState<M>>>,
    _depth: TestLockDepthGuard,
}

#[cfg(test)]
impl<M> Deref for TrackedStateGuard<'_, M> {
    type Target = StageState<M>;
    fn deref(&self) -> &Self::Target {
        self.guard.as_ref().expect("guard present")
    }
}

#[cfg(test)]
impl<M> std::ops::DerefMut for TrackedStateGuard<'_, M> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.guard.as_mut().expect("guard present")
    }
}

use voice_contract::TtsError;

use crate::common::ANE_UNITS;
use crate::ffi::CoreMlModel;

/// Mutually exclusive execution stage owning resident CoreML model handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoreMlStage {
    Idle,
    Text,
    Lm,
    Dit,
    VocoderFront,
    VocoderTail,
    VocoderMono,
    Vocoder128,
}

/// Unique key identifying one compiled CoreML function slot.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CoreMlModelKey {
    pub path: PathBuf,
    pub function_name: Option<String>,
}

impl CoreMlModelKey {
    pub fn new(path: PathBuf, function_name: Option<&str>) -> Self {
        Self {
            path,
            function_name: function_name.map(str::to_string),
        }
    }
}

struct StageState<M> {
    stage: CoreMlStage,
    models: HashMap<CoreMlModelKey, Arc<M>>,
    in_use: usize,
    opening: bool,
    generation: u64,
    #[cfg(test)]
    waiters: usize,
}

impl<M> Default for StageState<M> {
    fn default() -> Self {
        Self {
            stage: CoreMlStage::Idle,
            models: HashMap::new(),
            in_use: 0,
            opening: false,
            generation: 0,
            #[cfg(test)]
            waiters: 0,
        }
    }
}

struct InUseGuard<'a, M> {
    residency: &'a StageResidency<M>,
}

impl<'a, M> InUseGuard<'a, M> {
    fn new(residency: &'a StageResidency<M>) -> Self {
        Self { residency }
    }
}

impl<M> Drop for InUseGuard<'_, M> {
    fn drop(&mut self) {
        let mut state = self
            .residency
            .state_mu
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        state.in_use = state
            .in_use
            .checked_sub(1)
            .expect("StageResidency in_use underflow");
        self.residency.cv.notify_all();
    }
}

struct OpeningGuard<'a, M> {
    residency: &'a StageResidency<M>,
    armed: bool,
}

impl<'a, M> OpeningGuard<'a, M> {
    fn new(residency: &'a StageResidency<M>) -> Self {
        Self {
            residency,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl<M> Drop for OpeningGuard<'_, M> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self
                .residency
                .state_mu
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            state.opening = false;
            self.residency.cv.notify_all();
        }
    }
}

/// RAII lease keeping the residency coordinator aware of an active model handle.
///
/// On `Drop`, the inner `Arc<M>` (and therefore any final `M::drop` / telemetry flush) executes
/// strictly outside `state_mu` BEFORE `in_use` is decremented and cross-stage waiters wake up.
pub struct StagedModelLease<M> {
    model: Option<Arc<M>>,
    residency: Arc<StageResidency<M>>,
}

impl<M> Deref for StagedModelLease<M> {
    type Target = M;

    fn deref(&self) -> &Self::Target {
        self.model
            .as_deref()
            .expect("StagedModelLease model present until Drop")
    }
}

impl<M> Drop for StagedModelLease<M> {
    fn drop(&mut self) {
        // Guard `in_use` decrement + `cv.notify_all()` BEFORE dropping `Arc<M>` so even if
        // `M::drop` panics, `in_use` is always restored and waiters are awakened.
        let _in_use_guard = InUseGuard::new(&self.residency);
        let _cb = CallbackReentrantGuard::enter(&self.residency);
        // Strictly drop `Arc<M>` outside ALL locks while `in_use > 0` blocks other stages.
        drop(self.model.take());
    }
}

/// Generic stage-scoped residency cache for CoreML model handles (generic over `M` so full
/// ordering, concurrency, and `Drop` tests run on Linux without Apple hardware).
pub struct StageResidency<M> {
    state_mu: Mutex<StageState<M>>,
    cv: Condvar,
}

impl<M> Default for StageResidency<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M> StageResidency<M> {
    pub fn new() -> Self {
        Self {
            state_mu: Mutex::new(StageState::default()),
            cv: Condvar::new(),
        }
    }

    pub fn current_stage(&self) -> CoreMlStage {
        self.state_mu
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .stage
    }

    pub fn resident_count(&self) -> usize {
        self.state_mu
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .models
            .len()
    }

    #[cfg(test)]
    fn assert_not_held_by_current_thread(&self) {
        assert_eq!(
            TEST_STATE_MU_DEPTH.with(Cell::get),
            0,
            "current thread must NOT hold state_mu"
        );
    }

    #[cfg(test)]
    fn lock_state(&self) -> Result<TrackedStateGuard<'_, M>, TtsError> {
        let g = self
            .state_mu
            .lock()
            .map_err(|_| TtsError::Internal("CoreML residency state lock poisoned".into()))?;
        Ok(TrackedStateGuard {
            guard: Some(g),
            _depth: TestLockDepthGuard::enter(),
        })
    }

    #[cfg(not(test))]
    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, StageState<M>>, TtsError> {
        self.state_mu
            .lock()
            .map_err(|_| TtsError::Internal("CoreML residency state lock poisoned".into()))
    }

    #[cfg(test)]
    fn wait_state<'a>(
        &'a self,
        mut guard: TrackedStateGuard<'a, M>,
    ) -> Result<TrackedStateGuard<'a, M>, TtsError> {
        let mut inner = guard.guard.take().expect("guard present");
        inner.waiters += 1;
        drop(guard);
        let mut next = self
            .cv
            .wait(inner)
            .map_err(|_| TtsError::Internal("CoreML residency state lock poisoned".into()))?;
        next.waiters = next.waiters.saturating_sub(1);
        Ok(TrackedStateGuard {
            guard: Some(next),
            _depth: TestLockDepthGuard::enter(),
        })
    }

    #[cfg(not(test))]
    fn wait_state<'a>(
        &'a self,
        guard: std::sync::MutexGuard<'a, StageState<M>>,
    ) -> Result<std::sync::MutexGuard<'a, StageState<M>>, TtsError> {
        self.cv
            .wait(guard)
            .map_err(|_| TtsError::Internal("CoreML residency state lock poisoned".into()))
    }

    #[cfg(test)]
    pub(crate) fn is_unlocked_for_test(&self) -> bool {
        self.state_mu.try_lock().is_ok()
    }

    #[cfg(test)]
    pub(crate) fn in_use_count_for_test(&self) -> usize {
        self.state_mu
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .in_use
    }

    #[cfg(test)]
    fn wait_for_waiters_for_test(&self, expected: usize) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let count = self
                .state_mu
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .waiters;
            if count >= expected {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {expected} cv waiter(s), saw {count}"
            );
            std::thread::yield_now();
        }
    }

    /// Acquire a leased model handle for `(stage, key)`.
    ///
    /// Waits on `cv` until no open is in flight and any prior stage's cached handles and active
    /// leases (including in-progress `M::drop` calls) have completely finished.
    /// `open_fn`, `drop(evicted)`, and `after_unlock` all execute strictly outside `state_mu`.
    pub fn acquire<S>(
        self: &Arc<Self>,
        stage: CoreMlStage,
        key: &CoreMlModelKey,
        open_fn: impl FnOnce() -> Result<(M, S), TtsError>,
        after_unlock: impl FnOnce(S),
    ) -> Result<StagedModelLease<M>, TtsError> {
        if is_in_residency_callback(self) {
            return Err(TtsError::Internal(
                "re-entrant CoreML StageResidency::acquire rejected inside callback/drop".into(),
            ));
        }
        if stage == CoreMlStage::Idle {
            return Err(TtsError::InvalidArgument(
                "CoreML StageResidency::acquire rejected CoreMlStage::Idle".into(),
            ));
        }

        let mut state = self.lock_state()?;
        let my_gen = loop {
            if state.opening {
                state = self.wait_state(state)?;
                continue;
            }

            if state.stage == stage {
                if let Some(arc) = state.models.get(key) {
                    let cloned = Arc::clone(arc);
                    state.in_use += 1;
                    drop(state);
                    return Ok(StagedModelLease {
                        model: Some(cloned),
                        residency: Arc::clone(self),
                    });
                }
            } else {
                if !state.models.is_empty() {
                    let evicted: Vec<Arc<M>> = state.models.drain().map(|(_, v)| v).collect();
                    state.stage = CoreMlStage::Idle;
                    state.generation = state.generation.wrapping_add(1);
                    state.in_use += 1;
                    let in_use_guard = InUseGuard::new(self);
                    drop(state);
                    // Drop previous stage handles strictly outside ALL locks while `in_use > 0`
                    // prevents any new stage from opening prematurely.
                    {
                        let _cb = CallbackReentrantGuard::enter(self);
                        drop(evicted);
                    }
                    drop(in_use_guard);
                    state = self.lock_state()?;
                    continue;
                }
                if state.in_use > 0 {
                    state = self.wait_state(state)?;
                    continue;
                }
            }

            // Now `opening == false` and either `state.stage == stage` or (`models` empty & `in_use == 0`).
            state.opening = true;
            let my_gen = state.generation;
            drop(state);
            break my_gen;
        };

        let mut opening_guard = OpeningGuard::new(self);
        let (model, side_effect) = {
            let _cb = CallbackReentrantGuard::enter(self);
            open_fn()?
        };
        let arc = Arc::new(model);

        {
            let mut state = self.lock_state()?;
            opening_guard.disarm();
            state.opening = false;
            // Only cache if no concurrent `release_stage` / `evict_keys` / `clear` invalidated
            // this snapshot while `open_fn` was running.
            if state.generation == my_gen {
                state.stage = stage;
                state.models.insert(key.clone(), Arc::clone(&arc));
            }
            state.in_use += 1;
            self.cv.notify_all();
        }
        drop(opening_guard);

        // Construct the lease BEFORE running `after_unlock` so a panic in telemetry/side-effect
        // unwinds `lease` and restores `in_use` cleanly.
        let lease = StagedModelLease {
            model: Some(arc),
            residency: Arc::clone(self),
        };
        {
            let _cb = CallbackReentrantGuard::enter(self);
            after_unlock(side_effect);
        }
        Ok(lease)
    }

    /// Release all cached handles if the current stage matches `stage` (also bumps `generation`
    /// when `Idle` so a concurrent in-flight `acquire` cannot repopulate stale residency).
    ///
    /// Safe to call from `Drop`: never waits on `cv` and drops detached handles strictly outside
    /// `state_mu` under an [`InUseGuard`].
    pub fn release_stage(&self, stage: CoreMlStage) {
        if stage == CoreMlStage::Idle {
            return;
        }
        let (detached, in_use_guard) = {
            let mut state = self.state_mu.lock().unwrap_or_else(|p| p.into_inner());
            let detached: Vec<Arc<M>> = if state.stage == stage {
                state.generation = state.generation.wrapping_add(1);
                state.stage = CoreMlStage::Idle;
                state.models.drain().map(|(_, v)| v).collect()
            } else if state.stage == CoreMlStage::Idle {
                state.generation = state.generation.wrapping_add(1);
                Vec::new()
            } else {
                Vec::new()
            };
            let guard = if !detached.is_empty() {
                state.in_use += 1;
                Some(InUseGuard::new(self))
            } else {
                None
            };
            (detached, guard)
        };
        if !detached.is_empty() {
            let _cb = CallbackReentrantGuard::enter(self);
            drop(detached);
        }
        drop(in_use_guard);
    }

    /// Evict specific model keys and invalidate any in-flight `acquire` snapshot.
    ///
    /// Safe to call from `Drop`: never waits on `cv` and drops detached handles strictly outside
    /// `state_mu` under an [`InUseGuard`].
    pub fn evict_keys(&self, keys: &[CoreMlModelKey]) {
        if keys.is_empty() {
            return;
        }
        let (detached, in_use_guard) = {
            let mut state = self.state_mu.lock().unwrap_or_else(|p| p.into_inner());
            state.generation = state.generation.wrapping_add(1);
            let mut out = Vec::new();
            for k in keys {
                if let Some(arc) = state.models.remove(k) {
                    out.push(arc);
                }
            }
            if state.models.is_empty() {
                state.stage = CoreMlStage::Idle;
            }
            let guard = if !out.is_empty() {
                state.in_use += 1;
                Some(InUseGuard::new(self))
            } else {
                None
            };
            (out, guard)
        };
        if !detached.is_empty() {
            let _cb = CallbackReentrantGuard::enter(self);
            drop(detached);
        }
        drop(in_use_guard);
    }

    /// Release all cached handles and transition unconditionally to [`CoreMlStage::Idle`].
    ///
    /// Safe to call from `Drop`: never waits on `cv` and drops detached handles strictly outside
    /// `state_mu` under an [`InUseGuard`].
    pub fn clear(&self) {
        let (detached, in_use_guard) = {
            let mut state = self.state_mu.lock().unwrap_or_else(|p| p.into_inner());
            state.generation = state.generation.wrapping_add(1);
            state.stage = CoreMlStage::Idle;
            let detached: Vec<Arc<M>> = state.models.drain().map(|(_, v)| v).collect();
            let guard = if !detached.is_empty() {
                state.in_use += 1;
                Some(InUseGuard::new(self))
            } else {
                None
            };
            (detached, guard)
        };
        if !detached.is_empty() {
            let _cb = CallbackReentrantGuard::enter(self);
            drop(detached);
        }
        drop(in_use_guard);
    }
}

/// Concrete CoreML residency coordinator shared by backend and vocoder of one loaded model.
pub(crate) type CoreMlStageResidency = StageResidency<CoreMlModel>;

/// RAII guard that releases `stage` back to [`CoreMlStage::Idle`] on both `Ok` and `Err` paths.
pub struct StageReleaseGuard<'a, M> {
    residency: &'a StageResidency<M>,
    stage: CoreMlStage,
}

impl<'a, M> StageReleaseGuard<'a, M> {
    pub fn new(residency: &'a StageResidency<M>, stage: CoreMlStage) -> Self {
        Self { residency, stage }
    }
}

impl<M> Drop for StageReleaseGuard<'_, M> {
    fn drop(&mut self) {
        self.residency.release_stage(self.stage);
    }
}

/// Lazily acquired, stage-scoped CoreML function handle backed by [`CoreMlStageResidency`].
pub(crate) struct StagedCoreMlFn {
    residency: Arc<CoreMlStageResidency>,
    stage: CoreMlStage,
    key: CoreMlModelKey,
    sg: String,
    role: &'static str,
}

impl StagedCoreMlFn {
    pub(crate) fn new_tagged(
        residency: Arc<CoreMlStageResidency>,
        stage: CoreMlStage,
        mlc_path: PathBuf,
        function_name: Option<&str>,
        sg: &str,
        role: &'static str,
    ) -> Self {
        Self {
            residency,
            stage,
            key: CoreMlModelKey::new(mlc_path, function_name),
            sg: sg.to_owned(),
            role,
        }
    }

    pub(crate) fn key(&self) -> &CoreMlModelKey {
        &self.key
    }

    #[cfg(test)]
    pub(crate) fn stage(&self) -> CoreMlStage {
        self.stage
    }

    pub(crate) fn acquire(&self) -> Result<StagedModelLease<CoreMlModel>, TtsError> {
        self.residency.acquire(
            self.stage,
            &self.key,
            || {
                CoreMlModel::open_tagged_deferred(
                    &self.key.path,
                    self.key.function_name.as_deref(),
                    ANE_UNITS,
                    &self.sg,
                    self.role,
                )
            },
            |open_ev| {
                if let Some(ev) = open_ev {
                    ev.emit();
                }
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Barrier;
    use std::thread;
    use std::time::Duration;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Event {
        Open(CoreMlStage, usize),
        Drop(CoreMlStage, usize),
    }

    struct DropGate {
        entered: Barrier,
        proceed: Barrier,
        finished: AtomicBool,
        armed: AtomicBool,
    }

    impl DropGate {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                entered: Barrier::new(2),
                proceed: Barrier::new(2),
                finished: AtomicBool::new(false),
                armed: AtomicBool::new(true),
            })
        }
    }

    struct Tracker {
        next_id: AtomicUsize,
        live: AtomicUsize,
        live_by_stage: Mutex<[usize; 8]>,
        events: Mutex<Vec<Event>>,
    }

    impl Tracker {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                next_id: AtomicUsize::new(1),
                live: AtomicUsize::new(0),
                live_by_stage: Mutex::new([0; 8]),
                events: Mutex::new(Vec::new()),
            })
        }

        fn open(
            self: &Arc<Self>,
            stage: CoreMlStage,
            residency: &StageResidency<MockModel>,
        ) -> MockModel {
            residency.assert_not_held_by_current_thread();
            let s_idx = stage as usize;
            {
                let mut by_stage = self.live_by_stage.lock().unwrap();
                for (other_idx, &count) in by_stage.iter().enumerate() {
                    if other_idx != s_idx {
                        assert_eq!(
                            count, 0,
                            "stage {stage:?} opened while stage index {other_idx} had {count} live handles"
                        );
                    }
                }
                by_stage[s_idx] += 1;
            }
            let id = self.next_id.fetch_add(1, Ordering::SeqCst);
            self.live.fetch_add(1, Ordering::SeqCst);
            self.events.lock().unwrap().push(Event::Open(stage, id));
            MockModel {
                stage,
                id,
                tracker: Arc::clone(self),
                on_drop_residency: None,
                drop_gate: None,
            }
        }

        fn open_with_hooks(
            self: &Arc<Self>,
            stage: CoreMlStage,
            residency: Arc<StageResidency<MockModel>>,
            drop_gate: Option<Arc<DropGate>>,
        ) -> MockModel {
            let mut m = self.open(stage, &residency);
            m.on_drop_residency = Some(residency);
            m.drop_gate = drop_gate;
            m
        }

        fn live(&self) -> usize {
            self.live.load(Ordering::SeqCst)
        }

        fn events(&self) -> Vec<Event> {
            self.events.lock().unwrap().clone()
        }
    }

    struct MockModel {
        stage: CoreMlStage,
        id: usize,
        tracker: Arc<Tracker>,
        on_drop_residency: Option<Arc<StageResidency<MockModel>>>,
        drop_gate: Option<Arc<DropGate>>,
    }

    impl Drop for MockModel {
        fn drop(&mut self) {
            if let Some(ref res) = self.on_drop_residency {
                // Strictly proves the current thread does NOT hold `state_mu` during `M::drop`.
                res.assert_not_held_by_current_thread();
                let _ = res.current_stage();
                let _ = res.resident_count();
            }
            if let Some(ref gate) = self.drop_gate {
                if gate.armed.swap(false, Ordering::SeqCst) {
                    gate.entered.wait();
                    gate.proceed.wait();
                    gate.finished.store(true, Ordering::SeqCst);
                }
            }
            self.tracker
                .events
                .lock()
                .unwrap()
                .push(Event::Drop(self.stage, self.id));
            {
                let mut by_stage = self.tracker.live_by_stage.lock().unwrap();
                let slot = &mut by_stage[self.stage as usize];
                assert!(*slot > 0, "drop without matching open");
                *slot -= 1;
            }
            self.tracker.live.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn key(name: &str, func: Option<&str>) -> CoreMlModelKey {
        CoreMlModelKey::new(PathBuf::from(format!("{name}.mlmodelc")), func)
    }

    #[test]
    fn mutual_exclusion_and_drop_before_open_across_full_lifecycle() {
        let residency = Arc::new(StageResidency::<MockModel>::new());
        let tracker = Tracker::new();

        type PhaseSpec<'a> = (CoreMlStage, &'a [(&'a str, Option<&'a str>)]);
        let phases: &[PhaseSpec<'_>] = &[
            (CoreMlStage::Text, &[("prompt0", None), ("lyrics0", None)]),
            (
                CoreMlStage::Lm,
                &[
                    ("music0", Some("verify_8")),
                    ("music1", Some("verify_8")),
                    ("dspark_draft", None),
                ],
            ),
            (
                CoreMlStage::Dit,
                &[
                    ("front_cond", None),
                    ("dit0_a", None),
                    ("dit0_b", None),
                    ("tail", None),
                ],
            ),
            (CoreMlStage::VocoderFront, &[("vocoder_256_a", None)]),
            (CoreMlStage::VocoderTail, &[("vocoder_256_b", None)]),
        ];

        for (stage, items) in phases {
            for (name, func) in *items {
                let k = key(name, *func);
                let _lease = residency
                    .acquire(
                        *stage,
                        &k,
                        || {
                            Ok((
                                tracker.open_with_hooks(*stage, Arc::clone(&residency), None),
                                (),
                            ))
                        },
                        |()| {
                            assert!(residency.is_unlocked_for_test());
                            assert_eq!(residency.current_stage(), *stage);
                        },
                    )
                    .unwrap();
            }
            assert_eq!(residency.current_stage(), *stage);
            assert_eq!(residency.resident_count(), items.len());
            assert_eq!(tracker.live(), items.len());
        }

        residency.clear();
        assert_eq!(residency.current_stage(), CoreMlStage::Idle);
        assert_eq!(residency.resident_count(), 0);
        assert_eq!(tracker.live(), 0);

        // Verify strictly NO overlap between different stages and every old stage Drop precedes
        // the next stage Open.
        let mut live_by_stage: HashMap<CoreMlStage, usize> = HashMap::new();
        for ev in tracker.events() {
            match ev {
                Event::Open(stage, _id) => {
                    for (&other_stage, &count) in &live_by_stage {
                        if other_stage != stage {
                            assert_eq!(
                                count, 0,
                                "stage {stage:?} opened while {count} handles of {other_stage:?} were still live"
                            );
                        }
                    }
                    *live_by_stage.entry(stage).or_insert(0) += 1;
                }
                Event::Drop(stage, _id) => {
                    let count = live_by_stage.get_mut(&stage).expect("drop without open");
                    assert!(*count > 0);
                    *count -= 1;
                }
            }
        }
        assert!(live_by_stage.values().all(|&c| c == 0));
    }

    #[test]
    fn same_stage_reuse_opens_each_key_exactly_once() {
        let residency = Arc::new(StageResidency::<MockModel>::new());
        let tracker = Tracker::new();

        let dit_keys: Vec<_> = ["dit0_a", "dit0_b", "dit1_a", "dit1_b", "dit2_a", "dit2_b"]
            .into_iter()
            .map(|n| key(n, None))
            .collect();

        let mut opens = 0usize;
        for _step in 0..8 {
            for k in &dit_keys {
                let _m = residency
                    .acquire(
                        CoreMlStage::Dit,
                        k,
                        || {
                            opens += 1;
                            Ok((tracker.open(CoreMlStage::Dit, &residency), ()))
                        },
                        |()| {},
                    )
                    .unwrap();
            }
        }
        assert_eq!(opens, dit_keys.len());
        assert_eq!(residency.resident_count(), dit_keys.len());
        assert_eq!(tracker.live(), dit_keys.len());

        let lm_keys = [key("music0", Some("verify_8")), key("music1", Some("verify_8"))];
        let mut lm_opens = 0usize;
        for _tok in 0..16 {
            for k in &lm_keys {
                let _m = residency
                    .acquire(
                        CoreMlStage::Lm,
                        k,
                        || {
                            lm_opens += 1;
                            Ok((tracker.open(CoreMlStage::Lm, &residency), ()))
                        },
                        |()| {},
                    )
                    .unwrap();
            }
        }
        assert_eq!(lm_opens, lm_keys.len());
        assert_eq!(residency.resident_count(), lm_keys.len());
        assert_eq!(tracker.live(), lm_keys.len());

        residency.clear();
        assert_eq!(tracker.live(), 0);
    }

    #[test]
    fn raii_guard_releases_on_ok_and_err_for_all_vocoder_stages() {
        let residency = Arc::new(StageResidency::<MockModel>::new());
        let tracker = Tracker::new();

        // Two-shard Ok path: VocoderFront drops before VocoderTail opens, then VocoderTail drops.
        {
            let _front_guard = StageReleaseGuard::new(&residency, CoreMlStage::VocoderFront);
            let _front = residency
                .acquire(
                    CoreMlStage::VocoderFront,
                    &key("vocoder_256_a", None),
                    || Ok((tracker.open(CoreMlStage::VocoderFront, &residency), ())),
                    |()| {},
                )
                .unwrap();
            assert_eq!(tracker.live(), 1);
            assert_eq!(residency.current_stage(), CoreMlStage::VocoderFront);
        }
        assert_eq!(tracker.live(), 0);
        assert_eq!(residency.current_stage(), CoreMlStage::Idle);

        {
            let _tail_guard = StageReleaseGuard::new(&residency, CoreMlStage::VocoderTail);
            let _tail = residency
                .acquire(
                    CoreMlStage::VocoderTail,
                    &key("vocoder_256_b", None),
                    || Ok((tracker.open(CoreMlStage::VocoderTail, &residency), ())),
                    |()| {},
                )
                .unwrap();
            assert_eq!(tracker.live(), 1);
            for _strip in 0..16 {
                let _reused = residency
                    .acquire(
                        CoreMlStage::VocoderTail,
                        &key("vocoder_256_b", None),
                        || panic!("tail must be reused across all 16 strips"),
                        |()| {},
                    )
                    .unwrap();
            }
        }
        assert_eq!(tracker.live(), 0);
        assert_eq!(residency.current_stage(), CoreMlStage::Idle);

        // Two-shard Err mid-strip releases VocoderTail to Idle.
        let strip_res: Result<(), TtsError> = (|| {
            let _tail_guard = StageReleaseGuard::new(&residency, CoreMlStage::VocoderTail);
            let _tail = residency.acquire(
                CoreMlStage::VocoderTail,
                &key("vocoder_256_b", None),
                || Ok((tracker.open(CoreMlStage::VocoderTail, &residency), ())),
                |()| {},
            )?;
            Err(TtsError::Internal("strip 7 non-finite".into()))
        })();
        assert!(strip_res.is_err());
        assert_eq!(tracker.live(), 0);
        assert_eq!(residency.current_stage(), CoreMlStage::Idle);

        // VocoderMono & Vocoder128: Ok path, Err-after-acquire path, and open-failure path.
        for stage in [CoreMlStage::VocoderMono, CoreMlStage::Vocoder128] {
            // Ok path
            {
                let _g = StageReleaseGuard::new(&residency, stage);
                let _m = residency
                    .acquire(
                        stage,
                        &key("voc_ok", None),
                        || Ok((tracker.open(stage, &residency), ())),
                        |()| {},
                    )
                    .unwrap();
                assert_eq!(residency.current_stage(), stage);
                assert_eq!(tracker.live(), 1);
            }
            assert_eq!(residency.current_stage(), CoreMlStage::Idle);
            assert_eq!(tracker.live(), 0);

            // Err after successful acquire
            let err_after: Result<(), TtsError> = (|| {
                let _g = StageReleaseGuard::new(&residency, stage);
                let _m = residency.acquire(
                    stage,
                    &key("voc_err_after", None),
                    || Ok((tracker.open(stage, &residency), ())),
                    |()| {},
                )?;
                Err(TtsError::Internal("predict failed".into()))
            })();
            assert!(err_after.is_err());
            assert_eq!(residency.current_stage(), CoreMlStage::Idle);
            assert_eq!(tracker.live(), 0);

            // Open failure
            let mut ran_effect = false;
            let err = residency.acquire(
                stage,
                &key("voc_fail", None),
                || Err::<(MockModel, ()), _>(TtsError::Internal("open boom".into())),
                |()| ran_effect = true,
            );
            assert!(err.is_err());
            assert!(!ran_effect);
            assert_eq!(residency.current_stage(), CoreMlStage::Idle);
            assert_eq!(tracker.live(), 0);
        }

        // Strict drop-before-open ordering check for VocoderFront -> VocoderTail.
        let evs = tracker.events();
        let front_drop_idx = evs
            .iter()
            .position(|e| matches!(e, Event::Drop(CoreMlStage::VocoderFront, _)))
            .expect("front drop");
        let tail_open_idx = evs
            .iter()
            .position(|e| matches!(e, Event::Open(CoreMlStage::VocoderTail, _)))
            .expect("tail open");
        assert!(
            front_drop_idx < tail_open_idx,
            "VocoderFront must drop strictly before VocoderTail opens: {evs:?}"
        );
    }

    #[test]
    fn acquire_blocks_across_stages_while_lease_held_or_mid_drop() {
        let residency = Arc::new(StageResidency::<MockModel>::new());
        let tracker = Tracker::new();

        // (a) Thread A holds a VocoderFront StagedModelLease; Thread B calling acquire(VocoderTail)
        // must block until Thread A drops its lease (and MockModel::drop finishes).
        let front_lease = residency
            .acquire(
                CoreMlStage::VocoderFront,
                &key("vocoder_256_a", None),
                || {
                    Ok((
                        tracker.open_with_hooks(
                            CoreMlStage::VocoderFront,
                            Arc::clone(&residency),
                            None,
                        ),
                        (),
                    ))
                },
                |()| {},
            )
            .unwrap();

        let tail_opened = Arc::new(AtomicBool::new(false));
        let res_b = Arc::clone(&residency);
        let tr_b = Arc::clone(&tracker);
        let opened_b = Arc::clone(&tail_opened);
        let th_b = thread::spawn(move || {
            let _tail_lease = res_b
                .acquire(
                    CoreMlStage::VocoderTail,
                    &key("vocoder_256_b", None),
                    || {
                        opened_b.store(true, Ordering::SeqCst);
                        Ok((
                            tr_b.open_with_hooks(CoreMlStage::VocoderTail, Arc::clone(&res_b), None),
                            (),
                        ))
                    },
                    |()| {},
                )
                .unwrap();
        });

        residency.wait_for_waiters_for_test(1);
        assert!(
            !tail_opened.load(Ordering::SeqCst),
            "VocoderTail must NOT open while VocoderFront lease is still held"
        );
        drop(front_lease);
        th_b.join().unwrap();
        assert!(tail_opened.load(Ordering::SeqCst));
        residency.clear();
        assert_eq!(tracker.live(), 0);

        // (b) Thread A is paused mid-drop inside release_stage(VocoderFront); Thread B calling
        // acquire(VocoderTail) must block until MockModel::drop finishes AND state_mu must stay
        // unlocked during MockModel::drop.
        let gate = DropGate::new();
        {
            let _front = residency
                .acquire(
                    CoreMlStage::VocoderFront,
                    &key("vocoder_256_a", None),
                    || {
                        Ok((
                            tracker.open_with_hooks(
                                CoreMlStage::VocoderFront,
                                Arc::clone(&residency),
                                Some(Arc::clone(&gate)),
                            ),
                            (),
                        ))
                    },
                    |()| {},
                )
                .unwrap();
        }
        assert_eq!(tracker.live(), 1);

        let res_rel = Arc::clone(&residency);
        let th_rel = thread::spawn(move || {
            res_rel.release_stage(CoreMlStage::VocoderFront);
        });
        gate.entered.wait();
        assert!(
            residency.is_unlocked_for_test(),
            "state_mu must NOT be held while release_stage drops detached handle"
        );

        let tail2_opened = Arc::new(AtomicBool::new(false));
        let res_b2 = Arc::clone(&residency);
        let tr_b2 = Arc::clone(&tracker);
        let opened_b2 = Arc::clone(&tail2_opened);
        let gate_check = Arc::clone(&gate);
        let th_b2 = thread::spawn(move || {
            let _tail_lease = res_b2
                .acquire(
                    CoreMlStage::VocoderTail,
                    &key("vocoder_256_b", None),
                    || {
                        assert!(
                            gate_check.finished.load(Ordering::SeqCst),
                            "VocoderTail opened before VocoderFront::drop finished"
                        );
                        opened_b2.store(true, Ordering::SeqCst);
                        Ok((
                            tr_b2.open_with_hooks(
                                CoreMlStage::VocoderTail,
                                Arc::clone(&res_b2),
                                None,
                            ),
                            (),
                        ))
                    },
                    |()| {},
                )
                .unwrap();
        });

        residency.wait_for_waiters_for_test(1);
        assert!(
            !tail2_opened.load(Ordering::SeqCst),
            "VocoderTail must NOT open while VocoderFront is mid-drop"
        );
        gate.proceed.wait();
        th_rel.join().unwrap();
        th_b2.join().unwrap();
        assert!(tail2_opened.load(Ordering::SeqCst));
        residency.clear();
        assert_eq!(tracker.live(), 0);
    }

    #[test]
    fn acquire_rejects_idle_and_recovers_after_open_panic() {
        let residency = Arc::new(StageResidency::<MockModel>::new());
        let tracker = Tracker::new();

        let mut called = false;
        let err = residency.acquire(
            CoreMlStage::Idle,
            &key("music0", None),
            || {
                called = true;
                Err::<(MockModel, ()), _>(TtsError::Internal("should not run".into()))
            },
            |()| {},
        );
        assert!(matches!(err, Err(TtsError::InvalidArgument(_))));
        assert!(!called);

        // Simulated panic inside `open_fn` must clear `opening = false` via OpeningGuard.
        let res_p = Arc::clone(&residency);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = res_p.acquire(
                CoreMlStage::Lm,
                &key("music0", None),
                || -> Result<(MockModel, ()), TtsError> { panic!("open panic") },
                |()| {},
            );
        }));
        assert!(panicked.is_err());

        // Subsequent acquire must succeed cleanly without hanging.
        let lease = residency
            .acquire(
                CoreMlStage::Dit,
                &key("dit0_a", None),
                || Ok((tracker.open(CoreMlStage::Dit, &residency), ())),
                |()| {},
            )
            .unwrap();
        assert_eq!(residency.current_stage(), CoreMlStage::Dit);
        drop(lease);
        residency.clear();
        assert_eq!(tracker.live(), 0);
    }

    #[test]
    fn reentrant_acquire_in_callbacks_and_drop_fails_fast() {
        let residency = Arc::new(StageResidency::<MockModel>::new());
        let tracker = Tracker::new();

        // (a) `open_fn` re-entering `acquire` must return Err immediately without self-waiting.
        let res_open = Arc::clone(&residency);
        let open_err = residency.acquire(
            CoreMlStage::Lm,
            &key("music0", None),
            || {
                let nested = res_open.acquire(
                    CoreMlStage::Dit,
                    &key("dit0_a", None),
                    || panic!("nested open_fn must never run"),
                    |()| {},
                );
                assert!(
                    nested.is_err(),
                    "re-entrant acquire inside open_fn must fail fast"
                );
                Ok((tracker.open(CoreMlStage::Lm, &res_open), ()))
            },
            |()| {},
        );
        assert!(open_err.is_ok());
        drop(open_err);

        // (b) `after_unlock` cross-stage re-entering `acquire` must return Err immediately.
        let res_after = Arc::clone(&residency);
        let lease = residency
            .acquire(
                CoreMlStage::Dit,
                &key("dit0_a", None),
                || Ok((tracker.open(CoreMlStage::Dit, &res_after), ())),
                |()| {
                    let nested = res_after.acquire(
                        CoreMlStage::VocoderFront,
                        &key("vocoder_256_a", None),
                        || panic!("nested open_fn must never run"),
                        |()| {},
                    );
                    assert!(
                        nested.is_err(),
                        "re-entrant acquire inside after_unlock must fail fast"
                    );
                },
            )
            .unwrap();
        drop(lease);
        residency.clear();
        assert_eq!(tracker.live(), 0);

        // (c) `Drop` re-entering `acquire` must return Err immediately without deadlocking.
        struct ReentrantDropModel {
            residency: Arc<StageResidency<ReentrantDropModel>>,
            saw_err: Arc<AtomicBool>,
        }
        impl Drop for ReentrantDropModel {
            fn drop(&mut self) {
                let nested = self.residency.acquire(
                    CoreMlStage::VocoderTail,
                    &key("vocoder_256_b", None),
                    || panic!("nested open_fn must never run inside Drop"),
                    |()| {},
                );
                self.saw_err.store(nested.is_err(), Ordering::SeqCst);
            }
        }
        let rd_res = Arc::new(StageResidency::<ReentrantDropModel>::new());
        let saw_err = Arc::new(AtomicBool::new(false));
        let rd_lease = rd_res
            .acquire(
                CoreMlStage::VocoderFront,
                &key("vocoder_256_a", None),
                || {
                    Ok((
                        ReentrantDropModel {
                            residency: Arc::clone(&rd_res),
                            saw_err: Arc::clone(&saw_err),
                        },
                        (),
                    ))
                },
                |()| {},
            )
            .unwrap();
        rd_res.release_stage(CoreMlStage::VocoderFront);
        drop(rd_lease);
        assert!(
            saw_err.load(Ordering::SeqCst),
            "re-entrant acquire inside Model::drop must fail fast"
        );
        assert_eq!(rd_res.in_use_count_for_test(), 0);
    }

    #[test]
    fn panic_in_after_unlock_or_final_drop_restores_in_use_and_unblocks_next_stage() {
        // (a) Panic inside `after_unlock` unwinds `lease` and restores `in_use == 0`.
        let residency = Arc::new(StageResidency::<MockModel>::new());
        let tracker = Tracker::new();
        let res_a = Arc::clone(&residency);
        let tr_a = Arc::clone(&tracker);
        let panicked_after = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = res_a.acquire(
                CoreMlStage::Lm,
                &key("music0", None),
                || Ok((tr_a.open(CoreMlStage::Lm, &res_a), ())),
                |()| panic!("telemetry panic in after_unlock"),
            );
        }));
        assert!(panicked_after.is_err());
        assert_eq!(residency.in_use_count_for_test(), 0);

        let next = residency
            .acquire(
                CoreMlStage::Dit,
                &key("dit0_a", None),
                || Ok((tracker.open(CoreMlStage::Dit, &residency), ())),
                |()| {},
            )
            .unwrap();
        assert_eq!(residency.current_stage(), CoreMlStage::Dit);
        drop(next);
        residency.clear();
        assert_eq!(tracker.live(), 0);
        assert_eq!(residency.in_use_count_for_test(), 0);

        // (b) Panic inside `M::drop` (last ref drop) restores `in_use == 0` via InUseGuard.
        struct PanicDropModel {
            panic_now: bool,
        }
        impl Drop for PanicDropModel {
            fn drop(&mut self) {
                if self.panic_now {
                    panic!("model drop panic");
                }
            }
        }
        let pd_res = Arc::new(StageResidency::<PanicDropModel>::new());
        let lease = pd_res
            .acquire(
                CoreMlStage::VocoderFront,
                &key("vocoder_256_a", None),
                || Ok((PanicDropModel { panic_now: true }, ())),
                |()| {},
            )
            .unwrap();
        // Detach cache copy so dropping `lease` executes the final `PanicDropModel::drop`.
        pd_res.release_stage(CoreMlStage::VocoderFront);
        let panicked_drop = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(lease);
        }));
        assert!(panicked_drop.is_err());
        assert_eq!(pd_res.in_use_count_for_test(), 0);
        assert_eq!(pd_res.current_stage(), CoreMlStage::Idle);

        let next_pd = pd_res
            .acquire(
                CoreMlStage::VocoderTail,
                &key("vocoder_256_b", None),
                || Ok((PanicDropModel { panic_now: false }, ())),
                |()| {},
            )
            .unwrap();
        assert_eq!(pd_res.current_stage(), CoreMlStage::VocoderTail);
        drop(next_pd);
        pd_res.clear();
        assert_eq!(pd_res.in_use_count_for_test(), 0);
    }

    #[test]
    fn evict_keys_drops_outside_lock_and_prevents_stale_cache_on_concurrent_open() {
        let residency = Arc::new(StageResidency::<MockModel>::new());
        let tracker = Tracker::new();

        // Slow `open_fn` racing with concurrent `evict_keys`: evict returns immediately without
        // blocking, and the opened handle is returned uncached without leaking residency.
        let k1 = key("dit0_a", None);
        let entered_open = Arc::new(Barrier::new(2));
        let proceed_open = Arc::new(Barrier::new(2));

        let res_bg = Arc::clone(&residency);
        let tracker_bg = Arc::clone(&tracker);
        let k1_bg = k1.clone();
        let entered_bg = Arc::clone(&entered_open);
        let proceed_bg = Arc::clone(&proceed_open);
        let handle = thread::spawn(move || {
            let lease = res_bg
                .acquire(
                    CoreMlStage::Dit,
                    &k1_bg,
                    || {
                        assert!(res_bg.is_unlocked_for_test());
                        entered_bg.wait();
                        proceed_bg.wait();
                        Ok((
                            tracker_bg.open_with_hooks(
                                CoreMlStage::Dit,
                                Arc::clone(&res_bg),
                                None,
                            ),
                            (),
                        ))
                    },
                    |()| {
                        assert!(res_bg.is_unlocked_for_test());
                        let _ = res_bg.current_stage();
                    },
                )
                .unwrap();
            assert_eq!(res_bg.resident_count(), 0, "stale handle must NOT be cached");
            assert_eq!(res_bg.current_stage(), CoreMlStage::Idle);
            drop(lease);
        });

        entered_open.wait();
        residency.evict_keys(std::slice::from_ref(&k1));
        proceed_open.wait();
        handle.join().unwrap();

        assert_eq!(residency.resident_count(), 0);
        assert_eq!(residency.current_stage(), CoreMlStage::Idle);
        assert_eq!(tracker.live(), 0);

        // Same race with `release_stage` while `state.stage == Idle`.
        let k2 = key("vocoder_256_b", None);
        let entered2 = Arc::new(Barrier::new(2));
        let proceed2 = Arc::new(Barrier::new(2));
        let res_bg2 = Arc::clone(&residency);
        let tracker_bg2 = Arc::clone(&tracker);
        let k2_bg = k2.clone();
        let entered2_bg = Arc::clone(&entered2);
        let proceed2_bg = Arc::clone(&proceed2);
        let handle2 = thread::spawn(move || {
            let lease = res_bg2
                .acquire(
                    CoreMlStage::VocoderTail,
                    &k2_bg,
                    || {
                        entered2_bg.wait();
                        proceed2_bg.wait();
                        Ok((tracker_bg2.open(CoreMlStage::VocoderTail, &res_bg2), ()))
                    },
                    |()| {},
                )
                .unwrap();
            assert_eq!(res_bg2.resident_count(), 0, "release_stage must cancel caching");
            drop(lease);
        });
        entered2.wait();
        residency.release_stage(CoreMlStage::VocoderTail);
        proceed2.wait();
        handle2.join().unwrap();
        assert_eq!(residency.resident_count(), 0);
        assert_eq!(tracker.live(), 0);
    }

    #[test]
    fn multithreaded_stress_acquire_release_evict_no_deadlock_no_stage_overlap() {
        let residency = Arc::new(StageResidency::<MockModel>::new());
        let tracker = Tracker::new();
        let stages = [
            CoreMlStage::Text,
            CoreMlStage::Lm,
            CoreMlStage::Dit,
            CoreMlStage::VocoderFront,
            CoreMlStage::VocoderTail,
        ];
        let acquired_per_stage: Arc<[AtomicUsize; 8]> =
            Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));

        let mut threads = Vec::new();
        for tid in 0..8usize {
            let res = Arc::clone(&residency);
            let tr = Arc::clone(&tracker);
            let counts = Arc::clone(&acquired_per_stage);
            threads.push(thread::spawn(move || {
                for cycle in 0..32usize {
                    // Use independent index expressions so EVERY stage exercises acquire, evict,
                    // and release_stage (no `% 5` correlation bug).
                    let stage = stages[(tid * 2 + cycle) % stages.len()];
                    let action = (tid * 3 + cycle / stages.len() + cycle * 2) % 5;
                    let k = key(&format!("sg_{}", (tid + cycle) % 4), Some("fn"));
                    match action {
                        0..=2 => {
                            let _guard = (stage == CoreMlStage::VocoderFront
                                || stage == CoreMlStage::VocoderTail)
                                .then(|| StageReleaseGuard::new(&res, stage));
                            let lease = res
                                .acquire(
                                    stage,
                                    &k,
                                    || {
                                        if cycle % 7 == 0 {
                                            thread::sleep(Duration::from_micros(50));
                                        }
                                        Ok((
                                            tr.open_with_hooks(stage, Arc::clone(&res), None),
                                            (),
                                        ))
                                    },
                                    |()| {
                                        res.assert_not_held_by_current_thread();
                                        let _ = res.current_stage();
                                    },
                                )
                                .unwrap();
                            counts[stage as usize].fetch_add(1, Ordering::Relaxed);
                            drop(lease);
                        }
                        3 => res.evict_keys(&[k]),
                        _ => res.release_stage(stage),
                    }
                }
            }));
        }
        for t in threads {
            t.join().unwrap();
        }
        residency.clear();
        assert_eq!(residency.current_stage(), CoreMlStage::Idle);
        assert_eq!(residency.resident_count(), 0);
        assert_eq!(tracker.live(), 0);
        for stage in stages {
            assert!(
                acquired_per_stage[stage as usize].load(Ordering::Relaxed) > 0,
                "stress test must exercise acquire for {stage:?}"
            );
        }
    }
}
