//! Unified, mutually-exclusive stage-scoped CoreML residency coordinator.
//!
//! Ensures `initModel` opens zero [`CoreMlModel`] handles and that ACE Music stages
//! (`Text`, `Lm`, `Dit`, `VocoderFront`, `VocoderTail`, `VocoderMono`, `Vocoder128`) never
//! overlap in RAM on any Apple device (single unconditional path — no RAM-tier branching).
//!
//! ## Lock Hierarchy (strictly acyclic)
//!
//! `open_mu` -> `state_mu`
//!
//! - `state_mu` is NEVER held across `open_fn()`, `predict()`, `drop(M)`, or telemetry emission.
//! - `release_stage()`, `evict_keys()`, and `clear()` (safe to call from `Drop`) ONLY acquire
//!   `state_mu`, never `open_mu`, making cyclic lock deadlock impossible.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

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
    generation: u64,
    models: HashMap<CoreMlModelKey, Arc<M>>,
}

impl<M> Default for StageState<M> {
    fn default() -> Self {
        Self {
            stage: CoreMlStage::Idle,
            generation: 0,
            models: HashMap::new(),
        }
    }
}

/// Generic stage-scoped residency cache for CoreML model handles (generic over `M` so full
/// ordering, concurrency, and `Drop` tests run on Linux without Apple hardware).
pub struct StageResidency<M> {
    open_mu: Mutex<()>,
    state_mu: Mutex<StageState<M>>,
}

impl<M> Default for StageResidency<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M> StageResidency<M> {
    pub fn new() -> Self {
        Self {
            open_mu: Mutex::new(()),
            state_mu: Mutex::new(StageState::default()),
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

    /// Acquire a model handle for `(stage, key)`, evicting and dropping any previous stage's
    /// handles strictly outside `state_mu` and strictly before invoking `open_fn`.
    ///
    /// `after_unlock` executes strictly after releasing both `state_mu` and `open_mu`.
    pub fn acquire<S>(
        &self,
        stage: CoreMlStage,
        key: &CoreMlModelKey,
        open_fn: impl FnOnce() -> Result<(M, S), TtsError>,
        after_unlock: impl FnOnce(S),
    ) -> Result<Arc<M>, TtsError> {
        if stage == CoreMlStage::Idle {
            return Err(TtsError::InvalidArgument(
                "CoreML StageResidency::acquire rejected CoreMlStage::Idle".into(),
            ));
        }

        // Fast path: short lock `state_mu` only.
        {
            let state = self
                .state_mu
                .lock()
                .map_err(|_| TtsError::Internal("CoreML residency state lock poisoned".into()))?;
            if state.stage == stage {
                if let Some(arc) = state.models.get(key) {
                    return Ok(Arc::clone(arc));
                }
            }
        }

        // Slow path: `open_mu` -> short lock `state_mu`.
        let open_guard = self
            .open_mu
            .lock()
            .map_err(|_| TtsError::Internal("CoreML residency open lock poisoned".into()))?;

        let (evicted, expected_gen) = {
            let mut state = self
                .state_mu
                .lock()
                .map_err(|_| TtsError::Internal("CoreML residency state lock poisoned".into()))?;
            if state.stage == stage {
                if let Some(arc) = state.models.get(key) {
                    return Ok(Arc::clone(arc));
                }
            }
            let detached = if state.stage != stage {
                let old: Vec<Arc<M>> = state.models.drain().map(|(_, v)| v).collect();
                state.stage = CoreMlStage::Idle;
                state.generation = state.generation.wrapping_add(1);
                old
            } else {
                Vec::new()
            };
            (detached, state.generation)
        };

        // Drop previous stage handles strictly outside `state_mu` BEFORE opening the new model.
        drop(evicted);

        let (model, side_effect) = open_fn()?;
        let arc = Arc::new(model);

        {
            let mut state = self
                .state_mu
                .lock()
                .map_err(|_| TtsError::Internal("CoreML residency state lock poisoned".into()))?;
            // Only cache if no concurrent `release_stage` / `evict_keys` / `clear` invalidated
            // this snapshot while `open_fn` was running.
            if state.generation == expected_gen {
                state.stage = stage;
                state.models.insert(key.clone(), Arc::clone(&arc));
            }
        }

        drop(open_guard);

        // Run side effects (e.g. `coreml_open` telemetry) strictly outside all locks.
        after_unlock(side_effect);
        Ok(arc)
    }

    /// Release all cached handles if the current stage matches `stage` (also bumps `generation`
    /// when `Idle` so a concurrent in-flight `acquire` cannot repopulate stale residency).
    ///
    /// Safe to call from `Drop`: never acquires `open_mu` and drops detached handles outside
    /// `state_mu`.
    pub fn release_stage(&self, stage: CoreMlStage) {
        if stage == CoreMlStage::Idle {
            return;
        }
        let detached: Vec<Arc<M>> = {
            let mut state = self.state_mu.lock().unwrap_or_else(|p| p.into_inner());
            if state.stage == stage {
                state.generation = state.generation.wrapping_add(1);
                state.stage = CoreMlStage::Idle;
                state.models.drain().map(|(_, v)| v).collect()
            } else if state.stage == CoreMlStage::Idle {
                state.generation = state.generation.wrapping_add(1);
                Vec::new()
            } else {
                Vec::new()
            }
        };
        drop(detached);
    }

    /// Evict specific model keys and invalidate any in-flight `acquire` snapshot.
    ///
    /// Safe to call from `Drop`: never acquires `open_mu` and drops detached handles outside
    /// `state_mu`.
    pub fn evict_keys(&self, keys: &[CoreMlModelKey]) {
        if keys.is_empty() {
            return;
        }
        let detached: Vec<Arc<M>> = {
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
            out
        };
        drop(detached);
    }

    /// Release all cached handles and transition unconditionally to [`CoreMlStage::Idle`].
    ///
    /// Safe to call from `Drop`: never acquires `open_mu` and drops detached handles outside
    /// `state_mu`.
    pub fn clear(&self) {
        let detached: Vec<Arc<M>> = {
            let mut state = self.state_mu.lock().unwrap_or_else(|p| p.into_inner());
            state.generation = state.generation.wrapping_add(1);
            state.stage = CoreMlStage::Idle;
            state.models.drain().map(|(_, v)| v).collect()
        };
        drop(detached);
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

    pub(crate) fn acquire(&self) -> Result<Arc<CoreMlModel>, TtsError> {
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
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;
    use std::thread;
    use std::time::Duration;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Event {
        Open(CoreMlStage, usize),
        Drop(CoreMlStage, usize),
    }

    struct Tracker {
        next_id: AtomicUsize,
        live: AtomicUsize,
        max_live_single_stage_transition: AtomicUsize,
        events: Mutex<Vec<Event>>,
    }

    impl Tracker {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                next_id: AtomicUsize::new(1),
                live: AtomicUsize::new(0),
                max_live_single_stage_transition: AtomicUsize::new(0),
                events: Mutex::new(Vec::new()),
            })
        }

        fn open(self: &Arc<Self>, stage: CoreMlStage) -> MockModel {
            let id = self.next_id.fetch_add(1, Ordering::SeqCst);
            let now = self.live.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_live_single_stage_transition
                .fetch_max(now, Ordering::SeqCst);
            self.events.lock().unwrap().push(Event::Open(stage, id));
            MockModel {
                stage,
                id,
                tracker: Arc::clone(self),
                on_drop_residency: None,
            }
        }

        fn open_with_reentrant_drop(
            self: &Arc<Self>,
            stage: CoreMlStage,
            residency: Arc<StageResidency<MockModel>>,
        ) -> MockModel {
            let mut m = self.open(stage);
            m.on_drop_residency = Some(residency);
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
    }

    impl Drop for MockModel {
        fn drop(&mut self) {
            if let Some(ref res) = self.on_drop_residency {
                // Would deadlock immediately if `state_mu` were held across `drop(M)`.
                let _ = res.current_stage();
                let _ = res.resident_count();
            }
            self.tracker.events.lock().unwrap().push(Event::Drop(self.stage, self.id));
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

        // Simulate Text -> Lm -> Dit -> VocoderFront -> VocoderTail -> Idle.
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
                let _h = residency
                    .acquire(
                        *stage,
                        &k,
                        || Ok((tracker.open(*stage), ())),
                        |()| {
                            // Verify `after_unlock` runs outside locks.
                            assert_eq!(residency.current_stage(), *stage);
                        },
                    )
                    .unwrap();
                // Drop caller `Arc` before moving to next item/stage (matching sequential run).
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
        let residency = StageResidency::<MockModel>::new();
        let tracker = Tracker::new();

        let dit_keys: Vec<_> = ["dit0_a", "dit0_b", "dit1_a", "dit1_b", "dit2_a", "dit2_b"]
            .into_iter()
            .map(|n| key(n, None))
            .collect();

        // 8 Euler steps across 6 DiT shards.
        let mut opens = 0usize;
        for _step in 0..8 {
            for k in &dit_keys {
                let _m = residency
                    .acquire(
                        CoreMlStage::Dit,
                        k,
                        || {
                            opens += 1;
                            Ok((tracker.open(CoreMlStage::Dit), ()))
                        },
                        |()| {},
                    )
                    .unwrap();
            }
        }
        assert_eq!(opens, dit_keys.len());
        assert_eq!(residency.resident_count(), dit_keys.len());
        assert_eq!(tracker.live(), dit_keys.len());

        // Repeated LM verify_8 calls reuse cached handles.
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
                            Ok((tracker.open(CoreMlStage::Lm), ()))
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
    fn raii_guard_releases_on_ok_and_err_for_vocoder_stages() {
        let residency = StageResidency::<MockModel>::new();
        let tracker = Tracker::new();

        // Two-shard Ok path: VocoderFront drops before VocoderTail opens, then VocoderTail drops.
        {
            let _front_guard = StageReleaseGuard::new(&residency, CoreMlStage::VocoderFront);
            let _front = residency
                .acquire(
                    CoreMlStage::VocoderFront,
                    &key("vocoder_256_a", None),
                    || Ok((tracker.open(CoreMlStage::VocoderFront), ())),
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
                    || Ok((tracker.open(CoreMlStage::VocoderTail), ())),
                    |()| {},
                )
                .unwrap();
            assert_eq!(tracker.live(), 1);
            // Simulate 16 strips reusing the same handle.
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
                || Ok((tracker.open(CoreMlStage::VocoderTail), ())),
                |()| {},
            )?;
            Err(TtsError::Internal("strip 7 non-finite".into()))
        })();
        assert!(strip_res.is_err());
        assert_eq!(tracker.live(), 0);
        assert_eq!(residency.current_stage(), CoreMlStage::Idle);

        // VocoderMono & Vocoder128 release on both Ok and Err, and open failure stays Idle.
        for stage in [CoreMlStage::VocoderMono, CoreMlStage::Vocoder128] {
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
    fn acquire_rejects_idle_stage() {
        let residency = StageResidency::<MockModel>::new();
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
    }

    #[test]
    fn evict_keys_drops_outside_lock_and_prevents_stale_cache_on_concurrent_open() {
        let residency = Arc::new(StageResidency::<MockModel>::new());
        let tracker = Tracker::new();

        // First verify Drop re-entering `residency` does not deadlock.
        let k0 = key("music0", Some("verify_8"));
        let h0 = residency
            .acquire(
                CoreMlStage::Lm,
                &k0,
                || {
                    Ok((
                        tracker.open_with_reentrant_drop(CoreMlStage::Lm, Arc::clone(&residency)),
                        (),
                    ))
                },
                |()| {},
            )
            .unwrap();
        drop(h0);
        residency.evict_keys(std::slice::from_ref(&k0));
        assert_eq!(residency.current_stage(), CoreMlStage::Idle);
        assert_eq!(residency.resident_count(), 0);
        assert_eq!(tracker.live(), 0);

        // Now hold a thread inside a slow `open_fn` while calling `evict_keys` concurrently.
        let k1 = key("dit0_a", None);
        let entered_open = Arc::new(Barrier::new(2));
        let proceed_open = Arc::new(Barrier::new(2));

        let res_bg = Arc::clone(&residency);
        let tracker_bg = Arc::clone(&tracker);
        let k1_bg = k1.clone();
        let entered_bg = Arc::clone(&entered_open);
        let proceed_bg = Arc::clone(&proceed_open);
        let handle = thread::spawn(move || {
            let model = res_bg
                .acquire(
                    CoreMlStage::Dit,
                    &k1_bg,
                    || {
                        entered_bg.wait();
                        proceed_bg.wait();
                        Ok((
                            tracker_bg.open_with_reentrant_drop(CoreMlStage::Dit, Arc::clone(&res_bg)),
                            (),
                        ))
                    },
                    |()| {
                        // `after_unlock` must be able to call `current_stage` / `release_stage`
                        // without deadlocking (neither `open_mu` nor `state_mu` is held).
                        let _ = res_bg.current_stage();
                    },
                )
                .unwrap();
            assert_eq!(res_bg.resident_count(), 0, "stale handle must NOT be cached");
            assert_eq!(res_bg.current_stage(), CoreMlStage::Idle);
            drop(model);
        });

        entered_open.wait();
        // Must return immediately without blocking on `open_mu`.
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
            let m = res_bg2
                .acquire(
                    CoreMlStage::VocoderTail,
                    &k2_bg,
                    || {
                        entered2_bg.wait();
                        proceed2_bg.wait();
                        Ok((tracker_bg2.open(CoreMlStage::VocoderTail), ()))
                    },
                    |()| {},
                )
                .unwrap();
            assert_eq!(res_bg2.resident_count(), 0, "release_stage must cancel caching");
            drop(m);
        });
        entered2.wait();
        residency.release_stage(CoreMlStage::VocoderTail);
        proceed2.wait();
        handle2.join().unwrap();
        assert_eq!(residency.resident_count(), 0);
        assert_eq!(tracker.live(), 0);
    }

    #[test]
    fn multithreaded_stress_acquire_release_evict_no_deadlock_zero_leaks() {
        let residency = Arc::new(StageResidency::<MockModel>::new());
        let tracker = Tracker::new();
        let stages = [
            CoreMlStage::Text,
            CoreMlStage::Lm,
            CoreMlStage::Dit,
            CoreMlStage::VocoderFront,
            CoreMlStage::VocoderTail,
        ];

        let mut threads = Vec::new();
        for tid in 0..8usize {
            let res = Arc::clone(&residency);
            let tr = Arc::clone(&tracker);
            threads.push(thread::spawn(move || {
                for cycle in 0..32usize {
                    let stage = stages[(tid + cycle) % stages.len()];
                    let k = key(&format!("sg_{}", (tid + cycle) % 4), Some("fn"));
                    match (tid + cycle) % 5 {
                        0..=2 => {
                            let _guard = (stage == CoreMlStage::VocoderFront
                                || stage == CoreMlStage::VocoderTail)
                                .then(|| StageReleaseGuard::new(&res, stage));
                            let m = res
                                .acquire(
                                    stage,
                                    &k,
                                    || {
                                        if cycle % 7 == 0 {
                                            thread::sleep(Duration::from_micros(50));
                                        }
                                        Ok((
                                            tr.open_with_reentrant_drop(stage, Arc::clone(&res)),
                                            (),
                                        ))
                                    },
                                    |()| {
                                        let _ = res.current_stage();
                                    },
                                )
                                .unwrap();
                            drop(m);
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
    }
}
