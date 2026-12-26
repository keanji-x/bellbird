//! NPU stage gating, reentrancy protection, and dual-slot resident Flash lifecycle.

use std::{
    cell::RefCell,
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex, Weak},
    thread::ThreadId,
    time::Duration,
};
use voice_contract::{CancelToken, TtsError};
use voice_runtime::{LoadedModel, PerfHint, ResidencyState};
use crate::{
    config::{AceConfig, LM_WIDTH},
    dspark_flash,
    invalid, ExpectedRecurrent, Flash,
};
use super::AceMusicPipeline;

thread_local! {
    static ACTIVE_PIPELINES: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Covers the entire `generate_streaming_*` lifetime (including GPU drain and join) so
/// same-thread reentrancy always fails fast without blocking cross-thread NPU || GPU overlap.
pub(super) struct PipelineReentrantGuard {
    key: usize,
}

impl PipelineReentrantGuard {
    pub(super) fn enter(pipe: &AceMusicPipeline) -> Result<Self, TtsError> {
        let key = pipe as *const AceMusicPipeline as usize;
        ACTIVE_PIPELINES.with(|active| {
            let mut list = active.borrow_mut();
            if list.contains(&key) {
                return Err(TtsError::Internal(
                    "AceMusicPipeline generation already in progress".into(),
                ));
            }
            list.push(key);
            Ok(Self { key })
        })
    }
}

impl Drop for PipelineReentrantGuard {
    fn drop(&mut self) {
        ACTIVE_PIPELINES.with(|active| {
            let mut list = active.borrow_mut();
            if let Some(pos) = list.iter().rposition(|&k| k == self.key) {
                list.remove(pos);
            }
        });
    }
}

struct NpuStageState {
    holder: Option<ThreadId>,
    next_ticket: u64,
    queue: VecDeque<u64>,
}

/// Cancellable FIFO NPU stage gate allowing cross-segment NPU || GPU overlap while failing fast
/// on same-thread reentrancy and waking waiters promptly on cancellation.
pub(super) struct NpuStageGate {
    state: Mutex<NpuStageState>,
    cv: Condvar,
}

pub(super) struct NpuStageGuard<'a> {
    gate: &'a NpuStageGate,
}

impl Drop for NpuStageGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.holder = None;
        self.gate.cv.notify_all();
    }
}

impl NpuStageGate {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(NpuStageState {
                holder: None,
                next_ticket: 0,
                queue: VecDeque::new(),
            }),
            cv: Condvar::new(),
        }
    }

    pub(super) fn acquire(&self, cancel: &CancelToken) -> Result<NpuStageGuard<'_>, TtsError> {
        let me = std::thread::current().id();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.holder == Some(me) {
            return Err(TtsError::Internal(
                "AceMusicPipeline generation already in progress".into(),
            ));
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let ticket = st.next_ticket;
        st.next_ticket = st.next_ticket.wrapping_add(1);
        st.queue.push_back(ticket);
        loop {
            if st.holder == Some(me) {
                st.queue.retain(|&t| t != ticket);
                self.cv.notify_all();
                return Err(TtsError::Internal(
                    "AceMusicPipeline generation already in progress".into(),
                ));
            }
            if cancel.is_cancelled() {
                st.queue.retain(|&t| t != ticket);
                self.cv.notify_all();
                return Err(TtsError::Cancelled);
            }
            if st.holder.is_none() && st.queue.front().copied() == Some(ticket) {
                st.queue.pop_front();
                st.holder = Some(me);
                return Ok(NpuStageGuard { gate: self });
            }
            let (next, _) = self
                .cv
                .wait_timeout(st, Duration::from_millis(10))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }

    pub(super) fn try_acquire_for_park(&self) -> Result<NpuStageGuard<'_>, TtsError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.holder.is_some() {
            return Err(TtsError::Internal(
                "AceMusicPipeline NPU stage busy".into(),
            ));
        }
        st.holder = Some(std::thread::current().id());
        Ok(NpuStageGuard { gate: self })
    }

    #[cfg(test)]
    pub(super) fn is_held(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).holder.is_some()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum NpuGroupSlot {
    Lm,
    Flow,
    Dec,
}

impl NpuGroupSlot {
    fn is_lm(self) -> bool {
        matches!(self, Self::Lm)
    }
}

pub(super) enum OpenGroupError {
    Cancelled,
    Unhealthy(TtsError),
    Failed(TtsError),
}

impl OpenGroupError {
    fn into_tts_error(self) -> TtsError {
        match self {
            Self::Cancelled => TtsError::Cancelled,
            Self::Unhealthy(err) | Self::Failed(err) => err,
        }
    }
}

pub(super) type ResidentSlot = Option<(Vec<String>, Arc<Flash>)>;
pub(super) type DualFlashPair = (Arc<Flash>, Arc<Flash>);
pub(super) type TripleFlashGroup = (Arc<Flash>, Arc<Flash>, Arc<Flash>);

pub(super) struct ResidentNpuGroups {
    pub(super) lm: ResidentSlot,
    pub(super) flow: ResidentSlot,
    pub(super) dec: ResidentSlot,
    pub(super) lm_prefix_cache: Option<(Weak<Flash>, dspark_flash::PrefixPrefillCache)>,
    pub(super) dual_residency_enabled: bool,
    pub(super) triple_residency_enabled: bool,
}

impl ResidentNpuGroups {
    pub(super) fn new() -> Self {
        Self {
            lm: None,
            flow: None,
            dec: None,
            lm_prefix_cache: None,
            dual_residency_enabled: true,
            triple_residency_enabled: true,
        }
    }

    pub(super) fn park_and_drop_detached(flash: Option<Arc<Flash>>) {
        if let Some(flash) = flash {
            let _ = flash.park_npu();
        }
    }

    fn park_all(&mut self) {
        self.lm_prefix_cache = None;
        Self::park_and_drop_detached(self.lm.take().map(|(_, f)| f));
        Self::park_and_drop_detached(self.flow.take().map(|(_, f)| f));
        Self::park_and_drop_detached(self.dec.take().map(|(_, f)| f));
    }

    fn ids_match(cur: &[String], ids: &[&str]) -> bool {
        cur.len() == ids.len() && cur.iter().zip(ids).all(|(a, &b)| a == b)
    }

    #[cfg(test)]
    pub(super) fn matches(slot: &ResidentSlot, ids: &[&str]) -> bool {
        slot.as_ref().is_some_and(|(cur, f)| {
            f.residency() == ResidencyState::Active
                && f.is_healthy()
                && Self::ids_match(cur, ids)
        })
    }

    fn slot_mut(&mut self, slot: NpuGroupSlot) -> &mut ResidentSlot {
        match slot {
            NpuGroupSlot::Lm => &mut self.lm,
            NpuGroupSlot::Flow => &mut self.flow,
            NpuGroupSlot::Dec => &mut self.dec,
        }
    }

    fn slot_ref(&self, slot: NpuGroupSlot) -> &ResidentSlot {
        match slot {
            NpuGroupSlot::Lm => &self.lm,
            NpuGroupSlot::Flow => &self.flow,
            NpuGroupSlot::Dec => &self.dec,
        }
    }
}

impl Drop for ResidentNpuGroups {
    fn drop(&mut self) {
        self.park_all();
    }
}

impl AceMusicPipeline {
    fn open_group(&self, cfg: &AceConfig, ids: &[&str], initial_perf: PerfHint, cancel: &CancelToken) -> Result<Flash, TtsError> {
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let fallback_specs = crate::flash::bundle_fallback_specs(cfg)?;
        #[cfg(test)]
        if let Some(factory) = &self.backend_factory {
            let be = factory();
            cfg.verify_against_backend(be.as_ref())?;
            let exp = ExpectedRecurrent { capacity: cfg.capacity, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width()?, prefill: cfg.prefill };
            let init_perf = crate::flash::bundle_init_perf_overrides(cfg);
            return Ok(Flash::from_backend_with_specs(
                be, &self.bundle_dir, ids, initial_perf, Some(exp), cfg.flat_layout, cfg.model_fp,
                Some((self.assets.model_fp(), self.assets.dims_tuple())), Some(&fallback_specs),
            )?.with_subgraph_init_perf(init_perf).with_npu(self.npu_cap));
        }
        match &self.backend_override {
            Some(be) => {
                cfg.verify_against_backend(be.as_ref())?;
                let exp = ExpectedRecurrent { capacity: cfg.capacity, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width()?, prefill: cfg.prefill };
                let init_perf = crate::flash::bundle_init_perf_overrides(cfg);
                Ok(Flash::from_backend_with_specs(
                    be.clone(), &self.bundle_dir, ids, initial_perf, Some(exp), cfg.flat_layout, cfg.model_fp,
                    Some((self.assets.model_fp(), self.assets.dims_tuple())), Some(&fallback_specs),
                )?.with_subgraph_init_perf(init_perf).with_npu(self.npu_cap))
            }
            None => Flash::open_with_dirs_perf(&self.runtime_dir, &self.bundle_dir, ids, cfg, &self.assets, initial_perf),
        }
    }

    fn open_and_activate_checked(&self, cfg: &AceConfig, ids: &[&str], initial_perf: PerfHint, cancel: &CancelToken) -> Result<Flash, OpenGroupError> {
        if cancel.is_cancelled() { return Err(OpenGroupError::Cancelled); }
        if self.backend_override.as_ref().is_some_and(|b| b.health().is_poisoned()) {
            return Err(OpenGroupError::Unhealthy(TtsError::Internal(
                "NPU backend health is poisoned".into(),
            )));
        }
        let flash = self.open_group(cfg, ids, initial_perf, cancel).map_err(|err| match err {
            TtsError::Cancelled => OpenGroupError::Cancelled,
            other => OpenGroupError::Failed(other),
        })?;
        if cancel.is_cancelled() { return Err(OpenGroupError::Cancelled); }
        flash.activate_npu().map_err(|err| match err {
            TtsError::Cancelled => OpenGroupError::Cancelled,
            other => OpenGroupError::Failed(other),
        })?;
        if !flash.is_healthy() {
            let _ = flash.park_npu();
            return Err(OpenGroupError::Unhealthy(TtsError::Internal(
                "opened NPU backend is unhealthy".into(),
            )));
        }
        Ok(flash)
    }

    pub(super) fn evict_slot_if_same(&self, slot: NpuGroupSlot, expected: &Arc<Flash>) {
        let (detached, detached_cache) = {
            let mut guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            let is_same = guard
                .slot_ref(slot)
                .as_ref()
                .is_some_and(|(_, f)| Arc::ptr_eq(f, expected));
            if is_same {
                let dc = if slot.is_lm() {
                    guard.lm_prefix_cache.take()
                } else {
                    None
                };
                (guard.slot_mut(slot).take().map(|(_, f)| f), dc)
            } else {
                (None, None)
            }
        };
        drop(detached_cache);
        ResidentNpuGroups::park_and_drop_detached(detached);
    }

    pub(super) fn evict_unhealthy_slots(&self) {
        let (lm, flow, dec) = {
            let guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            (
                guard.lm.as_ref().map(|(_, f)| f.clone()),
                guard.flow.as_ref().map(|(_, f)| f.clone()),
                guard.dec.as_ref().map(|(_, f)| f.clone()),
            )
        };
        for (slot, handle) in [
            (NpuGroupSlot::Lm, lm),
            (NpuGroupSlot::Flow, flow),
            (NpuGroupSlot::Dec, dec),
        ] {
            if let Some(f) = handle {
                if !f.is_healthy() {
                    self.evict_slot_if_same(slot, &f);
                }
            }
        }
    }

    pub(super) fn evict_slot_and_unhealthy_other(&self, slot: NpuGroupSlot, expected: &Arc<Flash>) {
        let (detached_target, detached_cache, others) = {
            let mut guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            let is_same = guard
                .slot_ref(slot)
                .as_ref()
                .is_some_and(|(_, f)| Arc::ptr_eq(f, expected));
            let (dt, dc) = if is_same {
                let dc = if slot.is_lm() {
                    guard.lm_prefix_cache.take()
                } else {
                    None
                };
                (guard.slot_mut(slot).take().map(|(_, f)| f), dc)
            } else {
                (None, None)
            };
            let others = [NpuGroupSlot::Lm, NpuGroupSlot::Flow, NpuGroupSlot::Dec]
                .into_iter()
                .filter(|&s| s != slot)
                .filter_map(|s| guard.slot_ref(s).as_ref().map(|(_, f)| (s, f.clone())))
                .collect::<Vec<_>>();
            (dt, dc, others)
        };
        drop(detached_cache);
        ResidentNpuGroups::park_and_drop_detached(detached_target);
        for (other_slot, other_flash) in others {
            if !other_flash.is_healthy() {
                self.evict_slot_if_same(other_slot, &other_flash);
            }
        }
    }

    pub(super) fn take_lm_prefix_cache(
        &self,
        lm_flash: &Arc<Flash>,
        key: &dspark_flash::PrefixPrefillKey,
    ) -> Option<dspark_flash::PrefixPrefillCache> {
        let taken = self
            .resident
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lm_prefix_cache
            .take()?;
        let (weak, cache) = taken;
        if weak.upgrade().is_some_and(|f| Arc::ptr_eq(&f, lm_flash))
            && cache.matches_for_flash(lm_flash.instance_id(), key)
        {
            Some(cache)
        } else {
            drop(cache);
            None
        }
    }

    pub(super) fn restore_lm_prefix_cache(
        &self,
        lm_flash: &Arc<Flash>,
        cache: Option<dspark_flash::PrefixPrefillCache>,
    ) {
        let Some(cache) = cache else { return; };
        let replaced = {
            let mut guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            let still_same_lm = guard.lm.as_ref().is_some_and(|(_, f)| Arc::ptr_eq(f, lm_flash));
            if still_same_lm && lm_flash.is_healthy() {
                guard.lm_prefix_cache.replace((Arc::downgrade(lm_flash), cache))
            } else {
                Some((Weak::new(), cache))
            }
        };
        drop(replaced);
    }

    pub(super) fn clear_lm_prefix_cache(&self) {
        let old = self
            .resident
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lm_prefix_cache
            .take();
        drop(old);
    }

    /// Ensure `slot` holds an active, healthy `Flash` matching `ids` without holding
    /// `self.resident.lock()` across disk I/O, `open_subgraph`, or QNN `Drop`.
    /// Rejects unhealthy/poisoned backends before publication and evicts unhealthy siblings.
    /// When `allow_evict_other` is `false` (used by speculative `warmup()`), a non-cancelled,
    /// healthy-backend open/activate failure leaves the other resident slot intact and preserves
    /// `dual_residency_enabled`.
    pub(super) fn ensure_resident_slot(
        &self,
        cfg: &AceConfig,
        slot: NpuGroupSlot,
        ids: &[&str],
        perf: PerfHint,
        allow_evict_other: bool,
        cancel: &CancelToken,
    ) -> Result<Arc<Flash>, TtsError> {
        self.ensure_resident_slot_inner(cfg, slot, ids, perf, allow_evict_other, cancel)
            .map_err(OpenGroupError::into_tts_error)
    }

    fn ensure_resident_slot_inner(
        &self,
        cfg: &AceConfig,
        slot: NpuGroupSlot,
        ids: &[&str],
        perf: PerfHint,
        allow_evict_other: bool,
        cancel: &CancelToken,
    ) -> Result<Arc<Flash>, OpenGroupError> {
        if cancel.is_cancelled() {
            return Err(OpenGroupError::Cancelled);
        }
        let existing = {
            let guard = self
                .resident
                .lock()
                .map_err(|_| OpenGroupError::Failed(invalid("resident NPU lock poisoned")))?;
            guard
                .slot_ref(slot)
                .as_ref()
                .filter(|(cur, _)| ResidentNpuGroups::ids_match(cur, ids))
                .map(|(_, f)| f.clone())
        };
        if let Some(flash) = existing {
            if flash.residency() == ResidencyState::Active && flash.is_healthy() {
                flash.set_perf_hint(perf);
                return Ok(flash);
            }
        }
        let (detached_target, detached_others, detached_cache, dual_enabled, triple_enabled, other_present) = {
            let mut guard = self
                .resident
                .lock()
                .map_err(|_| OpenGroupError::Failed(invalid("resident NPU lock poisoned")))?;
            let dual_enabled = guard.dual_residency_enabled;
            let triple_enabled = guard.triple_residency_enabled;
            let d_cache = if slot.is_lm() || !dual_enabled {
                guard.lm_prefix_cache.take()
            } else {
                None
            };
            let dt = guard.slot_mut(slot).take().map(|(_, f)| f);
            let mut d_others = Vec::new();
            if !dual_enabled {
                for other_slot in [NpuGroupSlot::Lm, NpuGroupSlot::Flow, NpuGroupSlot::Dec] {
                    if other_slot != slot {
                        if let Some((_, f)) = guard.slot_mut(other_slot).take() {
                            d_others.push(f);
                        }
                    }
                }
            } else if !triple_enabled && slot == NpuGroupSlot::Dec {
                // Keep only Dec resident if triple residency was previously disabled,
                // freeing Flow first (or both if needed below).
                if let Some((_, f)) = guard.flow.take() {
                    d_others.push(f);
                }
            } else if !triple_enabled && slot != NpuGroupSlot::Dec {
                if let Some((_, f)) = guard.dec.take() {
                    d_others.push(f);
                }
            }
            let other_present = [NpuGroupSlot::Lm, NpuGroupSlot::Flow, NpuGroupSlot::Dec]
                .into_iter()
                .any(|s| s != slot && guard.slot_ref(s).is_some());
            (dt, d_others, d_cache, dual_enabled, triple_enabled, other_present)
        };
        drop(detached_cache);
        ResidentNpuGroups::park_and_drop_detached(detached_target);
        for other in detached_others {
            ResidentNpuGroups::park_and_drop_detached(Some(other));
        }

        let open_res = self.open_and_activate_checked(cfg, ids, perf, cancel);
        let flash = match open_res {
            Ok(f) => Arc::new(f),
            Err(OpenGroupError::Cancelled) => return Err(OpenGroupError::Cancelled),
            Err(OpenGroupError::Unhealthy(err)) => {
                self.evict_unhealthy_slots();
                return Err(OpenGroupError::Unhealthy(err));
            }
            Err(OpenGroupError::Failed(_))
                if allow_evict_other && other_present && (dual_enabled || triple_enabled) =>
            {
                // Graceful fallback for lower-RAM devices:
                // 1) If opening `Dec` alongside `Lm`+`Flow`, park `Flow` first and disable triple residency.
                // 2) If opening `Lm`/`Flow` while `Dec` is resident under triple residency, park `Dec`
                //    first and disable triple residency while keeping `Lm`/`Flow` dual residency intact.
                // 3) If that still fails, disable dual residency, park remaining siblings, and retry cleanly.
                let sibling_to_park = if slot == NpuGroupSlot::Dec {
                    let mut guard = self
                        .resident
                        .lock()
                        .map_err(|_| OpenGroupError::Failed(invalid("resident NPU lock poisoned")))?;
                    guard.triple_residency_enabled = false;
                    guard.flow.take().map(|(_, f)| f)
                } else if triple_enabled {
                    let mut guard = self
                        .resident
                        .lock()
                        .map_err(|_| OpenGroupError::Failed(invalid("resident NPU lock poisoned")))?;
                    if guard.dec.is_some() {
                        guard.triple_residency_enabled = false;
                        guard.dec.take().map(|(_, f)| f)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let retried_after_sibling_park = if sibling_to_park.is_some() {
                    ResidentNpuGroups::park_and_drop_detached(sibling_to_park);
                    match self.open_and_activate_checked(cfg, ids, perf, cancel) {
                        Ok(f) => Some(Ok(Arc::new(f))),
                        Err(OpenGroupError::Cancelled) => Some(Err(OpenGroupError::Cancelled)),
                        Err(OpenGroupError::Unhealthy(u_err)) => {
                            self.evict_unhealthy_slots();
                            Some(Err(OpenGroupError::Unhealthy(u_err)))
                        }
                        Err(OpenGroupError::Failed(_)) => None,
                    }
                } else {
                    None
                };
                match retried_after_sibling_park {
                    Some(Ok(f)) => f,
                    Some(Err(e)) => return Err(e),
                    None => {
                        let (evicted_others, evicted_cache) = {
                            let mut guard = self
                                .resident
                                .lock()
                                .map_err(|_| OpenGroupError::Failed(invalid("resident NPU lock poisoned")))?;
                            guard.dual_residency_enabled = false;
                            guard.triple_residency_enabled = false;
                            let ec = guard.lm_prefix_cache.take();
                            let mut list = Vec::new();
                            for other_slot in [NpuGroupSlot::Lm, NpuGroupSlot::Flow, NpuGroupSlot::Dec] {
                                if other_slot != slot {
                                    if let Some((_, f)) = guard.slot_mut(other_slot).take() {
                                        list.push(f);
                                    }
                                }
                            }
                            (list, ec)
                        };
                        drop(evicted_cache);
                        for other in evicted_others {
                            ResidentNpuGroups::park_and_drop_detached(Some(other));
                        }
                        match self.open_and_activate_checked(cfg, ids, perf, cancel) {
                            Ok(f) => Arc::new(f),
                            Err(OpenGroupError::Unhealthy(u_err)) => {
                                self.evict_unhealthy_slots();
                                return Err(OpenGroupError::Unhealthy(u_err));
                            }
                            Err(other_err) => return Err(other_err),
                        }
                    }
                }
            }
            Err(OpenGroupError::Failed(err)) => return Err(OpenGroupError::Failed(err)),
        };
        if !flash.is_healthy() {
            ResidentNpuGroups::park_and_drop_detached(Some(flash));
            self.evict_unhealthy_slots();
            return Err(OpenGroupError::Unhealthy(TtsError::Internal(
                "opened NPU backend is unhealthy".into(),
            )));
        }
        if cancel.is_cancelled() {
            ResidentNpuGroups::park_and_drop_detached(Some(flash));
            return Err(OpenGroupError::Cancelled);
        }
        let owned_ids: Vec<String> = ids.iter().map(|&s| s.to_string()).collect();
        let (superseded, superseded_cache) = {
            let mut guard = self
                .resident
                .lock()
                .map_err(|_| OpenGroupError::Failed(invalid("resident NPU lock poisoned")))?;
            let sc = if slot.is_lm() {
                guard.lm_prefix_cache.take()
            } else {
                None
            };
            (guard.slot_mut(slot).replace((owned_ids, flash.clone())).map(|(_, f)| f), sc)
        };
        drop(superseded_cache);
        ResidentNpuGroups::park_and_drop_detached(superseded);
        Ok(flash)
    }

    pub(super) fn ensure_dual_resident_unlocked(
        &self,
        cfg: &AceConfig,
        lm_ids: &[&str],
        flow_ids: &[&str],
        lm_perf: PerfHint,
        flow_perf: PerfHint,
        cancel: &CancelToken,
    ) -> Result<Option<DualFlashPair>, TtsError> {
        let dual_enabled = self
            .resident
            .lock()
            .map_err(|_| invalid("resident NPU lock poisoned"))?
            .dual_residency_enabled;
        if !dual_enabled {
            return Ok(None);
        }
        let _lm = self.ensure_resident_slot(cfg, NpuGroupSlot::Lm, lm_ids, lm_perf, true, cancel)?;
        let _flow = self.ensure_resident_slot(cfg, NpuGroupSlot::Flow, flow_ids, flow_perf, true, cancel)?;
        let guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
        if guard.dual_residency_enabled {
            if let (Some((_, lm)), Some((_, flow))) = (guard.lm.as_ref(), guard.flow.as_ref()) {
                return Ok(Some((lm.clone(), flow.clone())));
            }
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn ensure_triple_resident_unlocked(
        &self,
        cfg: &AceConfig,
        lm_ids: &[&str],
        flow_ids: &[&str],
        dec_ids: &[&str],
        lm_perf: PerfHint,
        flow_perf: PerfHint,
        dec_perf: PerfHint,
        cancel: &CancelToken,
    ) -> Result<Option<TripleFlashGroup>, TtsError> {
        let (dual_enabled, triple_enabled) = {
            let guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
            (guard.dual_residency_enabled, guard.triple_residency_enabled)
        };
        if !dual_enabled || !triple_enabled {
            return Ok(None);
        }
        let _lm = self.ensure_resident_slot(cfg, NpuGroupSlot::Lm, lm_ids, lm_perf, true, cancel)?;
        let _flow = self.ensure_resident_slot(cfg, NpuGroupSlot::Flow, flow_ids, flow_perf, true, cancel)?;
        let (dual_ok, triple_ok) = {
            let guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
            (guard.dual_residency_enabled, guard.triple_residency_enabled)
        };
        if !dual_ok || !triple_ok {
            return Ok(None);
        }
        // Probe the 3rd context group without evicting LM or Flow: propagate typed
        // `OpenGroupError::Unhealthy` fatally even when Dec uses an independent backend, while
        // non-fatal capacity/VA failures cleanly disable triple residency with zero Flow thrash.
        match self.ensure_resident_slot_inner(cfg, NpuGroupSlot::Dec, dec_ids, dec_perf, false, cancel) {
            Ok(_) => {}
            Err(OpenGroupError::Cancelled) => return Err(TtsError::Cancelled),
            Err(OpenGroupError::Unhealthy(err)) => {
                self.evict_unhealthy_slots();
                return Err(err);
            }
            Err(OpenGroupError::Failed(err)) => {
                if !self.is_healthy() {
                    self.evict_unhealthy_slots();
                    return Err(err);
                }
                let mut guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
                guard.triple_residency_enabled = false;
                return Ok(None);
            }
        }
        let guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
        if guard.dual_residency_enabled && guard.triple_residency_enabled {
            if let (Some((_, lm)), Some((_, flow)), Some((_, dec))) =
                (guard.lm.as_ref(), guard.flow.as_ref(), guard.dec.as_ref())
            {
                return Ok(Some((lm.clone(), flow.clone(), dec.clone())));
            }
        }
        Ok(None)
    }

    /// Open a transient Stage 1 text-encoder group. On single-group devices, proactively parks
    /// resident LM/DiT/Dec slots first; on dual/triple-group devices, retries once after parking
    /// resident slots on non-cancelled open/activate failure WITHOUT disabling residency flags.
    pub(super) fn with_ephemeral_group<T>(&self, cfg: &AceConfig, ids: &[&str], perf: PerfHint, cancel: &CancelToken, f: impl FnOnce(&Flash) -> Result<T, TtsError>) -> Result<T, TtsError> {
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let (pre_lm, pre_flow, pre_dec, pre_cache) = {
            let mut guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
            if !guard.dual_residency_enabled {
                (
                    guard.lm.take().map(|(_, f)| f),
                    guard.flow.take().map(|(_, f)| f),
                    guard.dec.take().map(|(_, f)| f),
                    guard.lm_prefix_cache.take(),
                )
            } else {
                (None, None, None, None)
            }
        };
        drop(pre_cache);
        ResidentNpuGroups::park_and_drop_detached(pre_lm);
        ResidentNpuGroups::park_and_drop_detached(pre_flow);
        ResidentNpuGroups::park_and_drop_detached(pre_dec);
        let flash = match self.open_and_activate_checked(cfg, ids, perf, cancel) {
            Ok(f) => f,
            Err(OpenGroupError::Cancelled) => return Err(TtsError::Cancelled),
            Err(OpenGroupError::Unhealthy(err)) => {
                self.evict_unhealthy_slots();
                return Err(err);
            }
            Err(OpenGroupError::Failed(err)) => {
                let (park_lm, park_flow, park_dec, park_cache) = {
                    let mut guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
                    (
                        guard.lm.take().map(|(_, f)| f),
                        guard.flow.take().map(|(_, f)| f),
                        guard.dec.take().map(|(_, f)| f),
                        guard.lm_prefix_cache.take(),
                    )
                };
                let parked_any = park_lm.is_some() || park_flow.is_some() || park_dec.is_some();
                drop(park_cache);
                ResidentNpuGroups::park_and_drop_detached(park_lm);
                ResidentNpuGroups::park_and_drop_detached(park_flow);
                ResidentNpuGroups::park_and_drop_detached(park_dec);
                if !parked_any {
                    return Err(err);
                }
                self.open_and_activate_checked(cfg, ids, perf, cancel).map_err(|e| match e {
                    OpenGroupError::Unhealthy(u_err) => {
                        self.evict_unhealthy_slots();
                        u_err
                    }
                    other => other.into_tts_error(),
                })?
            }
        };
        let res = f(&flash);
        let unhealthy = !flash.is_healthy();
        let _ = flash.park_npu();
        if res.is_err() || unhealthy {
            self.evict_unhealthy_slots();
        }
        res
    }

    pub(super) fn with_resident_slot_arc<T>(
        &self,
        cfg: &AceConfig,
        slot: NpuGroupSlot,
        ids: &[&str],
        perf: PerfHint,
        cancel: &CancelToken,
        f: impl FnOnce(&Arc<Flash>) -> Result<T, TtsError>,
    ) -> Result<T, TtsError> {
        let flash = self.ensure_resident_slot(cfg, slot, ids, perf, true, cancel)?;
        let res = f(&flash);
        let unhealthy = !flash.is_healthy();
        let non_cancel_err = res.as_ref().is_err_and(|e| !matches!(e, TtsError::Cancelled));
        if non_cancel_err || unhealthy {
            self.evict_slot_and_unhealthy_other(slot, &flash);
        }
        res
    }

    pub(super) fn with_resident_slot<T>(
        &self,
        cfg: &AceConfig,
        slot: NpuGroupSlot,
        ids: &[&str],
        perf: PerfHint,
        cancel: &CancelToken,
        f: impl FnOnce(&Flash) -> Result<T, TtsError>,
    ) -> Result<T, TtsError> {
        self.with_resident_slot_arc(cfg, slot, ids, perf, cancel, |flash| f(flash))
    }
}
