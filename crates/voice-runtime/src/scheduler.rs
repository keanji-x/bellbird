//! Exclusive NPU ownership and RAII lease tracking for multi-model scheduling.
//!
//! Enforces strict fail-fast semantics without cross-model time-slicing preemption:
//! - `CoResident` models never steal the exclusive NPU owner slot.
//! - Switching exclusive NPU ownership succeeds only when the prior owner has zero
//!   in-flight inference leases (`active_leases == 0`); otherwise it fails fast with
//!   [`TtsError::Internal`].
//! - All locks are strictly short O(1) snapshots; never hold scheduler locks across
//!   `park_npu`, `activate_npu`, `factory.load`, or model `Drop`.

use std::sync::{Arc, Mutex};

use voice_contract::TtsError;

use crate::registry::ModelHandle;

/// NPU residency policy declared by a [`crate::registry::LoadedModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpuPolicy {
    /// Lightweight or CPU-only model that can co-exist with an exclusive NPU model.
    CoResident,
    /// Heavy model requiring exclusive ownership of the device NPU accelerator context.
    ExclusiveNpu,
}

/// Lifecycle residency state of a loaded model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidencyState {
    /// Weights and accelerator state (when applicable) are ready for immediate inference.
    Active,
    /// Accelerator sessions/KV buffers are released; lightweight metadata/mmap may stay warm.
    Parked,
    /// Fully unloaded from the runtime registry.
    Unloaded,
}

/// Snapshot memory ledger reported by a loaded model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryFootprint {
    pub mmap_bytes: u64,
    pub cpu_ram_bytes: u64,
    pub npu_bytes: u64,
}

#[derive(Debug, Default)]
struct SchedulerState {
    owner: Option<ModelHandle>,
    active_leases: usize,
}

/// RAII lease guard keeping an exclusive NPU owner pinned until inference completes.
///
/// Decrements `active_leases` on `Drop`, making lease leaks impossible even on unwind.
/// A `CoResident` model may receive an untracked guard (`state: None`) that leaves the
/// exclusive NPU owner untouched.
pub struct NpuLeaseGuard {
    state: Option<Arc<Mutex<SchedulerState>>>,
    handle: ModelHandle,
}

impl NpuLeaseGuard {
    /// Handle of the model covered by this lease guard.
    pub fn handle(&self) -> ModelHandle {
        self.handle
    }

    pub(crate) fn untracked(handle: ModelHandle) -> Self {
        Self {
            state: None,
            handle,
        }
    }
}

impl Drop for NpuLeaseGuard {
    fn drop(&mut self) {
        if let Some(state) = self.state.take() {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            s.active_leases = s.active_leases.saturating_sub(1);
        }
    }
}

/// Coordinates exclusive NPU ownership across loaded models using short-lock snapshots.
pub struct NpuScheduler {
    state: Arc<Mutex<SchedulerState>>,
}

impl Default for NpuScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl NpuScheduler {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(SchedulerState::default())),
        }
    }

    fn busy_error() -> TtsError {
        TtsError::Internal("NPU busy: active inference lease in flight".into())
    }

    /// Return the current exclusive NPU owner handle, if any.
    pub fn current_owner(&self) -> Option<ModelHandle> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).owner
    }

    /// Return the number of active inference leases on the current exclusive NPU owner.
    pub fn active_leases(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_leases
    }

    /// Return `true` if `handle` currently owns the exclusive NPU with at least one active lease.
    pub fn is_leased(&self, handle: ModelHandle) -> bool {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.owner == Some(handle) && s.active_leases > 0
    }

    /// Fast path: acquire a lease immediately when `handle` is already the exclusive NPU owner.
    pub fn try_begin_lease_for_owner(&self, handle: ModelHandle) -> Option<NpuLeaseGuard> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.owner == Some(handle) {
            s.active_leases += 1;
            Some(NpuLeaseGuard {
                state: Some(Arc::clone(&self.state)),
                handle,
            })
        } else {
            None
        }
    }

    /// Atomically claim and clear an idle prior exclusive NPU owner so fast-path
    /// `try_begin_lease_for_owner` cannot race in while the caller is parking `prev`.
    ///
    /// - If another owner holds an active inference lease, fails fast with [`TtsError::Internal`].
    /// - If another owner exists and is idle (`active_leases == 0`), clears `owner = None` and
    ///   returns `Ok(Some(prev))` so the caller can park `prev` strictly outside the lock.
    /// - If there is no other owner, returns `Ok(None)`.
    pub fn take_idle_prior_owner(
        &self,
        handle: ModelHandle,
    ) -> Result<Option<ModelHandle>, TtsError> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match s.owner {
            Some(other) if other != handle => {
                if s.active_leases > 0 {
                    Err(Self::busy_error())
                } else {
                    s.owner = None;
                    Ok(Some(other))
                }
            }
            _ => Ok(None),
        }
    }

    /// Record `handle` as the exclusive NPU owner.
    pub fn commit_owner(&self, handle: ModelHandle) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.owner = Some(handle);
    }

    /// Atomically record `handle` as the exclusive NPU owner and begin one inference lease.
    pub fn commit_owner_and_begin_lease(&self, handle: ModelHandle) -> NpuLeaseGuard {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.owner = Some(handle);
        s.active_leases += 1;
        NpuLeaseGuard {
            state: Some(Arc::clone(&self.state)),
            handle,
        }
    }

    /// Clear exclusive NPU ownership if currently held by `handle`.
    ///
    /// Refuses with [`TtsError::Internal`] while `active_leases > 0`.
    pub fn clear_owner_if(&self, handle: ModelHandle) -> Result<(), TtsError> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.owner == Some(handle) {
            if s.active_leases > 0 {
                return Err(Self::busy_error());
            }
            s.owner = None;
        }
        Ok(())
    }
}
