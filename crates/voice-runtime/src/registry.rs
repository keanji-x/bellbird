//! Model-agnostic multi-model lifecycle registry (`EngineRuntime`).
//!
//! Strictly separates:
//! - Thin lifecycle management ([`LoadedModel`], [`ModelHandle`], [`ModelFactory`]), and
//! - Strongly typed modality-specific inference traits (downcast via [`EngineRuntime::get_typed`]).
//!
//! Short-lock discipline:
//! - `slots`, `factories`, and `NpuScheduler` locks are never held across `factory.load()`,
//!   `park_npu()`, `activate_npu()`, or `Drop` of an `Arc<dyn LoadedModel>`.
//! - Exclusive lifecycle transitions are guarded by a fail-fast [`TransitionGuard`]
//!   (`AtomicBool` CAS). Re-entrant callbacks and competing transitions fail fast with
//!   [`TtsError::Internal`] instead of blocking or deadlocking.
//! - Lock order when multiple locks are needed: `TransitionGuard` -> (short `slots` OR short
//!   `scheduler` lock). Never nest `slots` and `scheduler`.

use std::any::Any;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, RwLock};

use voice_contract::{ModelSource, ThermalLevel, TtsError};
use voice_hal::DeviceProfile;

use crate::accel::AccelPolicy;
use crate::package::WeightPackage;
use crate::scheduler::{MemoryFootprint, NpuLeaseGuard, NpuPolicy, NpuScheduler, ResidencyState};
use crate::ModelLoadConfig;

/// Sentinel handle guaranteed not to match any real registered [`ModelHandle`] (generation == 0).
const SENTINEL_HANDLE: ModelHandle = ModelHandle {
    slot: u32::MAX,
    generation: 0,
};

struct TransitionGuard<'a>(&'a AtomicBool);

impl<'a> TransitionGuard<'a> {
    fn try_acquire(flag: &'a AtomicBool) -> Result<Self, TtsError> {
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Self(flag))
            .map_err(|_| TtsError::Internal("runtime transition busy".into()))
    }
}

impl Drop for TransitionGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Generational handle preventing ABA reuse across model unload/reload cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelHandle {
    slot: u32,
    generation: u32,
}

/// Process-wide monotonic capability counter ensuring every [`ProtectedHandle`] is uniquely
/// bound to its issuing runtime and registration (never forgeable across runtimes or slots).
static NEXT_PROTECTED_CAP: AtomicU64 = AtomicU64::new(1);

fn alloc_protected_cap() -> u64 {
    loop {
        let cap = NEXT_PROTECTED_CAP.fetch_add(1, Ordering::Relaxed);
        if cap != 0 {
            return cap;
        }
    }
}

/// Unforgeable move-only capability token granting permission to unload a specific service-owned
/// model slot registered via [`EngineRuntime::register_protected`] or `load_*_protected`.
/// Bound by a globally unique capability ID so a token from one [`EngineRuntime`] cannot unload
/// a slot in another runtime or another generation.
#[derive(Debug)]
pub struct ProtectedHandle {
    handle: ModelHandle,
    cap: u64,
}

impl ProtectedHandle {
    pub fn handle(&self) -> ModelHandle {
        self.handle
    }
}

impl ModelHandle {
    pub fn slot(self) -> u32 {
        self.slot
    }

    pub fn generation(self) -> u32 {
        self.generation
    }

    pub fn to_raw(self) -> u64 {
        ((self.generation as u64) << 32) | (self.slot as u64)
    }

    pub fn from_raw(raw: u64) -> Option<Self> {
        let generation = (raw >> 32) as u32;
        if generation == 0 {
            return None;
        }
        let slot = raw as u32;
        Some(Self { slot, generation })
    }
}

/// Thin lifecycle-only trait implemented by every runtime-managed model.
///
/// Inference I/O MUST live on modality-specific traits (e.g. `VoicePipeline`, `ProsodyDirector`),
/// accessed via [`EngineRuntime::get_typed`].
pub trait LoadedModel: Send + Sync + Any {
    fn model_id(&self) -> &str;
    fn arch(&self) -> &str;
    fn npu_policy(&self) -> NpuPolicy;
    fn residency(&self) -> ResidencyState;
    fn memory_footprint(&self) -> MemoryFootprint;
    fn park_npu(&self) -> Result<(), TtsError>;
    fn activate_npu(&self) -> Result<(), TtsError>;
    fn is_healthy(&self) -> bool {
        true
    }
    fn as_any(&self) -> &dyn Any;
    fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync>;
}

/// Snapshot metadata describing a loaded model entry in [`EngineRuntime`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedModelInfo {
    pub handle: ModelHandle,
    pub model_id: String,
    pub arch: String,
    pub npu_policy: NpuPolicy,
    pub residency: ResidencyState,
    pub memory_footprint: MemoryFootprint,
    pub healthy: bool,
}

/// Context passed to a [`ModelFactory`] when constructing a model instance.
pub struct ModelLoadRequest<'a> {
    pub source: &'a ModelSource,
    pub package: Option<Arc<WeightPackage>>,
    pub cache_dir: &'a Path,
    pub device: &'a DeviceProfile,
    pub thermal: Arc<AtomicU8>,
    pub config: ModelLoadConfig,
}

/// Factory plugin registered with [`EngineRuntime`] to load models of specific architectures.
pub trait ModelFactory: Send + Sync {
    fn supports_arch(&self, arch: &str) -> bool;
    /// Declared NPU residency policy for models produced by this factory, used to enforce
    /// exclusive NPU admission BEFORE invoking [`ModelFactory::load`].
    fn npu_policy(&self) -> NpuPolicy;
    fn load(&self, req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError>;
}

struct Slot {
    generation: u32,
    protected_cap: Option<u64>,
    model: Option<Arc<dyn LoadedModel>>,
}

/// Process-level multi-model runtime owning factory dispatch, handle registry, shared thermal
/// state, and the [`NpuScheduler`].
pub struct EngineRuntime {
    device: DeviceProfile,
    thermal: Arc<AtomicU8>,
    factories: RwLock<Vec<Arc<dyn ModelFactory>>>,
    slots: RwLock<Vec<Slot>>,
    scheduler: Arc<NpuScheduler>,
    transition_in_progress: AtomicBool,
}

impl EngineRuntime {
    pub fn new(device: DeviceProfile) -> Self {
        Self {
            device,
            thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)),
            factories: RwLock::new(Vec::new()),
            slots: RwLock::new(Vec::new()),
            scheduler: Arc::new(NpuScheduler::new()),
            transition_in_progress: AtomicBool::new(false),
        }
    }

    pub fn device_profile(&self) -> &DeviceProfile {
        &self.device
    }

    pub fn thermal(&self) -> &Arc<AtomicU8> {
        &self.thermal
    }

    pub fn set_thermal_level(&self, level: u8) {
        self.thermal.store(level, Ordering::Release);
    }

    pub fn register_factory(&self, factory: Arc<dyn ModelFactory>) {
        self.factories
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(factory);
    }

    fn find_factory(&self, arch: &str) -> Result<Arc<dyn ModelFactory>, TtsError> {
        let factories = self.factories.read().unwrap_or_else(|e| e.into_inner());
        factories
            .iter()
            .find(|f| f.supports_arch(arch))
            .cloned()
            .ok_or_else(|| {
                TtsError::InvalidModel(format!("no registered model factory for arch `{arch}`"))
            })
    }

    fn invalid_handle_error(handle: ModelHandle) -> TtsError {
        TtsError::InvalidArgument(format!(
            "invalid or unloaded model handle (slot={}, gen={})",
            handle.slot, handle.generation
        ))
    }

    fn lookup_slot(&self, handle: ModelHandle) -> Result<Arc<dyn LoadedModel>, TtsError> {
        let slots = self.slots.read().unwrap_or_else(|e| e.into_inner());
        let slot = slots
            .get(handle.slot as usize)
            .ok_or_else(|| Self::invalid_handle_error(handle))?;
        if slot.generation != handle.generation {
            return Err(Self::invalid_handle_error(handle));
        }
        slot.model
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(|| Self::invalid_handle_error(handle))
    }

    fn is_model_registered(&self, model: &Arc<dyn LoadedModel>) -> bool {
        let target_ptr = Arc::as_ptr(model) as *const ();
        let slots = self.slots.read().unwrap_or_else(|e| e.into_inner());
        slots.iter().any(|slot| {
            slot.model
                .as_ref()
                .is_some_and(|existing| Arc::as_ptr(existing) as *const () == target_ptr)
        })
    }

    fn insert_slot(
        &self,
        model: Arc<dyn LoadedModel>,
        protected_cap: Option<u64>,
    ) -> Result<ModelHandle, TtsError> {
        let mut slots = self.slots.write().unwrap_or_else(|e| e.into_inner());
        for (idx, slot) in slots.iter_mut().enumerate() {
            if slot.model.is_none() {
                if slot.generation == 0 {
                    slot.generation = 1;
                }
                let handle = ModelHandle {
                    slot: idx as u32,
                    generation: slot.generation,
                };
                slot.protected_cap = protected_cap;
                slot.model = Some(model);
                return Ok(handle);
            }
        }
        let idx = u32::try_from(slots.len())
            .map_err(|_| TtsError::Internal("model registry slot capacity exhausted".into()))?;
        slots.push(Slot {
            generation: 1,
            protected_cap,
            model: Some(model),
        });
        Ok(ModelHandle {
            slot: idx,
            generation: 1,
        })
    }

    /// Park any idle prior exclusive NPU owner (caller must hold [`TransitionGuard`]).
    ///
    /// Atomically clears ownership BEFORE calling `park_npu()` so fast-path `acquire_npu_lease`
    /// cannot race in while the prior owner is tearing down its accelerator state.
    fn park_prior_owner_if_needed(&self, target: ModelHandle) -> Result<(), TtsError> {
        if let Some(prev) = self.scheduler.take_idle_prior_owner(target)? {
            if let Ok(prev_model) = self.lookup_slot(prev) {
                if prev_model.residency() != ResidencyState::Parked {
                    if let Err(err) = prev_model.park_npu() {
                        if prev_model.residency() == ResidencyState::Active {
                            self.scheduler.commit_owner(prev);
                        }
                        return Err(err);
                    }
                }
            }
        }
        Ok(())
    }

    fn load_with_factory_then<R, F>(
        &self,
        factory: &Arc<dyn ModelFactory>,
        req: &ModelLoadRequest<'_>,
        protected_cap: Option<u64>,
        prepare: F,
    ) -> Result<(ModelHandle, R), TtsError>
    where
        F: FnOnce(&Arc<dyn LoadedModel>) -> Result<R, TtsError>,
    {
        let needs_pre_admission = factory.npu_policy() == NpuPolicy::ExclusiveNpu
            && req.config.accel.policy != AccelPolicy::CpuOnly;
        if needs_pre_admission {
            let _tx = TransitionGuard::try_acquire(&self.transition_in_progress)?;
            // Admit exclusively and park any idle prior owner BEFORE calling `factory.load()`.
            self.park_prior_owner_if_needed(SENTINEL_HANDLE)?;
            let model = factory.load(req)?;
            let prepared = match prepare(&model) {
                Ok(v) => v,
                Err(e) => {
                    drop(model);
                    return Err(e);
                }
            };
            if model.npu_policy() == NpuPolicy::ExclusiveNpu {
                if self.is_model_registered(&model) {
                    drop(prepared);
                    drop(model);
                    return Err(TtsError::InvalidArgument(
                        "exclusive model instance is already registered".into(),
                    ));
                }
                let is_active = model.residency() == ResidencyState::Active;
                let handle = self.insert_slot(model, protected_cap)?;
                if is_active {
                    self.scheduler.commit_owner(handle);
                }
                Ok((handle, prepared))
            } else {
                let handle = self.insert_slot(model, protected_cap)?;
                Ok((handle, prepared))
            }
        } else {
            let model = factory.load(req)?;
            let prepared = match prepare(&model) {
                Ok(v) => v,
                Err(e) => {
                    drop(model);
                    return Err(e);
                }
            };
            match self.register_inner(model, protected_cap) {
                Ok(handle) => Ok((handle, prepared)),
                Err(e) => {
                    drop(prepared);
                    Err(e)
                }
            }
        }
    }

    fn load_with_factory(
        &self,
        factory: &Arc<dyn ModelFactory>,
        req: &ModelLoadRequest<'_>,
        protected_cap: Option<u64>,
    ) -> Result<ModelHandle, TtsError> {
        self.load_with_factory_then(factory, req, protected_cap, |_| Ok(()))
            .map(|(h, ())| h)
    }

    /// Open a `.qtts` [`WeightPackage`], dispatch by `package.arch_str()` to a registered
    /// factory (outside `slots`/`scheduler` locks), and register the resulting model handle.
    pub fn load_package(
        &self,
        source: &ModelSource,
        cache_dir: &Path,
        config: ModelLoadConfig,
    ) -> Result<ModelHandle, TtsError> {
        let package = Arc::new(WeightPackage::open(source)?);
        let arch = package.arch_str().to_owned();
        let factory = self.find_factory(&arch)?;
        let req = ModelLoadRequest {
            source,
            package: Some(package),
            cache_dir,
            device: &self.device,
            thermal: Arc::clone(&self.thermal),
            config,
        };
        self.load_with_factory(&factory, &req, None)
    }

    /// Open a `.qtts` [`WeightPackage`], dispatch by `package.arch_str()` to a registered
    /// factory (outside `slots`/`scheduler` locks), and mark the resulting handle as
    /// service-owned (unloadable only via [`Self::unload_protected`] or
    /// [`Self::unload_protected_take`]).
    pub fn load_package_protected(
        &self,
        source: &ModelSource,
        cache_dir: &Path,
        config: ModelLoadConfig,
    ) -> Result<ProtectedHandle, TtsError> {
        let package = Arc::new(WeightPackage::open(source)?);
        let arch = package.arch_str().to_owned();
        let factory = self.find_factory(&arch)?;
        let req = ModelLoadRequest {
            source,
            package: Some(package),
            cache_dir,
            device: &self.device,
            thermal: Arc::clone(&self.thermal),
            config,
        };
        let cap = alloc_protected_cap();
        self.load_with_factory(&factory, &req, Some(cap))
            .map(|handle| ProtectedHandle { handle, cap })
    }

    /// Dispatch directly to a registered factory matching `arch` without opening a `.qtts` file.
    pub fn load_with_arch(
        &self,
        arch: &str,
        source: &ModelSource,
        cache_dir: &Path,
        config: ModelLoadConfig,
    ) -> Result<ModelHandle, TtsError> {
        let factory = self.find_factory(arch)?;
        let req = ModelLoadRequest {
            source,
            package: None,
            cache_dir,
            device: &self.device,
            thermal: Arc::clone(&self.thermal),
            config,
        };
        self.load_with_factory(&factory, &req, None)
    }

    /// Dispatch to a registered factory matching `arch` and mark the resulting handle as
    /// service-owned (unloadable only via [`Self::unload_protected`] or
    /// [`Self::unload_protected_take`]).
    pub fn load_with_arch_protected(
        &self,
        arch: &str,
        source: &ModelSource,
        cache_dir: &Path,
        config: ModelLoadConfig,
    ) -> Result<ProtectedHandle, TtsError> {
        let factory = self.find_factory(arch)?;
        let req = ModelLoadRequest {
            source,
            package: None,
            cache_dir,
            device: &self.device,
            thermal: Arc::clone(&self.thermal),
            config,
        };
        let cap = alloc_protected_cap();
        self.load_with_factory(&factory, &req, Some(cap))
            .map(|handle| ProtectedHandle { handle, cap })
    }

    /// Dispatch to a registered factory matching `arch`, run `prepare` on the constructed model
    /// BEFORE inserting it into the registry (so a `prepare` error never orphans a slot), and
    /// register it as service-owned.
    pub fn load_with_arch_protected_then<R, F>(
        &self,
        arch: &str,
        source: &ModelSource,
        cache_dir: &Path,
        config: ModelLoadConfig,
        prepare: F,
    ) -> Result<(ProtectedHandle, R), TtsError>
    where
        F: FnOnce(&Arc<dyn LoadedModel>) -> Result<R, TtsError>,
    {
        let factory = self.find_factory(arch)?;
        let req = ModelLoadRequest {
            source,
            package: None,
            cache_dir,
            device: &self.device,
            thermal: Arc::clone(&self.thermal),
            config,
        };
        let cap = alloc_protected_cap();
        self.load_with_factory_then(&factory, &req, Some(cap), prepare)
            .map(|(handle, prepared)| (ProtectedHandle { handle, cap }, prepared))
    }

    /// Construct and register a service-owned model via an explicit `factory`, enforcing the
    /// exact same pre-load exclusive NPU admission rule as [`Self::load_package`].
    pub fn load_with_factory_protected(
        &self,
        factory: &Arc<dyn ModelFactory>,
        req: &ModelLoadRequest<'_>,
    ) -> Result<ProtectedHandle, TtsError> {
        let cap = alloc_protected_cap();
        self.load_with_factory(factory, req, Some(cap))
            .map(|handle| ProtectedHandle { handle, cap })
    }

    /// Construct a model via an explicit `factory`, run `prepare` BEFORE inserting it into the
    /// registry (so a `prepare` error never orphans a protected slot), and register it as
    /// service-owned.
    pub fn load_with_factory_protected_then<R, F>(
        &self,
        factory: &Arc<dyn ModelFactory>,
        req: &ModelLoadRequest<'_>,
        prepare: F,
    ) -> Result<(ProtectedHandle, R), TtsError>
    where
        F: FnOnce(&Arc<dyn LoadedModel>) -> Result<R, TtsError>,
    {
        let cap = alloc_protected_cap();
        self.load_with_factory_then(factory, req, Some(cap), prepare)
            .map(|(handle, prepared)| (ProtectedHandle { handle, cap }, prepared))
    }

    fn register_inner(
        &self,
        model: Arc<dyn LoadedModel>,
        protected_cap: Option<u64>,
    ) -> Result<ModelHandle, TtsError> {
        if model.npu_policy() != NpuPolicy::ExclusiveNpu {
            return self.insert_slot(model, protected_cap);
        }

        let result = (|| {
            let _tx = TransitionGuard::try_acquire(&self.transition_in_progress)?;
            if self.is_model_registered(&model) {
                return Err(TtsError::InvalidArgument(
                    "exclusive model instance is already registered".into(),
                ));
            }
            if model.residency() == ResidencyState::Active {
                self.park_prior_owner_if_needed(SENTINEL_HANDLE)?;
                let handle = self.insert_slot(Arc::clone(&model), protected_cap)?;
                self.scheduler.commit_owner(handle);
                Ok(handle)
            } else {
                self.insert_slot(Arc::clone(&model), protected_cap)
            }
        })();
        // Drop `model` outside all locks if registration failed.
        if result.is_err() {
            drop(model);
        }
        result
    }

    /// Register an already-constructed [`LoadedModel`] instance.
    ///
    /// If the model is `ExclusiveNpu`, acquires [`TransitionGuard`], rejects duplicate
    /// registration of the same instance pointer, and (when `Active`) fails fast if another
    /// exclusive owner has an active inference lease or parks the idle prior owner before
    /// claiming ownership.
    pub fn register_loaded(&self, model: Arc<dyn LoadedModel>) -> Result<ModelHandle, TtsError> {
        self.register_inner(model, None)
    }

    /// Register an already-constructed service-owned [`LoadedModel`] instance that cannot be
    /// removed by ordinary [`Self::unload`], returning an unforgeable [`ProtectedHandle`].
    pub fn register_protected(
        &self,
        model: Arc<dyn LoadedModel>,
    ) -> Result<ProtectedHandle, TtsError> {
        let cap = alloc_protected_cap();
        self.register_inner(model, Some(cap))
            .map(|handle| ProtectedHandle { handle, cap })
    }

    fn verify_protection(
        slot_cap: Option<u64>,
        required_cap: Option<u64>,
    ) -> Result<(), TtsError> {
        match (slot_cap, required_cap) {
            (None, None) => Ok(()),
            (Some(expected), Some(actual)) if expected == actual => Ok(()),
            (Some(_), None) => Err(TtsError::InvalidArgument(
                "cannot unload service-owned model directly".into(),
            )),
            (_, Some(_)) => Err(TtsError::InvalidArgument(
                "protected handle does not match this runtime slot".into(),
            )),
        }
    }

    fn take_slot_if_valid(
        &self,
        handle: ModelHandle,
        required_cap: Option<u64>,
    ) -> Result<Arc<dyn LoadedModel>, TtsError> {
        let mut slots = self.slots.write().unwrap_or_else(|e| e.into_inner());
        let slot = slots
            .get_mut(handle.slot as usize)
            .ok_or_else(|| Self::invalid_handle_error(handle))?;
        if slot.generation != handle.generation || slot.model.is_none() {
            return Err(Self::invalid_handle_error(handle));
        }
        Self::verify_protection(slot.protected_cap, required_cap)?;
        slot.protected_cap = None;
        let removed = slot.model.take();
        let next_gen = slot.generation.wrapping_add(1);
        slot.generation = if next_gen == 0 { 1 } else { next_gen };
        removed.ok_or_else(|| Self::invalid_handle_error(handle))
    }

    fn unload_take_inner(
        &self,
        handle: ModelHandle,
        required_cap: Option<u64>,
    ) -> Result<Arc<dyn LoadedModel>, TtsError> {
        let policy = {
            let model = {
                let slots = self.slots.read().unwrap_or_else(|e| e.into_inner());
                let slot = slots
                    .get(handle.slot as usize)
                    .ok_or_else(|| Self::invalid_handle_error(handle))?;
                if slot.generation != handle.generation || slot.model.is_none() {
                    return Err(Self::invalid_handle_error(handle));
                }
                Self::verify_protection(slot.protected_cap, required_cap)?;
                Arc::clone(slot.model.as_ref().unwrap())
            };
            model.npu_policy()
        };

        // CoResident models never touch the exclusive NPU slot, so unloading them MUST stay
        // 100% contention-free and never acquire `TransitionGuard`.
        if policy == NpuPolicy::CoResident {
            return self.take_slot_if_valid(handle, required_cap);
        }

        // ExclusiveNpu models acquire `TransitionGuard`, clear scheduler ownership atomically,
        // and park BEFORE removing the slot so accelerator contexts are closed while the model
        // is still tracked (and a park failure leaves the slot registered and active).
        let mut held_model: Option<Arc<dyn LoadedModel>> = None;
        let res = (|| {
            let _tx = TransitionGuard::try_acquire(&self.transition_in_progress)?;
            let model = {
                let slots = self.slots.read().unwrap_or_else(|e| e.into_inner());
                let slot = slots
                    .get(handle.slot as usize)
                    .ok_or_else(|| Self::invalid_handle_error(handle))?;
                if slot.generation != handle.generation || slot.model.is_none() {
                    return Err(Self::invalid_handle_error(handle));
                }
                Self::verify_protection(slot.protected_cap, required_cap)?;
                Arc::clone(slot.model.as_ref().unwrap())
            };
            held_model = Some(model);
            let model_ref = held_model.as_ref().unwrap();
            let was_owner = self.scheduler.current_owner() == Some(handle);
            self.scheduler.clear_owner_if(handle)?;
            if model_ref.residency() != ResidencyState::Parked {
                if let Err(err) = model_ref.park_npu() {
                    if was_owner && model_ref.residency() == ResidencyState::Active {
                        self.scheduler.commit_owner(handle);
                    }
                    return Err(err);
                }
            }
            self.take_slot_if_valid(handle, required_cap)
        })();
        // Drop our local clone strictly outside `TransitionGuard`, `slots`, and `scheduler` locks
        // so the caller receives the sole registry `Arc` (or drops it outside locks on error).
        drop(held_model);
        res
    }

    /// Unload a model by handle and return its `Arc<dyn LoadedModel>` to drop strictly outside locks.
    ///
    /// - For `CoResident` models: contention-free removal without acquiring `TransitionGuard`.
    /// - For `ExclusiveNpu` models: acquires `TransitionGuard`, clears ownership (failing fast if
    ///   active leases exist), parks the model BEFORE slot removal, and leaves the slot registered
    ///   if `park_npu()` fails.
    pub fn unload_take(&self, handle: ModelHandle) -> Result<Arc<dyn LoadedModel>, TtsError> {
        self.unload_take_inner(handle, None)
    }

    /// Unload a model by handle, dropping its `Arc<dyn LoadedModel>` strictly outside all locks.
    ///
    /// Fails fast if `handle` is service-owned (`protected`), if an exclusive transition is in
    /// flight (for `ExclusiveNpu` models), or if `handle` holds an active exclusive NPU lease.
    pub fn unload(&self, handle: ModelHandle) -> Result<(), TtsError> {
        let _ = self.unload_take(handle)?;
        Ok(())
    }

    /// Unload a service-owned model by consuming its [`ProtectedHandle`] token and returning
    /// its `Arc<dyn LoadedModel>` to drop strictly outside locks.
    ///
    /// On failure (e.g. cross-runtime token mismatch, active lease, or busy transition), returns
    /// the unconsumed token alongside the error so the caller never loses ownership of the capability.
    pub fn unload_protected_take(
        &self,
        token: ProtectedHandle,
    ) -> Result<Arc<dyn LoadedModel>, (ProtectedHandle, TtsError)> {
        self.unload_take_inner(token.handle, Some(token.cap))
            .map_err(|err| (token, err))
    }

    /// Unload a service-owned model handle registered via [`Self::register_protected`] or
    /// `load_*_protected`, consuming its [`ProtectedHandle`] token on success.
    pub fn unload_protected(
        &self,
        token: ProtectedHandle,
    ) -> Result<(), (ProtectedHandle, TtsError)> {
        let _ = self.unload_protected_take(token)?;
        Ok(())
    }

    /// Park a model's accelerator resources.
    ///
    /// Fails fast if another transition is in flight or if `handle` currently holds an active
    /// exclusive NPU inference lease.
    pub fn park(&self, handle: ModelHandle) -> Result<(), TtsError> {
        let _tx = TransitionGuard::try_acquire(&self.transition_in_progress)?;
        let model = self.lookup_slot(handle)?;
        let was_owner = self.scheduler.current_owner() == Some(handle);
        if model.npu_policy() == NpuPolicy::ExclusiveNpu {
            // Clear ownership BEFORE calling `park_npu()` so fast-path `acquire_npu_lease`
            // cannot race in while the model is tearing down its accelerator state.
            self.scheduler.clear_owner_if(handle)?;
        }
        if let Err(err) = model.park_npu() {
            if was_owner && model.residency() == ResidencyState::Active {
                self.scheduler.commit_owner(handle);
            }
            return Err(err);
        }
        Ok(())
    }

    /// Activate a model (parking any idle prior exclusive NPU owner first).
    ///
    /// Fails fast if another transition is in flight or if another exclusive NPU owner currently
    /// holds an active inference lease.
    pub fn activate(&self, handle: ModelHandle) -> Result<(), TtsError> {
        let _tx = TransitionGuard::try_acquire(&self.transition_in_progress)?;
        let model = self.lookup_slot(handle)?;
        if model.npu_policy() == NpuPolicy::ExclusiveNpu {
            self.park_prior_owner_if_needed(handle)?;
            model.activate_npu()?;
            self.scheduler.commit_owner(handle);
        } else {
            model.activate_npu()?;
        }
        Ok(())
    }

    /// Acquire an RAII inference lease for `handle`.
    ///
    /// - Fast path: if `handle` is already the exclusive NPU owner and `Active`, increments
    ///   `active_leases` under a single short scheduler lock without acquiring `TransitionGuard`.
    /// - Slow path: acquires [`TransitionGuard`] (fails fast on contention), parks any idle
    ///   prior exclusive owner, activates `handle` if `Parked`, and atomically commits ownership
    ///   + begins the lease.
    /// - For `CoResident` models: activates if `Parked` and returns an untracked guard without
    ///   displacing the exclusive NPU owner.
    pub fn acquire_npu_lease(&self, handle: ModelHandle) -> Result<NpuLeaseGuard, TtsError> {
        // Fast path for already-active exclusive owner.
        {
            let model = self.lookup_slot(handle)?;
            if model.npu_policy() == NpuPolicy::CoResident {
                if model.residency() == ResidencyState::Active {
                    return Ok(NpuLeaseGuard::untracked(handle));
                }
            } else if model.residency() == ResidencyState::Active {
                if let Some(guard) = self.scheduler.try_begin_lease_for_owner(handle) {
                    return Ok(guard);
                }
            }
        }

        // Slow path guarded by fail-fast `TransitionGuard`.
        let _tx = TransitionGuard::try_acquire(&self.transition_in_progress)?;
        let model = self.lookup_slot(handle)?;
        if model.npu_policy() == NpuPolicy::CoResident {
            if model.residency() != ResidencyState::Active {
                model.activate_npu()?;
            }
            return Ok(NpuLeaseGuard::untracked(handle));
        }
        self.park_prior_owner_if_needed(handle)?;
        if model.residency() != ResidencyState::Active {
            model.activate_npu()?;
        }
        Ok(self.scheduler.commit_owner_and_begin_lease(handle))
    }

    pub fn get_model(&self, handle: ModelHandle) -> Result<Arc<dyn LoadedModel>, TtsError> {
        self.lookup_slot(handle)
    }

    pub fn get_typed<T: LoadedModel + 'static>(&self, handle: ModelHandle) -> Result<Arc<T>, TtsError> {
        let model = self.lookup_slot(handle)?;
        let arch = model.arch().to_owned();
        model
            .into_any_arc()
            .downcast::<T>()
            .map_err(|_| TtsError::InvalidModel(format!("model handle type mismatch for arch `{arch}`")))
    }

    pub fn list_models(&self) -> Vec<LoadedModelInfo> {
        let snapshots: Vec<(ModelHandle, Arc<dyn LoadedModel>)> = {
            let slots = self.slots.read().unwrap_or_else(|e| e.into_inner());
            slots
                .iter()
                .enumerate()
                .filter_map(|(idx, slot)| {
                    slot.model.as_ref().map(|m| {
                        (
                            ModelHandle {
                                slot: idx as u32,
                                generation: slot.generation,
                            },
                            Arc::clone(m),
                        )
                    })
                })
                .collect()
        };
        snapshots
            .into_iter()
            .map(|(handle, model)| LoadedModelInfo {
                handle,
                model_id: model.model_id().to_owned(),
                arch: model.arch().to_owned(),
                npu_policy: model.npu_policy(),
                residency: model.residency(),
                memory_footprint: model.memory_footprint(),
                healthy: model.is_healthy(),
            })
            .collect()
    }

    pub fn npu_owner(&self) -> Option<ModelHandle> {
        self.scheduler.current_owner()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    struct FakeModel {
        id: String,
        arch: String,
        policy: NpuPolicy,
        residency: AtomicU8,
        park_calls: AtomicUsize,
        activate_calls: AtomicUsize,
        fail_park: AtomicBool,
        on_drop: Option<Box<dyn Fn() + Send + Sync>>,
    }

    impl FakeModel {
        fn new(id: &str, arch: &str, policy: NpuPolicy) -> Self {
            Self {
                id: id.into(),
                arch: arch.into(),
                policy,
                residency: AtomicU8::new(ResidencyState::Active as u8),
                park_calls: AtomicUsize::new(0),
                activate_calls: AtomicUsize::new(0),
                fail_park: AtomicBool::new(false),
                on_drop: None,
            }
        }
    }

    impl Drop for FakeModel {
        fn drop(&mut self) {
            if let Some(cb) = self.on_drop.take() {
                cb();
            }
        }
    }

    impl LoadedModel for FakeModel {
        fn model_id(&self) -> &str {
            &self.id
        }

        fn arch(&self) -> &str {
            &self.arch
        }

        fn npu_policy(&self) -> NpuPolicy {
            self.policy
        }

        fn residency(&self) -> ResidencyState {
            match self.residency.load(Ordering::Acquire) {
                0 => ResidencyState::Active,
                1 => ResidencyState::Parked,
                _ => ResidencyState::Unloaded,
            }
        }

        fn memory_footprint(&self) -> MemoryFootprint {
            MemoryFootprint {
                mmap_bytes: 1024,
                cpu_ram_bytes: 2048,
                npu_bytes: if self.policy == NpuPolicy::ExclusiveNpu {
                    4096
                } else {
                    0
                },
            }
        }

        fn park_npu(&self) -> Result<(), TtsError> {
            self.park_calls.fetch_add(1, Ordering::AcqRel);
            if self.fail_park.load(Ordering::Acquire) {
                return Err(TtsError::Internal("park failed".into()));
            }
            self.residency
                .store(ResidencyState::Parked as u8, Ordering::Release);
            Ok(())
        }

        fn activate_npu(&self) -> Result<(), TtsError> {
            self.activate_calls.fetch_add(1, Ordering::AcqRel);
            self.residency
                .store(ResidencyState::Active as u8, Ordering::Release);
            Ok(())
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
            self
        }
    }

    struct FakeFactory {
        arch: &'static str,
        policy: NpuPolicy,
    }

    impl ModelFactory for FakeFactory {
        fn supports_arch(&self, arch: &str) -> bool {
            arch == self.arch
        }

        fn npu_policy(&self) -> NpuPolicy {
            self.policy
        }

        fn load(&self, req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
            let id = match req.source {
                ModelSource::FilePath(p) => p.as_str(),
                _ => "fd",
            };
            Ok(Arc::new(FakeModel::new(id, self.arch, self.policy)))
        }
    }

    #[test]
    fn model_handle_raw_roundtrip_rejects_zero_generation() {
        assert!(ModelHandle::from_raw(0).is_none());
        assert!(ModelHandle::from_raw(42).is_none());
        let h = ModelHandle {
            slot: 7,
            generation: 3,
        };
        assert_eq!(ModelHandle::from_raw(h.to_raw()), Some(h));
    }

    #[test]
    fn generational_handle_rejects_stale_access_after_unload() {
        let rt = EngineRuntime::new(DeviceProfile::probe());
        let h1 = rt
            .register_loaded(Arc::new(FakeModel::new("m1", "mock", NpuPolicy::CoResident)))
            .unwrap();
        rt.unload(h1).unwrap();
        assert!(rt.get_model(h1).is_err());
        assert!(rt.unload(h1).is_err());

        // Reusing the freed slot must produce a different generation.
        let h2 = rt
            .register_loaded(Arc::new(FakeModel::new("m2", "mock", NpuPolicy::CoResident)))
            .unwrap();
        assert_eq!(h1.slot(), h2.slot());
        assert_ne!(h1.generation(), h2.generation());
        assert!(rt.get_model(h1).is_err());
        assert_eq!(rt.get_model(h2).unwrap().model_id(), "m2");
    }

    #[test]
    fn exclusive_npu_auto_parks_idle_owner_and_fails_fast_when_leased() {
        let rt = EngineRuntime::new(DeviceProfile::probe());
        rt.register_factory(Arc::new(FakeFactory {
            arch: "npu_a",
            policy: NpuPolicy::ExclusiveNpu,
        }));
        rt.register_factory(Arc::new(FakeFactory {
            arch: "co_b",
            policy: NpuPolicy::CoResident,
        }));

        let src_a = ModelSource::FilePath("model_a".into());
        let src_b = ModelSource::FilePath("model_b".into());
        let src_c = ModelSource::FilePath("model_c".into());

        let ha = rt
            .load_with_arch("npu_a", &src_a, Path::new("."), ModelLoadConfig::default())
            .unwrap();
        let hb = rt
            .load_with_arch("co_b", &src_b, Path::new("."), ModelLoadConfig::default())
            .unwrap();
        assert_eq!(rt.npu_owner(), Some(ha));

        // CoResident model never steals ownership.
        let _gb = rt.acquire_npu_lease(hb).unwrap();
        assert_eq!(rt.npu_owner(), Some(ha));

        // Hold an active exclusive lease on A -> B/C cannot steal, park, or unload A.
        let ga = rt.acquire_npu_lease(ha).unwrap();
        assert!(rt.park(ha).is_err());
        assert!(rt.unload(ha).is_err());
        let busy_err = rt
            .load_with_arch("npu_a", &src_c, Path::new("."), ModelLoadConfig::default())
            .unwrap_err();
        assert!(matches!(busy_err, TtsError::Internal(_)));
        assert_eq!(rt.npu_owner(), Some(ha));

        // Release lease -> loading C automatically parks idle A.
        drop(ga);
        let hc = rt
            .load_with_arch("npu_a", &src_c, Path::new("."), ModelLoadConfig::default())
            .unwrap();
        assert_eq!(rt.npu_owner(), Some(hc));
        let ma = rt.get_typed::<FakeModel>(ha).unwrap();
        assert_eq!(ma.residency(), ResidencyState::Parked);
        assert_eq!(ma.park_calls.load(Ordering::Acquire), 1);

        // Acquiring a lease on parked A parks C and reactivates A atomically.
        let ga2 = rt.acquire_npu_lease(ha).unwrap();
        assert_eq!(rt.npu_owner(), Some(ha));
        assert_eq!(ma.residency(), ResidencyState::Active);
        assert_eq!(ma.activate_calls.load(Ordering::Acquire), 1);
        assert_eq!(
            rt.get_typed::<FakeModel>(hc).unwrap().residency(),
            ResidencyState::Parked
        );
        drop(ga2);

        // Type mismatch on downcast returns InvalidModel.
        struct OtherModel;
        impl LoadedModel for OtherModel {
            fn model_id(&self) -> &str { "" }
            fn arch(&self) -> &str { "" }
            fn npu_policy(&self) -> NpuPolicy { NpuPolicy::CoResident }
            fn residency(&self) -> ResidencyState { ResidencyState::Active }
            fn memory_footprint(&self) -> MemoryFootprint { MemoryFootprint::default() }
            fn park_npu(&self) -> Result<(), TtsError> { Ok(()) }
            fn activate_npu(&self) -> Result<(), TtsError> { Ok(()) }
            fn as_any(&self) -> &dyn Any { self }
            fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> { self }
        }
        assert!(matches!(
            rt.get_typed::<OtherModel>(ha),
            Err(TtsError::InvalidModel(_))
        ));
    }

    #[test]
    fn unload_drops_model_strictly_outside_runtime_locks() {
        let rt = Arc::new(EngineRuntime::new(DeviceProfile::probe()));
        let rt_in_drop = Arc::clone(&rt);
        let saw_unloaded_in_drop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&saw_unloaded_in_drop);

        let mut model = FakeModel::new("drop_probe", "probe", NpuPolicy::ExclusiveNpu);
        model.on_drop = Some(Box::new(move || {
            // Re-entering `list_models()` (and `npu_owner()`) must not deadlock!
            let list = rt_in_drop.list_models();
            assert!(list.is_empty());
            assert_eq!(rt_in_drop.npu_owner(), None);
            flag.store(true, Ordering::Release);
        }));
        let h = rt.register_loaded(Arc::new(model)).unwrap();
        rt.unload(h).unwrap();
        assert!(saw_unloaded_in_drop.load(Ordering::Acquire));
    }

    #[test]
    fn park_failure_preserves_owner_when_still_active() {
        let rt = EngineRuntime::new(DeviceProfile::probe());
        let m = Arc::new(FakeModel::new("sticky", "npu", NpuPolicy::ExclusiveNpu));
        m.fail_park.store(true, Ordering::Release);
        let h = rt.register_loaded(m).unwrap();
        assert_eq!(rt.npu_owner(), Some(h));
        assert!(rt.park(h).is_err());
        assert_eq!(rt.npu_owner(), Some(h));
    }

    #[test]
    fn reentrant_transition_in_park_fails_fast_instead_of_deadlocking() {
        struct ReentrantParkModel {
            rt: Arc<EngineRuntime>,
            self_handle: std::sync::OnceLock<ModelHandle>,
            reentrant_err: std::sync::Mutex<Option<String>>,
        }
        impl LoadedModel for ReentrantParkModel {
            fn model_id(&self) -> &str { "reentrant" }
            fn arch(&self) -> &str { "npu" }
            fn npu_policy(&self) -> NpuPolicy { NpuPolicy::ExclusiveNpu }
            fn residency(&self) -> ResidencyState { ResidencyState::Active }
            fn memory_footprint(&self) -> MemoryFootprint { MemoryFootprint::default() }
            fn park_npu(&self) -> Result<(), TtsError> {
                let h = *self.self_handle.get().unwrap();
                let err = self.rt.unload(h).unwrap_err();
                *self.reentrant_err.lock().unwrap() = Some(err.to_string());
                // Also verify activate fails fast instead of blocking/deadlocking.
                assert!(matches!(self.rt.activate(h), Err(TtsError::Internal(_))));
                Err(err)
            }
            fn activate_npu(&self) -> Result<(), TtsError> { Ok(()) }
            fn as_any(&self) -> &dyn Any { self }
            fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> { self }
        }

        let rt = Arc::new(EngineRuntime::new(DeviceProfile::probe()));
        let model = Arc::new(ReentrantParkModel {
            rt: Arc::clone(&rt),
            self_handle: std::sync::OnceLock::new(),
            reentrant_err: std::sync::Mutex::new(None),
        });
        let h = rt.register_loaded(Arc::clone(&model) as Arc<dyn LoadedModel>).unwrap();
        model.self_handle.set(h).unwrap();

        let err = rt.park(h).unwrap_err();
        assert!(err.to_string().contains("busy"), "unexpected error: {err}");
        assert!(model
            .reentrant_err
            .lock()
            .unwrap()
            .as_deref()
            .is_some_and(|s| s.contains("busy")));
        assert_eq!(rt.npu_owner(), Some(h));
    }

    #[test]
    fn duplicate_exclusive_registration_is_rejected() {
        let rt = EngineRuntime::new(DeviceProfile::probe());
        let m = Arc::new(FakeModel::new("dup_npu", "npu", NpuPolicy::ExclusiveNpu));
        let h = rt
            .register_loaded(Arc::clone(&m) as Arc<dyn LoadedModel>)
            .unwrap();
        let err = rt
            .register_loaded(Arc::clone(&m) as Arc<dyn LoadedModel>)
            .unwrap_err();
        assert!(matches!(err, TtsError::InvalidArgument(_)));
        assert_eq!(rt.npu_owner(), Some(h));
        assert_eq!(rt.list_models().len(), 1);

        // Even while Parked, registering the same exclusive instance again must be rejected.
        rt.park(h).unwrap();
        let err_parked = rt
            .register_loaded(Arc::clone(&m) as Arc<dyn LoadedModel>)
            .unwrap_err();
        assert!(matches!(err_parked, TtsError::InvalidArgument(_)));
        assert_eq!(rt.list_models().len(), 1);
    }

    #[test]
    fn exclusive_load_fails_fast_before_factory_load_when_prior_owner_leased() {
        struct CountingFactory {
            calls: Arc<AtomicUsize>,
            saw_prior_parked: Arc<AtomicBool>,
            prior: Arc<FakeModel>,
        }
        impl ModelFactory for CountingFactory {
            fn supports_arch(&self, arch: &str) -> bool {
                arch == "npu_counted"
            }
            fn npu_policy(&self) -> NpuPolicy {
                NpuPolicy::ExclusiveNpu
            }
            fn load(&self, _req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
                self.calls.fetch_add(1, Ordering::AcqRel);
                self.saw_prior_parked.store(
                    self.prior.residency() == ResidencyState::Parked,
                    Ordering::Release,
                );
                Ok(Arc::new(FakeModel::new(
                    "new_npu",
                    "npu_counted",
                    NpuPolicy::ExclusiveNpu,
                )))
            }
        }

        let rt = EngineRuntime::new(DeviceProfile::probe());
        let prior = Arc::new(FakeModel::new("prior_npu", "npu", NpuPolicy::ExclusiveNpu));
        let h_prior = rt
            .register_loaded(Arc::clone(&prior) as Arc<dyn LoadedModel>)
            .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let saw_prior_parked = Arc::new(AtomicBool::new(false));
        rt.register_factory(Arc::new(CountingFactory {
            calls: Arc::clone(&calls),
            saw_prior_parked: Arc::clone(&saw_prior_parked),
            prior: Arc::clone(&prior),
        }));

        let src = ModelSource::FilePath("new.qtts".into());
        let lease = rt.acquire_npu_lease(h_prior).unwrap();
        let err = rt
            .load_with_arch("npu_counted", &src, Path::new("."), ModelLoadConfig::default())
            .unwrap_err();
        assert!(matches!(err, TtsError::Internal(_)));
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "factory.load() MUST NOT be called when prior exclusive owner holds an active lease"
        );
        assert_eq!(prior.residency(), ResidencyState::Active);

        // Once lease drops, prior owner MUST be parked BEFORE factory.load() executes.
        drop(lease);
        let h_new = rt
            .load_with_arch("npu_counted", &src, Path::new("."), ModelLoadConfig::default())
            .unwrap();
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert!(saw_prior_parked.load(Ordering::Acquire));
        assert_eq!(rt.npu_owner(), Some(h_new));
    }

    #[test]
    fn protected_handle_rejects_raw_unload_and_allows_unload_protected() {
        let rt = EngineRuntime::new(DeviceProfile::probe());
        let tok = rt
            .register_protected(Arc::new(FakeModel::new(
                "svc_owned",
                "npu",
                NpuPolicy::ExclusiveNpu,
            )))
            .unwrap();
        let h = tok.handle();
        assert_eq!(rt.npu_owner(), Some(h));
        let err = rt.unload(h).unwrap_err();
        assert!(matches!(err, TtsError::InvalidArgument(_)));
        assert_eq!(rt.npu_owner(), Some(h));
        assert!(rt.get_model(h).is_ok());

        // Active lease returns the unconsumed token alongside the busy error.
        let lease = rt.acquire_npu_lease(h).unwrap();
        let (tok, busy_err) = match rt.unload_protected_take(tok) {
            Ok(_) => panic!("unload_protected_take must fail while leased"),
            Err(pair) => pair,
        };
        assert!(matches!(busy_err, TtsError::Internal(_)));
        assert_eq!(tok.handle(), h);
        assert_eq!(rt.npu_owner(), Some(h));
        drop(lease);

        let removed = rt.unload_protected_take(tok).unwrap();
        assert_eq!(removed.residency(), ResidencyState::Parked);
        assert_eq!(rt.npu_owner(), None);
        assert!(rt.get_model(h).is_err());
    }

    #[test]
    fn unloading_exclusive_model_parks_before_removal_and_keeps_slot_on_park_failure() {
        let rt = EngineRuntime::new(DeviceProfile::probe());
        let a = Arc::new(FakeModel::new("model_a", "npu", NpuPolicy::ExclusiveNpu));
        let b = Arc::new(FakeModel::new("model_b", "npu", NpuPolicy::ExclusiveNpu));
        b.residency
            .store(ResidencyState::Parked as u8, Ordering::Release);

        let ha = rt
            .register_loaded(Arc::clone(&a) as Arc<dyn LoadedModel>)
            .unwrap();
        let hb = rt
            .register_loaded(Arc::clone(&b) as Arc<dyn LoadedModel>)
            .unwrap();
        assert_eq!(rt.npu_owner(), Some(ha));

        // If park_npu() fails during unload, A MUST stay registered and keep ownership.
        a.fail_park.store(true, Ordering::Release);
        let err = match rt.unload_take(ha) {
            Ok(_) => panic!("unload_take must fail when park_npu fails"),
            Err(err) => err,
        };
        assert!(matches!(err, TtsError::Internal(_)));
        assert_eq!(a.park_calls.load(Ordering::Acquire), 1);
        assert_eq!(a.residency(), ResidencyState::Active);
        assert_eq!(rt.npu_owner(), Some(ha));
        assert!(rt.get_model(ha).is_ok());

        // Once park succeeds, A is parked BEFORE slot removal (even with retained Arc clone)
        // and B can then activate cleanly with A already Parked.
        a.fail_park.store(false, Ordering::Release);
        let removed_a = rt.unload_take(ha).unwrap();
        assert_eq!(a.residency(), ResidencyState::Parked);
        assert_eq!(a.park_calls.load(Ordering::Acquire), 2);
        assert!(rt.get_model(ha).is_err());
        assert_eq!(rt.npu_owner(), None);
        assert!(Arc::ptr_eq(
            &(Arc::clone(&a) as Arc<dyn LoadedModel>),
            &removed_a
        ));

        rt.activate(hb).unwrap();
        assert_eq!(a.residency(), ResidencyState::Parked);
        assert_eq!(b.residency(), ResidencyState::Active);
        assert_eq!(rt.npu_owner(), Some(hb));
    }

    #[test]
    fn coresident_unload_succeeds_during_exclusive_transition() {
        use std::sync::Barrier;

        struct BlockingParkModel {
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
            residency: AtomicU8,
        }
        impl LoadedModel for BlockingParkModel {
            fn model_id(&self) -> &str {
                "blocking_ex"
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
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
                self
            }
        }

        let rt = Arc::new(EngineRuntime::new(DeviceProfile::probe()));
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let ex = Arc::new(BlockingParkModel {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            residency: AtomicU8::new(ResidencyState::Active as u8),
        });
        let h_ex = rt.register_loaded(ex).unwrap();
        let co_tok = rt
            .register_protected(Arc::new(FakeModel::new(
                "co_proxy",
                "prosody_lm",
                NpuPolicy::CoResident,
            )))
            .unwrap();
        let h_co = co_tok.handle();

        let rt_bg = Arc::clone(&rt);
        let t = std::thread::spawn(move || rt_bg.park(h_ex));
        entered.wait(); // TransitionGuard is now held by thread `t`.

        // Unloading CoResident model MUST succeed without blocking or hitting TransitionGuard!
        rt.unload_protected(co_tok).unwrap();
        assert!(rt.get_model(h_co).is_err());

        release.wait();
        t.join().unwrap().unwrap();
        assert!(rt.unload(h_ex).is_ok());
    }

    #[test]
    fn protected_handle_from_other_runtime_cannot_unload_slot() {
        let rt_a = EngineRuntime::new(DeviceProfile::probe());
        let rt_b = EngineRuntime::new(DeviceProfile::probe());

        let tok_a = rt_a
            .register_protected(Arc::new(FakeModel::new(
                "svc_a",
                "voxcpm15",
                NpuPolicy::ExclusiveNpu,
            )))
            .unwrap();
        let tok_b = rt_b
            .register_protected(Arc::new(FakeModel::new(
                "svc_b",
                "voxcpm15",
                NpuPolicy::ExclusiveNpu,
            )))
            .unwrap();
        // Both are slot=0, generation=1, yet have distinct globally unique capabilities.
        assert_eq!(tok_a.handle(), tok_b.handle());

        let (tok_b, err) = rt_a.unload_protected(tok_b).unwrap_err();
        assert!(matches!(err, TtsError::InvalidArgument(_)));
        assert!(rt_a.get_model(tok_a.handle()).is_ok());

        // Each runtime accepts only its own token.
        rt_a.unload_protected(tok_a).unwrap();
        rt_b.unload_protected(tok_b).unwrap();
    }
}
