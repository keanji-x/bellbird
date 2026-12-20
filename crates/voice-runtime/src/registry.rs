//! Model-agnostic multi-model lifecycle registry (`EngineRuntime`).
//!
//! Strictly separates:
//! - Thin lifecycle management ([`LoadedModel`], [`ModelHandle`], [`ModelFactory`]), and
//! - Strongly typed modality-specific inference traits (downcast via [`EngineRuntime::get_typed`]).
//!
//! Short-lock discipline:
//! - `slots`, `factories`, and `NpuScheduler` locks are never held across `factory.load()`,
//!   `park_npu()`, `activate_npu()`, or `Drop` of an `Arc<dyn LoadedModel>`.
//! - Lock order when multiple locks are needed: `transition_lock` -> (short `slots` OR short
//!   `scheduler` lock). Never nest `slots` and `scheduler`.

use std::any::Any;
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use voice_contract::{ModelSource, ThermalLevel, TtsError};
use voice_hal::DeviceProfile;

use crate::package::WeightPackage;
use crate::scheduler::{MemoryFootprint, NpuLeaseGuard, NpuPolicy, NpuScheduler, ResidencyState};
use crate::ModelLoadConfig;

/// Generational handle preventing ABA reuse across model unload/reload cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelHandle {
    slot: u32,
    generation: u32,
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
    fn load(&self, req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError>;
}

struct Slot {
    generation: u32,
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
    transition_lock: Mutex<()>,
}

impl EngineRuntime {
    pub fn new(device: DeviceProfile) -> Self {
        Self {
            device,
            thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)),
            factories: RwLock::new(Vec::new()),
            slots: RwLock::new(Vec::new()),
            scheduler: Arc::new(NpuScheduler::new()),
            transition_lock: Mutex::new(()),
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

    fn insert_slot(&self, model: Arc<dyn LoadedModel>) -> Result<ModelHandle, TtsError> {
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
                slot.model = Some(model);
                return Ok(handle);
            }
        }
        let idx = u32::try_from(slots.len())
            .map_err(|_| TtsError::Internal("model registry slot capacity exhausted".into()))?;
        slots.push(Slot {
            generation: 1,
            model: Some(model),
        });
        Ok(ModelHandle {
            slot: idx,
            generation: 1,
        })
    }

    /// Park any idle prior exclusive NPU owner (caller must hold `transition_lock`).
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

    /// Open a `.qtts` [`WeightPackage`], dispatch by `package.arch_str()` to a registered
    /// factory (outside locks), and register the resulting model handle.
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
        let model = factory.load(&req)?;
        self.register_loaded(model)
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
        let model = factory.load(&req)?;
        self.register_loaded(model)
    }

    /// Register an already-constructed [`LoadedModel`] instance.
    ///
    /// If the model is `ExclusiveNpu` and `Active`, fails fast if another exclusive owner has an
    /// active inference lease, or parks the idle prior owner before claiming ownership.
    pub fn register_loaded(&self, model: Arc<dyn LoadedModel>) -> Result<ModelHandle, TtsError> {
        let needs_exclusive =
            model.npu_policy() == NpuPolicy::ExclusiveNpu && model.residency() == ResidencyState::Active;
        if !needs_exclusive {
            return self.insert_slot(model);
        }

        let result = {
            let _tx = self.transition_lock.lock().unwrap_or_else(|e| e.into_inner());
            // Use sentinel handle (slot=u32::MAX, gen=0) so any existing owner is treated as `other`.
            let sentinel = ModelHandle {
                slot: u32::MAX,
                generation: 0,
            };
            self.park_prior_owner_if_needed(sentinel)?;
            let handle = self.insert_slot(Arc::clone(&model))?;
            self.scheduler.commit_owner(handle);
            Ok(handle)
        };
        // Drop `model` outside all locks if registration failed.
        if result.is_err() {
            drop(model);
        }
        result
    }

    /// Unload a model by handle, dropping its `Arc<dyn LoadedModel>` strictly outside all locks.
    ///
    /// Fails fast if `handle` currently holds an active exclusive NPU inference lease.
    pub fn unload(&self, handle: ModelHandle) -> Result<(), TtsError> {
        let removed = {
            let _tx = self.transition_lock.lock().unwrap_or_else(|e| e.into_inner());
            // Verify handle exists before touching scheduler state.
            let _ = self.lookup_slot(handle)?;
            self.scheduler.clear_owner_if(handle)?;
            let mut slots = self.slots.write().unwrap_or_else(|e| e.into_inner());
            let slot = slots
                .get_mut(handle.slot as usize)
                .ok_or_else(|| Self::invalid_handle_error(handle))?;
            if slot.generation != handle.generation {
                return Err(Self::invalid_handle_error(handle));
            }
            let model = slot.model.take();
            let next_gen = slot.generation.wrapping_add(1);
            slot.generation = if next_gen == 0 { 1 } else { next_gen };
            model
        };
        // Drop removed model strictly outside `transition_lock`, `slots`, and `scheduler` locks.
        drop(removed);
        Ok(())
    }

    /// Park a model's accelerator resources.
    ///
    /// Fails fast if `handle` currently holds an active exclusive NPU inference lease.
    pub fn park(&self, handle: ModelHandle) -> Result<(), TtsError> {
        let _tx = self.transition_lock.lock().unwrap_or_else(|e| e.into_inner());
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
    /// Fails fast if another exclusive NPU owner currently holds an active inference lease.
    pub fn activate(&self, handle: ModelHandle) -> Result<(), TtsError> {
        let _tx = self.transition_lock.lock().unwrap_or_else(|e| e.into_inner());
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
    ///   `active_leases` under a single short scheduler lock without acquiring `transition_lock`.
    /// - Slow path: acquires `transition_lock`, parks any idle prior exclusive owner, activates
    ///   `handle` if `Parked`, and atomically commits ownership + begins the lease.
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

        // Slow path serialized by `transition_lock`.
        let _tx = self.transition_lock.lock().unwrap_or_else(|e| e.into_inner());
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
}
