//! Layer 2: Cross-platform Global Singleton Voice Service implementing the 6 frozen APIs.

mod alignment;
use alignment::ReaderAlignment;
mod source_key;
use source_key::ModelSourceKey;

pub mod ffi;
pub mod music;

use music::{
    MusicRequestParams, MusicRunner, MusicStreamHandle, RollingAnchorStore, MUSIC_SAMPLE_RATE,
};

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use voice_contract::{
    CancelToken, ChunkMeta, ModelSource, ProsodyControlIntent, SynthesisRequest, ThermalLevel,
    TtsError, VoiceInfo,
};
use voice_hal::DeviceProfile;
pub use voice_models::factory::{OutputMode, TtsRegistration};
#[cfg(feature = "mock-backend")]
use voice_models::mock::MockModelFactory;
#[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
#[cfg(test)]
use voice_models::mock::MockPipeline;
use voice_models::style::{builtin_style_presets, StylePreset};
use voice_models::voice_store::StoredVoiceMeta;
use voice_models::{BatchSynthesisPipeline, PipelineDiagnostics, VoiceAnchorStore, VoicePipeline};
use voice_runtime::package::QttsContainer;
use voice_runtime::stream::{BatchChunkMeta, BatchPcmStream, PcmStream};
#[cfg(any(feature = "voxcpm", feature = "ming", feature = "ace"))]
use voice_runtime::ModelLoadRequest;
pub use voice_runtime::{
    EngineRuntime, LoadedModel, LoadedModelInfo, ModelHandle, ModelLoadConfig, NpuLeaseGuard,
    NpuPolicy, ProtectedHandle, ResidencyState,
};

/// Opaque Pull-mode stream handle exposed across the contract boundary.
///
/// Field declaration order guarantees `inner` (the background worker stream) drops BEFORE
/// `_active_stream` and `_lease`, so the worker exits completely before releasing active-stream
/// tracking or exclusive NPU ownership.
pub struct StreamHandle {
    inner: Box<dyn PcmStream>,
    alignment: ReaderAlignment,
    _active_stream: Option<ActiveStreamGuard>,
    _lease: Option<NpuLeaseGuard>,
}

/// RAII counter pinning the currently bound default engine against hot-reload reset regardless
/// of the model's NPU residency policy (`CpuOnly`, `CoResident`, `ExclusiveNpu`, or mock).
pub(crate) struct ActiveStreamGuard(Arc<AtomicUsize>);

impl ActiveStreamGuard {
    pub(crate) fn acquire(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}

impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Maximum number of sentences accepted in a single batched synthesis request.
pub const MAX_BATCH_SENTENCES: usize = 256;
/// Maximum total UTF-8 byte length across all sentences in a single batched synthesis request.
pub const MAX_BATCH_TOTAL_BYTES: usize = 256 * 1024;

/// Opaque Pull-mode multi-sentence batched stream handle (`Hybrid B=4` batch streaming).
///
/// Field declaration order guarantees `inner` drops BEFORE `_active_stream` and `_lease`.
pub struct BatchStreamHandle {
    inner: Box<dyn BatchPcmStream>,
    alignment: ReaderAlignment,
    _active_stream: Option<ActiveStreamGuard>,
    _lease: Option<NpuLeaseGuard>,
}

/// Active primary model modality loaded into the service singleton.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelModality {
    Unknown = 0,
    Tts = 1,
    Music = 2,
}

struct DefaultTtsBinding {
    protected: ProtectedHandle,
    output: OutputMode,
    pipeline: Arc<dyn VoicePipeline>,
    thermal: Arc<AtomicU8>,
    source: ModelSourceKey,
    active_streams: Arc<AtomicUsize>,
}

struct DefaultMusicBinding {
    protected: ProtectedHandle,
    model: Arc<dyn LoadedModel>,
    runner: Arc<dyn MusicRunner>,
    rolling_anchor: Arc<Mutex<RollingAnchorStore>>,
    thermal: Arc<AtomicU8>,
    source: ModelSourceKey,
    active_streams: Arc<AtomicUsize>,
}

#[derive(Clone)]
struct DefaultTtsView {
    handle: ModelHandle,
    pipeline: Arc<dyn VoicePipeline>,
    thermal: Arc<AtomicU8>,
}

static GLOBAL_RUNTIME: OnceLock<EngineRuntime> = OnceLock::new();
static DEFAULT_TTS_SLOT: RwLock<Option<DefaultTtsBinding>> = RwLock::new(None);
static DEFAULT_MUSIC_SLOT: RwLock<Option<DefaultMusicBinding>> = RwLock::new(None);
/// Persisted `voices_dir` configured before or after `init_engine`.
static GLOBAL_VOICES_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);
/// Serializes applying `GLOBAL_VOICES_DIR` with `DEFAULT_TTS_SLOT` publication.
/// Lock order: `INIT_MUTEX` -> `VOICES_DIR_APPLY_MUTEX` -> (`GLOBAL_VOICES_DIR` | `DEFAULT_TTS_SLOT`).
static VOICES_DIR_APPLY_MUTEX: Mutex<()> = Mutex::new(());
static INIT_MUTEX: Mutex<()> = Mutex::new(());
#[cfg(feature = "ace")]
static ACE_FACTORY_OVERRIDE: RwLock<Option<Arc<dyn voice_runtime::ModelFactory>>> =
    RwLock::new(None);

/// Register a platform-specific [`voice_runtime::ModelFactory`] override for `ace_music`
/// (e.g. `AppleAceModelFactory` on Apple Silicon). Unset deployments fall back to
/// [`voice_ace::AceModelFactory`].
#[cfg(feature = "ace")]
pub fn register_ace_model_factory(factory: Arc<dyn voice_runtime::ModelFactory>) {
    let mut slot = ACE_FACTORY_OVERRIDE
        .write()
        .unwrap_or_else(|e| e.into_inner());
    *slot = Some(factory);
}

/// Resolve the active `ace_music` model factory (registered override or default QNN factory).
#[cfg(feature = "ace")]
pub fn ace_model_factory() -> Arc<dyn voice_runtime::ModelFactory> {
    ACE_FACTORY_OVERRIDE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_else(|| Arc::new(voice_ace::AceModelFactory))
}

type TtsFactoryOverride = fn(OutputMode) -> TtsRegistration;
static TTS_FACTORY_OVERRIDES: RwLock<Vec<(&'static str, TtsFactoryOverride)>> =
    RwLock::new(Vec::new());

/// Register a platform-specific [`TtsRegistration`] factory override for a primary TTS
/// architecture key (e.g. `"ming_dense"`, `"voxcpm2"`).
///
/// Upserts idempotently by `arch`; empty or whitespace-only keys are ignored. Unset
/// architectures fall back to their default Cargo-feature factory.
pub fn register_tts_factory_override(
    arch: &'static str,
    build: fn(OutputMode) -> TtsRegistration,
) {
    let key = arch.trim();
    if key.is_empty() {
        return;
    }
    let mut slots = TTS_FACTORY_OVERRIDES
        .write()
        .unwrap_or_else(|e| e.into_inner());
    if let Some((_, existing)) = slots.iter_mut().find(|(k, _)| *k == key) {
        *existing = build;
    } else {
        slots.push((key, build));
    }
}

#[cfg(any(feature = "voxcpm", feature = "ming"))]
fn tts_factory_override(arch: &str) -> Option<TtsFactoryOverride> {
    TTS_FACTORY_OVERRIDES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(k, _)| *k == arch)
        .map(|(_, build)| *build)
}

#[cfg(any(feature = "voxcpm", feature = "ming"))]
fn resolve_tts_registration(arch: &'static str, output: OutputMode) -> TtsRegistration {
    if let Some(build) = tts_factory_override(arch) {
        return build(output);
    }
    match arch {
        #[cfg(feature = "ming")]
        "ming_dense" => TtsRegistration::new(voice_ming::MingFactory(output)),
        #[cfg(feature = "voxcpm")]
        "voxcpm2" => TtsRegistration::new(match output {
            OutputMode::Contract => voice_voxcpm::VoxCpmModelFactory::contract(),
            OutputMode::Native => voice_voxcpm::VoxCpmModelFactory::native(),
        }),
        _ => unreachable!("unsupported primary TTS arch: {arch}"),
    }
}

#[cfg(any(feature = "voxcpm", feature = "ming"))]
struct LiveTtsFactory {
    arch: &'static str,
    output: OutputMode,
}

#[cfg(any(feature = "voxcpm", feature = "ming"))]
impl voice_runtime::ModelFactory for LiveTtsFactory {
    fn supports_arch(&self, arch: &str) -> bool {
        resolve_tts_registration(self.arch, self.output)
            .factory()
            .supports_arch(arch)
    }
    /// Always report [`NpuPolicy::ExclusiveNpu`] (matching both `MingFactory` and
    /// `VoxCpmModelFactory`) to prevent a TOCTOU window where an override swapped between
    /// `npu_policy()` and `load()` could bypass exclusive NPU admission.
    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::ExclusiveNpu
    }
    fn load(&self, req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
        resolve_tts_registration(self.arch, self.output)
            .factory()
            .load(req)
    }
}

/// Serializes tests in `voice-service` that mutate process-global runtime/service state so
/// `cargo test -p voice-service` is 100% deterministic under default parallel execution.
#[cfg(test)]
pub(crate) static TEST_GLOBAL_SERVICE_LOCK: Mutex<()> = Mutex::new(());

/// Single source of truth for primary TTS model registrations enabled by Cargo features.
///
/// Shared by both the App/FFI singleton ([`init_engine`] / [`runtime`]) and `voice-cli`
/// ([`open_tts_pipeline`]). Adding a new TTS model crate here lights up every host at once.
pub fn tts_registrations(output: OutputMode) -> Vec<TtsRegistration> {
    #[cfg(not(any(feature = "voxcpm", feature = "ming")))]
    let _ = output;
    vec![
        #[cfg(feature = "ming")]
        resolve_tts_registration("ming_dense", output),
        #[cfg(feature = "voxcpm")]
        resolve_tts_registration("voxcpm2", output),
        #[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
        TtsRegistration::new(MockModelFactory),
    ]
}

fn load_tts_with_runtime<R, F>(
    rt: &EngineRuntime,
    source: &ModelSource,
    preopened: Option<Arc<QttsContainer>>,
    cache_dir: &Path,
    output: OutputMode,
    config: ModelLoadConfig,
    prepare: F,
) -> Result<(ProtectedHandle, R), TtsError>
where
    F: FnOnce(Arc<dyn VoicePipeline>) -> Result<R, TtsError>,
{
    #[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
    {
        let _ = (output, preopened);
        let entry = TtsRegistration::new(MockModelFactory);
        rt.load_with_arch_protected_then("mock", source, cache_dir, config, |model| {
            prepare(entry.pipeline(model)?)
        })
    }

    #[cfg(any(feature = "voxcpm", feature = "ming"))]
    {
        let container = match preopened {
            Some(existing) => existing,
            None => Arc::new(QttsContainer::open(source)?),
        };
        let arch = container.arch_str();
        let entry = tts_registrations(output)
            .into_iter()
            .find(|e| e.factory().supports_arch(arch))
            .ok_or_else(|| {
                TtsError::InvalidModel(format!("unsupported primary TTS model_arch: {arch}"))
            })?;
        let req = ModelLoadRequest {
            source,
            package: Some(container),
            cache_dir,
            device: rt.device_profile(),
            thermal: rt.thermal().clone(),
            config,
        };
        rt.load_with_factory_protected_then(entry.factory(), &req, |model| {
            prepare(entry.pipeline(model)?)
        })
    }

    #[cfg(all(not(feature = "mock-backend"), not(feature = "voxcpm"), not(feature = "ming")))]
    {
        let _ = (rt, source, preopened, cache_dir, output, config, prepare);
        Err(TtsError::InvalidModel(
            "no compute backend feature enabled".into(),
        ))
    }
}

fn register_tts_factories(rt: &EngineRuntime, output: OutputMode) {
    #[cfg(not(any(feature = "voxcpm", feature = "ming", feature = "mock-backend")))]
    let _ = rt;
    #[cfg(not(any(feature = "voxcpm", feature = "ming")))]
    let _ = output;
    #[cfg(feature = "ming")]
    rt.register_factory(Arc::new(LiveTtsFactory {
        arch: "ming_dense",
        output,
    }));
    #[cfg(feature = "voxcpm")]
    rt.register_factory(Arc::new(LiveTtsFactory {
        arch: "voxcpm2",
        output,
    }));
    #[cfg(feature = "mock-backend")]
    rt.register_factory(Arc::new(MockModelFactory));
}

/// Open a primary TTS pipeline using the exact same [`EngineRuntime`] and
/// [`tts_registrations`] table as [`init_engine`], without mutating global singleton state.
pub fn open_tts_pipeline(
    source: &ModelSource,
    cache_dir: &Path,
    output: OutputMode,
    config: ModelLoadConfig,
) -> Result<Arc<dyn VoicePipeline>, TtsError> {
    let rt = EngineRuntime::new(DeviceProfile::probe());
    register_tts_factories(&rt, output);
    let (_protected, pipeline) =
        load_tts_with_runtime(&rt, source, None, cache_dir, output, config, Ok)?;
    Ok(pipeline)
}

/// Return the process-wide multi-model [`EngineRuntime`].
///
/// Pre-registers TTS factories enabled by Cargo features (`voice_voxcpm::VoxCpmModelFactory`
/// under `voxcpm`, `voice_ming::MingFactory` under `ming`, both under `kleidiai-backend`, and
/// `MockModelFactory` under `mock-backend`).
pub fn runtime() -> &'static EngineRuntime {
    GLOBAL_RUNTIME.get_or_init(|| {
        let rt = EngineRuntime::new(DeviceProfile::probe());
        register_tts_factories(&rt, OutputMode::Contract);
        rt
    })
}

/// Load a model into the global [`EngineRuntime`] via its `.qtts` package metadata.
pub fn load_model(
    source: &ModelSource,
    cache_dir: &Path,
    config: ModelLoadConfig,
) -> Result<ModelHandle, TtsError> {
    runtime().load_package(source, cache_dir, config)
}

/// Unload a model from the global [`EngineRuntime`], clearing the default TTS binding if matched.
///
/// Serialized with [`init_engine`] via `INIT_MUTEX` only for the default binding.
/// When unloading `DEFAULT_TTS_SLOT`, acquires `VOICES_DIR_APPLY_MUTEX` (matching
/// [`reset_default_engine`]) and rejects if `active_streams > 0` before taking the slot.
/// Non-default handles drop `INIT_MUTEX` BEFORE calling [`EngineRuntime::unload_take`], so
/// arbitrary model destructors never execute under `INIT_MUTEX`. Service-owned handles that are
/// NOT the default TTS binding remain protected and are rejected without their
/// [`ProtectedHandle`] token.
pub fn unload_model(handle: ModelHandle) -> Result<(), TtsError> {
    let taken_default_tts = {
        let _init_guard = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let is_tts = DEFAULT_TTS_SLOT
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|b| b.protected.handle() == handle);
        if is_tts {
            let _apply_guard = VOICES_DIR_APPLY_MUTEX
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let binding = {
                let mut slot = DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner());
                if let Some(b) = slot.as_ref() {
                    if b.protected.handle() == handle {
                        if b.active_streams.load(Ordering::Acquire) > 0 {
                            return Err(TtsError::Internal(
                                "cannot unload model while synthesis stream is active".into(),
                            ));
                        }
                        slot.take()
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            match binding {
                Some(b) => match runtime().unload_protected_take(b.protected) {
                    Ok(removed) => Some((b.pipeline, b.thermal, b.source, removed)),
                    Err((tok, err)) => {
                        let mut slot = DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner());
                        *slot = Some(DefaultTtsBinding {
                            protected: tok,
                            output: b.output,
                            pipeline: b.pipeline,
                            thermal: b.thermal,
                            source: b.source,
                            active_streams: b.active_streams,
                        });
                        return Err(err);
                    }
                },
                None => None,
            }
        } else {
            let is_music = DEFAULT_MUSIC_SLOT
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .is_some_and(|b| b.protected.handle() == handle);
            if is_music {
                let binding = {
                    let mut slot = DEFAULT_MUSIC_SLOT
                        .write()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(b) = slot.as_ref() {
                        if b.protected.handle() == handle {
                            if b.active_streams.load(Ordering::Acquire) > 0 {
                                return Err(TtsError::Internal(
                                    "cannot unload model while music stream is active".into(),
                                ));
                            }
                            slot.take()
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                };
                if let Some(b) = binding {
                    match runtime().unload_protected_take(b.protected) {
                        Ok(removed) => {
                            drop(_init_guard);
                            if let Ok(mut guard) = b.rolling_anchor.lock() {
                                guard.clear();
                            }
                            drop((
                                b.model,
                                b.runner,
                                b.rolling_anchor,
                                b.thermal,
                                b.source,
                                removed,
                            ));
                            return Ok(());
                        }
                        Err((tok, err)) => {
                            let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
                            *slot = Some(DefaultMusicBinding {
                                protected: tok,
                                model: b.model,
                                runner: b.runner,
                                rolling_anchor: b.rolling_anchor,
                                thermal: b.thermal,
                                source: b.source,
                                active_streams: b.active_streams,
                            });
                            return Err(err);
                        }
                    }
                }
            }
            None
        }
    };
    if let Some(removed_default) = taken_default_tts {
        drop(removed_default);
        return Ok(());
    }
    let removed = runtime().unload_take(handle)?;
    drop(removed);
    Ok(())
}

/// Unload the currently bound default TTS engine so clients (e.g. Android model switcher) can
/// hot-reload a different model without restarting the process.
///
/// Acquires `INIT_MUTEX` -> `VOICES_DIR_APPLY_MUTEX` -> `DEFAULT_TTS_SLOT` (matching
/// [`init_with_output`]) and checks `active_streams` BEFORE taking the slot, so busy resets
/// (including `CpuOnly`, `CoResident`, and mock streams) never expose a transient empty slot or
/// cause concurrent `set_voices_dir()` calls to miss the active store. Drops the removed pipeline
/// strictly outside all service/runtime locks.
pub fn reset_default_engine() -> Result<(), TtsError> {
    #[allow(dead_code)]
    enum ResetTaken {
        Tts {
            pipeline: Arc<dyn VoicePipeline>,
            thermal: Arc<AtomicU8>,
            source: ModelSourceKey,
            removed: Arc<dyn LoadedModel>,
        },
        Music {
            model: Arc<dyn LoadedModel>,
            runner: Arc<dyn MusicRunner>,
            rolling_anchor: Arc<Mutex<RollingAnchorStore>>,
            thermal: Arc<AtomicU8>,
            source: ModelSourceKey,
            removed: Arc<dyn LoadedModel>,
        },
    }
    let taken: Option<ResetTaken> = {
        let _init_guard = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let _apply_guard = VOICES_DIR_APPLY_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let binding = {
            let mut slot = DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner());
            if let Some(b) = slot.as_ref() {
                if b.active_streams.load(Ordering::Acquire) > 0 {
                    return Err(TtsError::Internal(
                        "cannot reset engine while synthesis stream is active".into(),
                    ));
                }
                slot.take()
            } else {
                None
            }
        };
        if let Some(b) = binding {
            match runtime().unload_protected_take(b.protected) {
                Ok(removed) => Some(ResetTaken::Tts {
                    pipeline: b.pipeline,
                    thermal: b.thermal,
                    source: b.source,
                    removed,
                }),
                Err((tok, err)) => {
                    let mut slot = DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner());
                    *slot = Some(DefaultTtsBinding {
                        protected: tok,
                        output: b.output,
                        pipeline: b.pipeline,
                        thermal: b.thermal,
                        source: b.source,
                        active_streams: b.active_streams,
                    });
                    return Err(err);
                }
            }
        } else {
            let music_binding = {
                let mut slot = DEFAULT_MUSIC_SLOT
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(b) = slot.as_ref() {
                    if b.active_streams.load(Ordering::Acquire) > 0 {
                        return Err(TtsError::Internal(
                            "cannot reset engine while music stream is active".into(),
                        ));
                    }
                    slot.take()
                } else {
                    None
                }
            };
            match music_binding {
                None => None,
                Some(b) => match runtime().unload_protected_take(b.protected) {
                    Ok(removed) => Some(ResetTaken::Music {
                        model: b.model,
                        runner: b.runner,
                        rolling_anchor: b.rolling_anchor,
                        thermal: b.thermal,
                        source: b.source,
                        removed,
                    }),
                    Err((tok, err)) => {
                        let mut slot = DEFAULT_MUSIC_SLOT
                            .write()
                            .unwrap_or_else(|e| e.into_inner());
                        *slot = Some(DefaultMusicBinding {
                            protected: tok,
                            model: b.model,
                            runner: b.runner,
                            rolling_anchor: b.rolling_anchor,
                            thermal: b.thermal,
                            source: b.source,
                            active_streams: b.active_streams,
                        });
                        return Err(err);
                    }
                },
            }
        }
    };
    if let Some(ResetTaken::Music { rolling_anchor, .. }) = taken.as_ref() {
        if let Ok(mut guard) = rolling_anchor.lock() {
            guard.clear();
        }
    }
    if taken.is_some() {
        voice_runtime::observation::Catalog::reset_latest();
    }
    drop(taken);
    Ok(())
}

/// Park a loaded model's accelerator resources in the global [`EngineRuntime`].
pub fn park_model(handle: ModelHandle) -> Result<(), TtsError> {
    runtime().park(handle)
}

/// Activate a loaded model in the global [`EngineRuntime`].
pub fn activate_model(handle: ModelHandle) -> Result<(), TtsError> {
    runtime().activate(handle)
}

/// List snapshot metadata for all models currently loaded in the global [`EngineRuntime`].
pub fn list_loaded_models() -> Vec<LoadedModelInfo> {
    runtime().list_models()
}

fn check_source(
    binding: &DefaultTtsBinding,
    key: &ModelSourceKey,
    output: OutputMode,
) -> Result<(), TtsError> {
    if binding.source == *key && binding.output == output {
        Ok(())
    } else {
        Err(TtsError::AlreadyInitialized)
    }
}

fn check_existing_init(key: &ModelSourceKey, output: OutputMode) -> Option<Result<(), TtsError>> {
    if let Some(binding) = DEFAULT_TTS_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        return Some(check_source(binding, key, output));
    }
    if let Some(binding) = DEFAULT_MUSIC_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        return Some(if binding.source == *key {
            Ok(())
        } else {
            Err(TtsError::AlreadyInitialized)
        });
    }
    None
}

/// API #1: Serialize cold initialization via `INIT_MUTEX` so concurrent first-time callers
/// never duplicate 1.5 GB model loads, while sharing the runtime's persistent thermal atomic
/// that captures OS thermal notifications even before/during initialization.
pub fn init_engine(source: ModelSource, cache_dir: String) -> Result<(), TtsError> {
    init_with_output_and_config(source, cache_dir, OutputMode::Contract, ModelLoadConfig::default())
}

/// Initialize the singleton engine with an explicit [`ModelLoadConfig`] (e.g., CLI `--accel-dir`
/// without mutating process environment variables).
pub fn init_engine_with_config(
    source: ModelSource,
    cache_dir: String,
    config: ModelLoadConfig,
) -> Result<(), TtsError> {
    init_with_output_and_config(source, cache_dir, OutputMode::Contract, config)
}

fn init_with_output(
    source: ModelSource,
    cache_dir: String,
    output: OutputMode,
) -> Result<(), TtsError> {
    init_with_output_and_config(source, cache_dir, output, ModelLoadConfig::default())
}

fn init_with_output_and_config(
    source: ModelSource,
    cache_dir: String,
    output: OutputMode,
    config: ModelLoadConfig,
) -> Result<(), TtsError> {
    let key = ModelSourceKey::from_source(&source)?;
    if let Some(res) = check_existing_init(&key, output) {
        return res;
    }
    let _init_guard = INIT_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(res) = check_existing_init(&key, output) {
        return res;
    }

    let rt = runtime();
    let thermal = rt.thermal().clone();

    // Prepare the newly constructed pipeline and apply any configured `voices_dir` BEFORE
    // inserting into the runtime registry, holding `VOICES_DIR_APPLY_MUTEX` straight through
    // `DEFAULT_TTS_SLOT` publication so:
    // - A `set_voices_dir` failure never inserts or orphans a protected slot in `runtime()`, and
    // - No concurrent `set_voices_dir` can race between reconciliation and slot publication.
    let prepare_and_lock_voices_dir = |pipeline: Arc<dyn VoicePipeline>| {
        let apply_guard = VOICES_DIR_APPLY_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let voices_dir_opt = GLOBAL_VOICES_DIR
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let (Some(ref dir), Some(store)) = (voices_dir_opt, pipeline.voice_store()) {
            store.set_voices_dir(dir)?;
        }
        Ok::<_, TtsError>((pipeline, apply_guard))
    };

    #[cfg(feature = "ace")]
    let preopened_qtts: Option<Arc<QttsContainer>> = match QttsContainer::open(&source) {
        Ok(container) => {
            let container = Arc::new(container);
            if container.arch_str() == voice_ace::assets::ACE_ARCH {
                let req = ModelLoadRequest {
                    source: &source,
                    package: Some(container),
                    cache_dir: Path::new(&cache_dir),
                    device: rt.device_profile(),
                    thermal: thermal.clone(),
                    config: config.clone(),
                };
                let factory = ace_model_factory();
                let (protected, (model, runner)) =
                    rt.load_with_factory_protected_then(&factory, &req, |loaded| {
                        let ace = loaded
                            .as_any()
                            .downcast_ref::<voice_ace::AceLoadedModel>()
                            .ok_or_else(|| {
                                TtsError::InvalidModel(
                                    "loaded ace_music model type mismatch".into(),
                                )
                            })?;
                        let runner: Arc<dyn MusicRunner> = Arc::new(music::AceRunnerAdapter(
                            Arc::clone(ace.pipeline()) as Arc<dyn voice_ace::AceMusicRunner>,
                        ));
                        Ok((Arc::clone(loaded), runner))
                    })?;
                let mut slot = DEFAULT_MUSIC_SLOT
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                *slot = Some(DefaultMusicBinding {
                    protected,
                    model,
                    runner,
                    rolling_anchor: Arc::new(Mutex::new(RollingAnchorStore::default())),
                    thermal,
                    source: key,
                    active_streams: Arc::new(AtomicUsize::new(0)),
                });
                return Ok(());
            }
            Some(container)
        }
        #[cfg(any(feature = "voxcpm", feature = "ming"))]
        Err(e) => return Err(e),
        #[cfg(not(any(feature = "voxcpm", feature = "ming")))]
        Err(_) => None,
    };
    #[cfg(not(feature = "ace"))]
    let preopened_qtts: Option<Arc<QttsContainer>> = None;

    let (protected, (pipeline, apply_guard)) = load_tts_with_runtime(
        rt,
        &source,
        preopened_qtts,
        Path::new(&cache_dir),
        output,
        config,
        prepare_and_lock_voices_dir,
    )?;

    {
        let mut slot = DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner());
        *slot = Some(DefaultTtsBinding {
            protected,
            output,
            pipeline,
            thermal,
            source: key,
            active_streams: Arc::new(AtomicUsize::new(0)),
        });
    }
    drop(apply_guard);
    Ok(())
}

/// Return the currently loaded primary model modality.
pub fn active_modality() -> ModelModality {
    if DEFAULT_MUSIC_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
    {
        ModelModality::Music
    } else if DEFAULT_TTS_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
    {
        ModelModality::Tts
    } else {
        ModelModality::Unknown
    }
}

/// Recommended default radio segment duration in ms for the active music model (`0` when not music).
pub fn music_recommended_duration_ms() -> u32 {
    DEFAULT_MUSIC_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |b| b.runner.recommended_duration_ms())
}

/// Return serialized JSON capabilities for the active music model (`None` when not music).
pub fn music_capabilities_json() -> Option<String> {
    DEFAULT_MUSIC_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|b| b.runner.capabilities())
}

/// Resolve the aligned or capacity-safe clamped segment duration in ms for a validated music
/// request against the active music model (`0` when not music, invalid, or already fits).
pub fn music_resolve_duration_ms(params: &MusicRequestParams) -> u32 {
    if params.validate().is_err() {
        return 0;
    }
    DEFAULT_MUSIC_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |b| b.runner.resolve_duration_ms(params))
}

/// Output PCM sample rate of the active model (`48_000` for music, pipeline rate for TTS, `0` if uninitialized).
pub fn output_sample_rate() -> u32 {
    if DEFAULT_MUSIC_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
    {
        return MUSIC_SAMPLE_RATE;
    }
    current_engine().map_or(0, |e| e.pipeline.output_sample_rate())
}

/// Open a pull-mode 48 kHz stereo music generation stream holding an exclusive NPU lease.
pub fn open_music_stream(
    params: MusicRequestParams,
    cancel: CancelToken,
) -> Result<MusicStreamHandle, TtsError> {
    open_music_stream_internal(params, cancel, true)
}

/// Open a public isolated music self-check stream that never reads or mutates Rolling Latent state.
pub fn open_music_self_check(cancel: CancelToken) -> Result<MusicStreamHandle, TtsError> {
    open_music_stream_internal(MusicRequestParams::self_check(), cancel, false)
}

fn open_music_stream_internal(
    params: MusicRequestParams,
    cancel: CancelToken,
    allow_rolling: bool,
) -> Result<MusicStreamHandle, TtsError> {
    params.validate()?;
    // Acquire and drop DEFAULT_MUSIC_SLOT read lock BEFORE checking DEFAULT_TTS_SLOT
    // so we never recursively lock the same RwLock when a writer is waiting.
    let music_entry = DEFAULT_MUSIC_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|b| {
            let active_stream = ActiveStreamGuard::acquire(&b.active_streams);
            (
                b.protected.handle(),
                Arc::clone(&b.runner),
                if allow_rolling {
                    Some(Arc::clone(&b.rolling_anchor))
                } else {
                    None
                },
                active_stream,
            )
        });
    let (handle, runner, rolling_anchor, active_stream) = match music_entry {
        Some(quad) => quad,
        None => {
            let is_tts = DEFAULT_TTS_SLOT
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .is_some();
            return Err(if is_tts {
                TtsError::InvalidModel("active model is tts, not music".into())
            } else {
                TtsError::NotInitialized
            });
        }
    };
    let lease = runtime().acquire_npu_lease(handle)?;
    let mut stream =
        MusicStreamHandle::spawn(runner, params, cancel, rolling_anchor, Some(lease))?;
    stream.set_active_stream_guard(active_stream);
    Ok(stream)
}

fn current_engine() -> Result<DefaultTtsView, TtsError> {
    if let Some(view) = DEFAULT_TTS_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|b| DefaultTtsView {
            handle: b.protected.handle(),
            pipeline: Arc::clone(&b.pipeline),
            thermal: Arc::clone(&b.thermal),
        })
    {
        return Ok(view);
    }
    if DEFAULT_MUSIC_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
    {
        return Err(TtsError::InvalidModel(
            "active model is music, not tts".into(),
        ));
    }
    Err(TtsError::NotInitialized)
}

pub(crate) fn current_engine_with_stream_guard(
) -> Result<(DefaultTtsView, ActiveStreamGuard), TtsError> {
    if let Some(pair) = DEFAULT_TTS_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|b| {
            let guard = ActiveStreamGuard::acquire(&b.active_streams);
            let view = DefaultTtsView {
                handle: b.protected.handle(),
                pipeline: Arc::clone(&b.pipeline),
                thermal: Arc::clone(&b.thermal),
            };
            (view, guard)
        })
    {
        return Ok(pair);
    }
    if DEFAULT_MUSIC_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
    {
        return Err(TtsError::InvalidModel(
            "active model is music, not tts".into(),
        ));
    }
    Err(TtsError::NotInitialized)
}

/// Inspect discovered hardware profile (used by CLI bench & internal adaptive policy).
pub fn device_profile() -> Result<DeviceProfile, TtsError> {
    Ok(runtime().device_profile().clone())
}

/// API #2: List built-in curated voices (Single Source of Truth).
pub fn list_voices() -> Vec<VoiceInfo> {
    match current_engine() {
        Ok(eng) => eng.pipeline.list_voices(),
        Err(_) => Vec::new(),
    }
}

/// Canonical BCP-47 primary language codes declared by the active model (falls back to `["zh", "en"]`).
pub fn list_supported_languages() -> &'static [&'static str] {
    match current_engine() {
        Ok(eng) => eng.pipeline.supported_languages(),
        Err(_) => &["zh", "en"],
    }
}

/// JSON array encoding of [`list_supported_languages`] (falls back to `["zh","en"]`).
pub fn list_supported_languages_json() -> String {
    serde_json::to_string(list_supported_languages()).unwrap_or_else(|_| "[\"zh\",\"en\"]".into())
}

/// Curated built-in speaking style / pace presets (Single Source of Truth).
pub fn list_style_presets() -> &'static [StylePreset] {
    builtin_style_presets()
}

/// Whether the currently initialized pipeline natively supports semantic style/pace control prompts.
pub fn supports_style_control() -> bool {
    current_engine().is_ok_and(|eng| eng.pipeline.style_control().is_some())
}

/// Configure durable storage directory for custom `.bbvoice` characters (order-independent wrt `init_engine`).
pub fn set_voices_dir(dir: &Path) -> Result<(), TtsError> {
    if dir.as_os_str().is_empty() {
        return Err(TtsError::InvalidArgument("voices_dir must not be empty".into()));
    }
    let _apply_guard = VOICES_DIR_APPLY_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *GLOBAL_VOICES_DIR.lock().unwrap_or_else(|e| e.into_inner()) = Some(dir.to_path_buf());
    let eng_opt = current_engine().ok();
    if let Some(store) = eng_opt.as_ref().and_then(|eng| eng.pipeline.voice_store()) {
        store.set_voices_dir(dir)?;
    }
    Ok(())
}

/// Whether the currently initialized pipeline supports zero-shot reference audio voice cloning.
pub fn supports_voice_cloning() -> bool {
    current_engine().is_ok_and(|eng| {
        eng.pipeline
            .voice_store()
            .is_some_and(VoiceAnchorStore::supports_voice_cloning)
    })
}

/// List metadata for all enrolled/persisted custom character voices.
pub fn list_custom_voices() -> Vec<StoredVoiceMeta> {
    match current_engine() {
        Ok(eng) => eng
            .pipeline
            .voice_store()
            .map_or_else(Vec::new, VoiceAnchorStore::list_custom_voices),
        Err(_) => Vec::new(),
    }
}

/// Enroll and persist a new custom character voice from mono PCM16 audio.
pub fn create_voice_from_pcm(
    display_name: &str,
    pcm_i16: &[i16],
    sample_rate: u32,
    language_tag: Option<&str>,
    cancel: &CancelToken,
) -> Result<StoredVoiceMeta, TtsError> {
    let (eng, _active_stream) = current_engine_with_stream_guard()?;
    let store = eng.pipeline.voice_store().ok_or_else(|| {
        TtsError::InvalidModel("voice cloning is not supported by the active model".into())
    })?;
    let _lease = runtime().acquire_npu_lease(eng.handle)?;
    store.create_voice_from_pcm(display_name, pcm_i16, sample_rate, language_tag, cancel)
}

/// Synthesize or freeze a text-designed character voice from a semantic style control prompt
/// and persist it as a permanent `.bbvoice` acoustic anchor.
pub fn create_voice_from_style(
    display_name: &str,
    control_prompt: &str,
    language_tag: Option<&str>,
    cancel: &CancelToken,
) -> Result<StoredVoiceMeta, TtsError> {
    let (eng, _active_stream) = current_engine_with_stream_guard()?;
    let store = eng.pipeline.voice_store().ok_or_else(|| {
        TtsError::InvalidModel(
            "voice design anchor creation is not supported by the active model".into(),
        )
    })?;
    let _lease = runtime().acquire_npu_lease(eng.handle)?;
    store.create_voice_from_style(display_name, control_prompt, language_tag, cancel)
}

/// Delete a persisted custom character voice by ID.
pub fn delete_custom_voice(voice_id: &str) -> Result<bool, TtsError> {
    let (eng, _active_stream) = current_engine_with_stream_guard()?;
    match eng.pipeline.voice_store() {
        Some(store) => store.delete_custom_voice(voice_id),
        None => Ok(false),
    }
}

/// Rename a persisted custom character voice by ID.
pub fn rename_custom_voice(
    voice_id: &str,
    display_name: &str,
) -> Result<StoredVoiceMeta, TtsError> {
    let (eng, _active_stream) = current_engine_with_stream_guard()?;
    let store = eng
        .pipeline
        .voice_store()
        .ok_or_else(|| TtsError::UnknownVoice(voice_id.to_owned()))?;
    store.rename_custom_voice(voice_id, display_name)
}

/// Import an external standard WAV (`PCM16 RIFF WAVE`, optional `bban` v1 chunk) as a new
/// local custom voice anchor.
pub fn import_anchor_wav(
    wav_bytes: &[u8],
    display_name_override: Option<&str>,
    cancel: &CancelToken,
) -> Result<StoredVoiceMeta, TtsError> {
    let (eng, _active_stream) = current_engine_with_stream_guard()?;
    let store = eng.pipeline.voice_store().ok_or_else(|| {
        TtsError::InvalidModel(
            "external anchor WAV import is not supported by the active model".into(),
        )
    })?;
    let _lease = runtime().acquire_npu_lease(eng.handle)?;
    store.import_anchor_wav(wav_bytes, display_name_override, cancel)
}

/// Export a persisted custom voice as a sanitized, shareable standard WAV + `bban` v1 buffer.
pub fn export_anchor_wav(voice_id: &str, include_transcript: bool) -> Result<Vec<u8>, TtsError> {
    let (eng, _active_stream) = current_engine_with_stream_guard()?;
    let store = eng
        .pipeline
        .voice_store()
        .ok_or_else(|| TtsError::InvalidModel("anchor WAV export is not supported by the active model".into()))?;
    store.export_anchor_wav(voice_id, include_transcript)
}

/// Whether the currently initialized pipeline has an active, non-poisoned HTP accelerator backend.
pub fn is_htp_active() -> bool {
    if let Some(b) = DEFAULT_MUSIC_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        return b.model.is_healthy();
    }
    current_engine().is_ok_and(|eng| {
        eng.pipeline
            .diagnostics()
            .is_some_and(PipelineDiagnostics::is_htp_active)
    })
}

/// Whether the currently initialized pipeline has an active `Batch=4` multi-sentence execution path.
pub fn supports_batch4() -> bool {
    current_engine().is_ok_and(|eng| {
        eng.pipeline
            .batch_synthesis()
            .is_some_and(BatchSynthesisPipeline::supports_batch4)
    })
}

/// Open a pull-based multi-sentence batched synthesis stream (`batch_size = 4` waves).
pub fn synthesize_batch_stream(
    sentences: Vec<String>,
    voice_id: String,
    speech_rate: f32,
    control_prompt: Option<String>,
    cancel: CancelToken,
) -> Result<BatchStreamHandle, TtsError> {
    if sentences.is_empty() || sentences.len() > MAX_BATCH_SENTENCES {
        return Err(TtsError::InvalidArgument(format!(
            "sentence_count {} out of bounds (1..={MAX_BATCH_SENTENCES})",
            sentences.len()
        )));
    }
    if !speech_rate.is_finite() {
        return Err(TtsError::InvalidArgument(
            "speech_rate must be finite".into(),
        ));
    }
    let total_bytes: usize = sentences.iter().map(String::len).sum();
    if total_bytes > MAX_BATCH_TOTAL_BYTES {
        return Err(TtsError::InvalidArgument(format!(
            "batch payload {total_bytes} bytes exceeds limit {MAX_BATCH_TOTAL_BYTES}"
        )));
    }
    let (eng, active_stream) = current_engine_with_stream_guard()?;
    let batch = eng.pipeline.batch_synthesis().ok_or_else(|| {
        TtsError::InvalidArgument("batch4 synthesis not supported by active pipeline".into())
    })?;
    let lease = runtime().acquire_npu_lease(eng.handle)?;
    let thermal = ThermalLevel::from(eng.thermal.load(Ordering::Acquire));
    let alignment = ReaderAlignment::new(
        eng.pipeline.output_sample_rate(),
        &sentences,
        voice_models::text_frontend::ChunkBudget::Standard,
        cancel.clone(),
    );
    let stream = batch.synthesize_batch_stream(
        sentences,
        voice_id,
        speech_rate,
        control_prompt,
        cancel,
        thermal,
    )?;
    Ok(BatchStreamHandle {
        inner: stream,
        alignment,
        _active_stream: Some(active_stream),
        _lease: Some(lease),
    })
}

/// Pull the next sentence-scoped PCM16 chunk from a batched synthesis stream.
pub fn batch_read_pcm_into(
    handle: &mut BatchStreamHandle,
    out_buf: &mut [u8],
) -> Result<Option<BatchChunkMeta>, TtsError> {
    let result = handle.inner.read_pcm_into(out_buf);
    match &result {
        Ok(Some(meta)) if meta.bytes_written > 0 || meta.sentence_done => handle.alignment.read(
            meta.sentence_index as usize,
            out_buf.get(..meta.bytes_written as usize),
            meta.sentence_done,
        ),
        Err(_) => handle.alignment.abort(),
        _ => {} // batch EOF carries a placeholder owner index, never a new sentence
    }
    result
}

/// API #3: Open a non-blocking Pull-mode synthesis stream.
pub fn synthesize_stream(
    req: SynthesisRequest,
    cancel: CancelToken,
) -> Result<StreamHandle, TtsError> {
    synthesize_stream_with_control(req, None, cancel)
}

/// Open a non-blocking Pull-mode synthesis stream with an optional semantic style/pace control prompt.
/// Preserves existing static-control behavior (`ManualOverride`).
pub fn synthesize_stream_with_control(
    req: SynthesisRequest,
    control_prompt: Option<String>,
    cancel: CancelToken,
) -> Result<StreamHandle, TtsError> {
    synthesize_stream_with_intent(
        req,
        ProsodyControlIntent::ManualOverride(control_prompt),
        cancel,
    )
}

/// Open a non-blocking Pull-mode synthesis stream with explicit manual-vs-auto
/// [`ProsodyControlIntent`].
pub fn synthesize_stream_with_intent(
    req: SynthesisRequest,
    intent: ProsodyControlIntent,
    cancel: CancelToken,
) -> Result<StreamHandle, TtsError> {
    let (eng, active_stream) = current_engine_with_stream_guard()?;
    let lease = runtime().acquire_npu_lease(eng.handle)?;
    let thermal = ThermalLevel::from(eng.thermal.load(Ordering::Acquire));
    let alignment = ReaderAlignment::new(
        eng.pipeline.output_sample_rate(),
        std::slice::from_ref(&req.text),
        eng.pipeline.stream_chunk_budget(),
        cancel.clone(),
    );
    let stream = eng
        .pipeline
        .synthesize_stream_with_intent(req, intent, cancel, thermal)?;
    Ok(StreamHandle {
        inner: stream,
        alignment,
        _active_stream: Some(active_stream),
        _lease: Some(lease),
    })
}

/// Open a non-blocking Pull-mode explicit Voice Design preview stream for an unsaved text-only
/// persona description (used by the Role Editor audition flow).
pub fn synthesize_voice_design_preview(
    req: SynthesisRequest,
    control_prompt: String,
    cancel: CancelToken,
) -> Result<StreamHandle, TtsError> {
    let (eng, active_stream) = current_engine_with_stream_guard()?;
    let lease = runtime().acquire_npu_lease(eng.handle)?;
    let thermal = ThermalLevel::from(eng.thermal.load(Ordering::Acquire));
    let stream = match eng.pipeline.style_control() {
        Some(sc) => sc.synthesize_voice_design_preview(req, control_prompt, cancel, thermal)?,
        None => eng.pipeline.synthesize_stream(req, cancel, thermal)?,
    };
    Ok(StreamHandle {
        inner: stream,
        alignment: ReaderAlignment::default(),
        _active_stream: Some(active_stream),
        _lease: Some(lease),
    })
}

/// API #4: Zero-copy Pull into caller-owned buffer (e.g. Android DirectByteBuffer).
pub fn read_pcm_into(
    handle: &mut StreamHandle,
    out_buf: &mut [u8],
) -> Result<Option<ChunkMeta>, TtsError> {
    let result = handle.inner.read_pcm_into(out_buf);
    match &result {
        Ok(Some(meta)) => {
            handle
                .alignment
                .read(0, out_buf.get(..meta.bytes_written as usize), meta.is_final)
        }
        Ok(None) => handle.alignment.read(0, Some(&[]), true),
        Err(_) => handle.alignment.abort(),
    }
    result
}

/// API #5: Trigger atomic cancellation (< 20ms latency target).
pub fn cancel(token: &CancelToken) {
    token.cancel();
}

/// API #6: Forward OS thermal status (0=None .. 4=Critical) for automatic adaptation.
pub fn notify_thermal_status(level: u8) {
    runtime().set_thermal_level(level);
}

#[cfg(all(test, any(feature = "mock-backend", feature = "voxcpm", feature = "ming")))]
mod tests {
    use super::*;

    #[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
    #[test]
    fn end_to_end_6_api_mock_flow() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        init_engine(
            ModelSource::FilePath("mock.qtts".into()),
            "/tmp/voice_cache".into(),
        )
        .expect("init succeeds");

        // Idempotent second init (UI + Kotlin Service sharing singleton)
        init_engine(
            ModelSource::FilePath("mock.qtts".into()),
            "/tmp/voice_cache".into(),
        )
        .expect("idempotent init");

        let voices = list_voices();
        assert!(!voices.is_empty());

        let token = CancelToken::new();
        let mut stream = synthesize_stream(
            SynthesisRequest {
                text: "夜色如墨，风穿过青石长街。".into(),
                voice_id: voices[0].voice_id.clone(),
                speech_rate: 1.25,
            },
            token.clone(),
        )
        .expect("stream opens");

        let mut buf = vec![0u8; 9600]; // 200ms @ 24kHz PCM16 mono
        let mut total_bytes = 0usize;
        while let Some(meta) = read_pcm_into(&mut stream, &mut buf).expect("read ok") {
            total_bytes += meta.bytes_written as usize;
            if meta.is_final {
                break;
            }
        }
        assert!(total_bytes > 0);

        // Test immediate cancellation
        let cancel_tok = CancelToken::new();
        let mut s2 = synthesize_stream(
            SynthesisRequest {
                text: "这是一段很长的测试文本用于验证即时取消能力。".into(),
                voice_id: voices[0].voice_id.clone(),
                speech_rate: 1.0,
            },
            cancel_tok.clone(),
        )
        .expect("stream 2 opens");
        cancel(&cancel_tok);
        let err = read_pcm_into(&mut s2, &mut buf).unwrap_err();
        assert_eq!(err, TtsError::Cancelled);

        notify_thermal_status(2);
        assert_eq!(runtime().thermal().load(Ordering::Acquire), 2);
        assert!(
            list_loaded_models().iter().any(|m| m.arch == "mock"),
            "initialized mock engine must be visible in EngineRuntime::list_models"
        );
    }

    #[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
    #[test]
    fn default_tts_handle_is_protected_and_stream_holds_tracked_npu_lease() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_TTS_SLOT
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .take()
        };

        let exclusive_mock = Arc::new(
            MockPipeline::new()
                .with_model_id("svc_exclusive_mock")
                .with_npu_policy(NpuPolicy::ExclusiveNpu),
        );
        let protected = runtime()
            .register_protected(Arc::clone(&exclusive_mock) as Arc<dyn LoadedModel>)
            .expect("register protected exclusive mock");
        let handle = protected.handle();
        {
            let mut slot = DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(DefaultTtsBinding {
                protected,
                output: OutputMode::Contract,
                pipeline: Arc::clone(&exclusive_mock) as Arc<dyn VoicePipeline>,
                thermal: runtime().thermal().clone(),
                source: ModelSourceKey::Path("exclusive_mock.qtts".into()),
                active_streams: Arc::new(AtomicUsize::new(0)),
            });
        }

        // Raw runtime().unload must be rejected for the service-owned default TTS handle.
        assert!(matches!(
            runtime().unload(handle),
            Err(TtsError::InvalidArgument(_))
        ));
        assert!(current_engine().is_ok());

        // Active StreamHandle pins the exclusive NPU lease so park/unload fail fast.
        let voice_id = exclusive_mock.list_voices()[0].voice_id.clone();
        let stream = synthesize_stream(
            SynthesisRequest {
                text: "测试租约保护。".into(),
                voice_id,
                speech_rate: 1.0,
            },
            CancelToken::new(),
        )
        .expect("stream opens with lease");
        assert!(matches!(park_model(handle), Err(TtsError::Internal(_))));
        assert!(matches!(unload_model(handle), Err(TtsError::Internal(_))));

        // Once stream drops, park and service unload succeed and clear DEFAULT_TTS_SLOT.
        drop(stream);
        park_model(handle).expect("park succeeds after stream drop");
        unload_model(handle).expect("unload_model clears default slot");
        assert!(matches!(current_engine(), Err(TtsError::NotInitialized)));
        assert!(runtime().get_model(handle).is_err());

        // Restore previous binding so other tests sharing the process are unaffected.
        if let Some(binding) = prev {
            let mut slot = DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(binding);
        }
    }

    #[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
    #[test]
    fn multi_model_runtime_park_activate_and_unload_independent_handles() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let m1 = Arc::new(
            MockPipeline::new()
                .with_model_id("svc_mock_1")
                .with_npu_policy(NpuPolicy::CoResident),
        );
        let h1 = runtime().register_loaded(m1).expect("register m1");
        assert!(list_loaded_models()
            .iter()
            .any(|m| m.handle == h1 && m.model_id == "svc_mock_1"));

        park_model(h1).expect("park m1");
        assert_eq!(
            runtime().get_model(h1).unwrap().residency(),
            ResidencyState::Parked
        );
        activate_model(h1).expect("activate m1");
        assert_eq!(
            runtime().get_model(h1).unwrap().residency(),
            ResidencyState::Active
        );
        unload_model(h1).expect("unload m1");
        assert!(runtime().get_model(h1).is_err());
    }

    #[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
    #[test]
    fn unload_non_default_model_whose_drop_calls_init_engine_does_not_deadlock() {
        use std::sync::atomic::AtomicBool;

        struct ReinitOnDrop(Arc<AtomicBool>);
        impl Drop for ReinitOnDrop {
            fn drop(&mut self) {
                init_engine(
                    ModelSource::FilePath("mock.qtts".into()),
                    "/tmp/voice_cache".into(),
                )
                .expect("init_engine inside non-default model Drop must not deadlock");
                self.0.store(true, Ordering::Release);
            }
        }
        impl LoadedModel for ReinitOnDrop {
            fn model_id(&self) -> &str {
                "reinit_on_drop"
            }
            fn arch(&self) -> &str {
                "test_drop"
            }
            fn npu_policy(&self) -> NpuPolicy {
                NpuPolicy::CoResident
            }
            fn residency(&self) -> ResidencyState {
                ResidencyState::Active
            }
            fn memory_footprint(&self) -> voice_runtime::MemoryFootprint {
                voice_runtime::MemoryFootprint::default()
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

        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_TTS_SLOT
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .take()
        };

        let ran = Arc::new(AtomicBool::new(false));
        let h = runtime()
            .register_loaded(Arc::new(ReinitOnDrop(Arc::clone(&ran))))
            .unwrap();
        unload_model(h).unwrap();
        assert!(ran.load(Ordering::Acquire));
        assert!(current_engine().is_ok());

        // Clean up the temporary default binding created by ReinitOnDrop and restore `prev`.
        let created_handle = current_engine().unwrap().handle;
        unload_model(created_handle).unwrap();
        if let Some(binding) = prev {
            let mut slot = DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(binding);
        }
    }

    #[test]
    fn voice_service_runtime_rejects_unknown_arch_factory_loading() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let err = runtime()
            .load_with_arch(
                "unknown_arch",
                &ModelSource::FilePath("dummy.qtts".into()),
                Path::new("."),
                ModelLoadConfig::default(),
            )
            .unwrap_err();
        assert!(matches!(err, TtsError::InvalidModel(_)));
        assert!(err.to_string().contains("no registered model factory"));
    }

    #[cfg(any(feature = "voxcpm", feature = "ming"))]
    #[test]
    fn service_tts_registrations_cover_enabled_backends() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for mode in [OutputMode::Contract, OutputMode::Native] {
            let regs = tts_registrations(mode);
            for arch in ["ming_dense", "voxcpm2", "voxcpm15", "voxcpm1.5", "voxcpm-1.5", "mock"] {
                let expected = match arch {
                    "ming_dense" => usize::from(cfg!(feature = "ming")),
                    "voxcpm2" => usize::from(cfg!(feature = "voxcpm")),
                    _ => 0,
                };
                let count = regs
                    .iter()
                    .filter(|e| e.factory().supports_arch(arch))
                    .count();
                assert_eq!(count, expected, "arch={arch}");
            }
        }
    }

    #[cfg(all(feature = "mock-backend", not(any(feature = "voxcpm", feature = "ming"))))]
    #[test]
    fn open_tts_pipeline_loads_mock_without_touching_global_slot() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pipeline = open_tts_pipeline(
            &ModelSource::FilePath("mock.qtts".into()),
            Path::new("/tmp/voice_cache_test"),
            OutputMode::Contract,
            ModelLoadConfig::default(),
        )
        .expect("mock open_tts_pipeline must succeed");
        assert!(!pipeline.list_voices().is_empty());
    }

    #[cfg(any(feature = "voxcpm", feature = "ming"))]
    #[test]
    fn open_tts_pipeline_rejects_missing_container_without_touching_global_slot() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let err = open_tts_pipeline(
            &ModelSource::FilePath("/tmp/definitely_missing_unified_model.qtts".into()),
            Path::new("/tmp/voice_cache_test"),
            OutputMode::Contract,
            ModelLoadConfig::default(),
        );
        assert!(matches!(err, Err(TtsError::InvalidModel(_))));
    }

    #[cfg(any(feature = "voxcpm", feature = "ming"))]
    #[test]
    fn kleidiai_backend_6_api_contract_and_error_handling() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Uninitialized engine rejects synthesis cleanly
        let err = synthesize_stream(
            SynthesisRequest {
                text: "测试".into(),
                voice_id: "zh_narrator_calm".into(),
                speech_rate: 1.0,
            },
            CancelToken::new(),
        );
        assert!(matches!(err, Err(TtsError::NotInitialized)));

        // Missing .qtts file returns InvalidModel
        let bad = init_engine(
            ModelSource::FilePath("/tmp/definitely_missing_qwen3_model.qtts".into()),
            "/tmp/voice_cache_test".into(),
        );
        assert!(matches!(bad, Err(TtsError::InvalidModel(_))));

        // Thermal notification and cancel are always safe
        let tok = CancelToken::new();
        cancel(&tok);
        assert!(tok.is_cancelled());
        notify_thermal_status(2);
        assert_eq!(runtime().thermal().load(Ordering::Acquire), 2);
    }

    struct TtsOverrideGuard {
        saved: Vec<(&'static str, TtsFactoryOverride)>,
    }

    impl TtsOverrideGuard {
        fn capture_and_clear() -> Self {
            let mut slots = TTS_FACTORY_OVERRIDES
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let saved = std::mem::take(&mut *slots);
            Self { saved }
        }
    }

    impl Drop for TtsOverrideGuard {
        fn drop(&mut self) {
            let mut slots = TTS_FACTORY_OVERRIDES
                .write()
                .unwrap_or_else(|e| e.into_inner());
            *slots = std::mem::take(&mut self.saved);
        }
    }

    #[test]
    fn register_tts_factory_override_ignores_blank_and_upserts_idempotently() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _guard = TtsOverrideGuard::capture_and_clear();

        struct StubFactory(&'static str);
        impl voice_runtime::ModelFactory for StubFactory {
            fn supports_arch(&self, arch: &str) -> bool {
                arch == self.0
            }
            fn npu_policy(&self) -> NpuPolicy {
                NpuPolicy::ExclusiveNpu
            }
            fn load(
                &self,
                _req: &voice_runtime::ModelLoadRequest<'_>,
            ) -> Result<Arc<dyn LoadedModel>, TtsError> {
                unreachable!()
            }
        }
        impl voice_models::factory::TtsFactory for StubFactory {
            type Pipeline = voice_models::mock::MockPipeline;
        }

        fn build_a(_: OutputMode) -> TtsRegistration {
            TtsRegistration::new(StubFactory("override_a"))
        }
        fn build_b(_: OutputMode) -> TtsRegistration {
            TtsRegistration::new(StubFactory("override_b"))
        }

        register_tts_factory_override("", build_a);
        register_tts_factory_override("   \t\n", build_a);
        assert!(TTS_FACTORY_OVERRIDES.read().unwrap().is_empty());

        register_tts_factory_override("test_arch", build_a);
        register_tts_factory_override("test_arch", build_b);
        let (key, build) = {
            let slots = TTS_FACTORY_OVERRIDES.read().unwrap();
            assert_eq!(slots.len(), 1);
            slots[0]
        };
        assert_eq!(key, "test_arch");
        assert!(build(OutputMode::Contract)
            .factory()
            .supports_arch("override_b"));
    }

    #[cfg(feature = "ming")]
    #[test]
    fn late_tts_factory_override_applies_to_already_initialized_runtime() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _guard = TtsOverrideGuard::capture_and_clear();

        struct LateOverrideFactory;
        impl voice_runtime::ModelFactory for LateOverrideFactory {
            fn supports_arch(&self, arch: &str) -> bool {
                arch == "ming_dense" || arch == "override:late_ming"
            }
            fn npu_policy(&self) -> NpuPolicy {
                NpuPolicy::ExclusiveNpu
            }
            fn load(
                &self,
                _req: &voice_runtime::ModelLoadRequest<'_>,
            ) -> Result<Arc<dyn LoadedModel>, TtsError> {
                Err(TtsError::Internal("late_override_invoked".into()))
            }
        }
        impl voice_models::factory::TtsFactory for LateOverrideFactory {
            type Pipeline = voice_models::mock::MockPipeline;
        }
        fn build_late(_: OutputMode) -> TtsRegistration {
            TtsRegistration::new(LateOverrideFactory)
        }

        // Initialize process-global runtime BEFORE registering the override.
        let rt = runtime();
        register_tts_factory_override("ming_dense", build_late);

        let reg = tts_registrations(OutputMode::Contract)
            .into_iter()
            .find(|e| e.factory().supports_arch("ming_dense"))
            .expect("ming_dense registration present");
        assert!(reg.factory().supports_arch("override:late_ming"));

        // Minimal valid metadata-only QTTS0001 header for `rt.load_package`.
        let qtts_path = std::env::temp_dir().join(format!(
            "voice-service-late-override-{}.qtts",
            std::process::id()
        ));
        let meta = br#"{"model_arch":"ming_dense","model_id":"late_test","preset":"ming_dense","sample_rate":44100,"frame_rate_hz":12.5,"voices":[]}"#;
        let meta_off = 128u64;
        let mut hdr = Vec::with_capacity(100);
        hdr.extend_from_slice(b"QTTS0001");
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&[0u8; 16]);
        for v in [meta_off, meta.len() as u64, 0, 0, 0, 0, 0, 0] {
            hdr.extend_from_slice(&v.to_le_bytes());
        }
        hdr.extend_from_slice(&0u32.to_le_bytes());
        let crc = voice_runtime::package::crc32_ieee(&hdr);
        let mut buf = vec![0u8; 128 + meta.len()];
        buf[..100].copy_from_slice(&hdr);
        buf[100..104].copy_from_slice(&crc.to_le_bytes());
        buf[128..].copy_from_slice(meta);
        std::fs::write(&qtts_path, buf).unwrap();

        let err = rt.load_package(
            &ModelSource::FilePath(qtts_path.to_str().unwrap().into()),
            Path::new("."),
            ModelLoadConfig::default(),
        );
        let _ = std::fs::remove_file(&qtts_path);
        assert!(
            matches!(err, Err(TtsError::Internal(ref msg)) if msg == "late_override_invoked"),
            "runtime().load_package must dispatch to late override, got: {err:?}"
        );
    }

    #[cfg(any(feature = "voxcpm", feature = "ming"))]
    #[test]
    fn live_tts_factory_keeps_exclusive_npu_policy_with_coresident_override() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _guard = TtsOverrideGuard::capture_and_clear();

        struct CoResidentOverride;
        impl voice_runtime::ModelFactory for CoResidentOverride {
            fn supports_arch(&self, arch: &str) -> bool {
                arch == TARGET_ARCH
            }
            fn npu_policy(&self) -> NpuPolicy {
                NpuPolicy::CoResident
            }
            fn load(
                &self,
                _req: &voice_runtime::ModelLoadRequest<'_>,
            ) -> Result<Arc<dyn LoadedModel>, TtsError> {
                unreachable!()
            }
        }
        impl voice_models::factory::TtsFactory for CoResidentOverride {
            type Pipeline = voice_models::mock::MockPipeline;
        }
        #[cfg(feature = "ming")]
        const TARGET_ARCH: &str = "ming_dense";
        #[cfg(all(not(feature = "ming"), feature = "voxcpm"))]
        const TARGET_ARCH: &str = "voxcpm2";
        fn build_coresident(_: OutputMode) -> TtsRegistration {
            TtsRegistration::new(CoResidentOverride)
        }

        register_tts_factory_override(TARGET_ARCH, build_coresident);
        assert_eq!(
            resolve_tts_registration(TARGET_ARCH, OutputMode::Contract)
                .factory()
                .npu_policy(),
            NpuPolicy::CoResident
        );
        let live = LiveTtsFactory {
            arch: TARGET_ARCH,
            output: OutputMode::Contract,
        };
        assert_eq!(
            voice_runtime::ModelFactory::npu_policy(&live),
            NpuPolicy::ExclusiveNpu
        );
    }

    #[cfg(feature = "voxcpm")]
    #[test]
    fn live_tts_factory_delegates_supports_arch_for_voxcpm2_aliases() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _guard = TtsOverrideGuard::capture_and_clear();

        let live = LiveTtsFactory {
            arch: "voxcpm2",
            output: OutputMode::Contract,
        };
        for alias in ["voxcpm", "voxcpm2", "voxcpm-2", "VOXCPM2.0"] {
            assert!(
                voice_runtime::ModelFactory::supports_arch(&live, alias),
                "expected LiveTtsFactory(voxcpm2) to accept alias `{alias}`"
            );
        }
        for rejected in ["ming_dense", "voxcpm1.5"] {
            assert!(
                !voice_runtime::ModelFactory::supports_arch(&live, rejected),
                "expected LiveTtsFactory(voxcpm2) to reject `{rejected}`"
            );
        }
    }

    #[cfg(any(feature = "voxcpm", feature = "ming"))]
    #[test]
    fn tts_factory_override_applies_to_contract_and_native_without_disturbing_other_archs() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _guard = TtsOverrideGuard::capture_and_clear();

        struct OverrideFactory {
            arch: &'static str,
            tag: &'static str,
        }
        impl voice_runtime::ModelFactory for OverrideFactory {
            fn supports_arch(&self, arch: &str) -> bool {
                arch == self.arch || arch == self.tag
            }
            fn npu_policy(&self) -> NpuPolicy {
                NpuPolicy::ExclusiveNpu
            }
            fn load(
                &self,
                _req: &voice_runtime::ModelLoadRequest<'_>,
            ) -> Result<Arc<dyn LoadedModel>, TtsError> {
                unreachable!()
            }
        }
        impl voice_models::factory::TtsFactory for OverrideFactory {
            type Pipeline = voice_models::mock::MockPipeline;
        }

        #[cfg(feature = "ming")]
        fn build_ming(mode: OutputMode) -> TtsRegistration {
            let tag = match mode {
                OutputMode::Contract => "override:ming:contract",
                OutputMode::Native => "override:ming:native",
            };
            TtsRegistration::new(OverrideFactory {
                arch: "ming_dense",
                tag,
            })
        }

        #[cfg(feature = "voxcpm")]
        fn build_vox(mode: OutputMode) -> TtsRegistration {
            let tag = match mode {
                OutputMode::Contract => "override:vox:contract",
                OutputMode::Native => "override:vox:native",
            };
            TtsRegistration::new(OverrideFactory {
                arch: "voxcpm2",
                tag,
            })
        }

        #[cfg(feature = "ming")]
        {
            register_tts_factory_override("ming_dense", build_ming);
            for (mode, expected_tag) in [
                (OutputMode::Contract, "override:ming:contract"),
                (OutputMode::Native, "override:ming:native"),
            ] {
                let regs = tts_registrations(mode);
                let ming_reg = regs
                    .iter()
                    .find(|e| e.factory().supports_arch("ming_dense"))
                    .expect("ming_dense registration present");
                assert!(ming_reg.factory().supports_arch(expected_tag));
                #[cfg(feature = "voxcpm")]
                {
                    let vox_reg = regs
                        .iter()
                        .find(|e| e.factory().supports_arch("voxcpm2"))
                        .expect("voxcpm2 registration preserved");
                    assert!(!vox_reg.factory().supports_arch("override:vox:contract"));
                    assert!(!vox_reg.factory().supports_arch("override:vox:native"));
                }
            }
            // Clear ming override before testing voxcpm isolation.
            TTS_FACTORY_OVERRIDES.write().unwrap().clear();
        }

        #[cfg(feature = "voxcpm")]
        {
            register_tts_factory_override("voxcpm2", build_vox);
            for (mode, expected_tag) in [
                (OutputMode::Contract, "override:vox:contract"),
                (OutputMode::Native, "override:vox:native"),
            ] {
                let regs = tts_registrations(mode);
                let vox_reg = regs
                    .iter()
                    .find(|e| e.factory().supports_arch("voxcpm2"))
                    .expect("voxcpm2 registration present");
                assert!(vox_reg.factory().supports_arch(expected_tag));
                #[cfg(feature = "ming")]
                {
                    let ming_reg = regs
                        .iter()
                        .find(|e| e.factory().supports_arch("ming_dense"))
                        .expect("ming_dense registration preserved");
                    assert!(!ming_reg.factory().supports_arch("override:ming:contract"));
                    assert!(!ming_reg.factory().supports_arch("override:ming:native"));
                }
            }
        }
    }
}
