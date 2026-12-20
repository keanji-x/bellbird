//! Layer 2: Cross-platform Global Singleton Voice Service implementing the 6 frozen APIs.

mod alignment;
use alignment::ReaderAlignment;

pub mod ffi;
pub mod prosody;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use voice_contract::{
    CancelToken, ChunkMeta, ModelSource, ProsodyControlIntent, SynthesisRequest, ThermalLevel,
    TtsError, VoiceInfo,
};
use voice_hal::DeviceProfile;
#[cfg(feature = "mock-backend")]
use voice_models::mock::MockModelFactory;
#[cfg(all(feature = "mock-backend", not(feature = "kleidiai-backend")))]
use voice_models::mock::MockPipeline;
use voice_models::style::{builtin_style_presets, StylePreset};
use voice_models::voice_store::StoredVoiceMeta;
#[cfg(feature = "kleidiai-backend")]
use voice_models::voxcpm15::{VoxCpm15Pipeline, VoxCpmModelFactory};
use voice_models::VoicePipeline;
use voice_prosody::ProsodyModelFactory;
#[cfg(feature = "kleidiai-backend")]
use voice_runtime::package::{ModelArch, QttsContainer};
use voice_runtime::stream::{BatchChunkMeta, BatchPcmStream, PcmStream};
#[cfg(feature = "kleidiai-backend")]
use voice_runtime::{ModelFactory, ModelLoadRequest};
pub use voice_runtime::{
    EngineRuntime, LoadedModel, LoadedModelInfo, ModelHandle, ModelLoadConfig, NpuLeaseGuard,
    NpuPolicy, ResidencyState,
};

/// Opaque Pull-mode stream handle exposed across the contract boundary.
///
/// Field declaration order guarantees `inner` (the background worker stream) drops BEFORE
/// `_lease`, so the worker exits completely before releasing exclusive NPU ownership.
pub struct StreamHandle {
    inner: Box<dyn PcmStream>,
    alignment: ReaderAlignment,
    _lease: Option<NpuLeaseGuard>,
}

/// Maximum number of sentences accepted in a single batched synthesis request.
pub const MAX_BATCH_SENTENCES: usize = 256;
/// Maximum total UTF-8 byte length across all sentences in a single batched synthesis request.
pub const MAX_BATCH_TOTAL_BYTES: usize = 256 * 1024;

/// Opaque Pull-mode multi-sentence batched stream handle (`Hybrid B=4` batch streaming).
///
/// Field declaration order guarantees `inner` drops BEFORE `_lease`.
pub struct BatchStreamHandle {
    inner: Box<dyn BatchPcmStream>,
    alignment: ReaderAlignment,
    _lease: Option<NpuLeaseGuard>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    Contract,
    Native,
}

#[derive(Clone)]
struct DefaultTtsBinding {
    handle: ModelHandle,
    output: OutputMode,
    pipeline: Arc<dyn VoicePipeline>,
    thermal: Arc<AtomicU8>,
    source: SourceKey,
}

#[derive(Clone, PartialEq, Eq)]
enum SourceKey {
    Path(String),
    #[cfg(unix)]
    Region {
        dev: u64,
        ino: u64,
        offset: u64,
        len: u64,
    },
}

impl SourceKey {
    fn new(source: &ModelSource) -> Result<Self, TtsError> {
        match source {
            ModelSource::FilePath(path) if path.is_empty() => {
                Err(TtsError::InvalidArgument("empty model path".into()))
            }
            ModelSource::FilePath(path) => Ok(Self::Path(path.clone())),
            #[cfg(unix)]
            ModelSource::MemoryMappedFd { fd, offset, len } => {
                use std::os::fd::FromRawFd;
                use std::os::unix::fs::MetadataExt;
                unsafe extern "C" {
                    fn dup(fd: i32) -> i32;
                }
                // A caller may close and reuse the descriptor number between init calls.
                let copy = unsafe { dup(*fd) };
                if copy < 0 {
                    return Err(TtsError::InvalidArgument("invalid model fd".into()));
                }
                // SAFETY: dup succeeded, transferring ownership of a fresh descriptor.
                let file = unsafe { std::fs::File::from_raw_fd(copy) };
                let meta = file
                    .metadata()
                    .map_err(|e| TtsError::InvalidArgument(e.to_string()))?;
                if *len == 0 || offset.checked_add(*len).is_none_or(|end| end > meta.len()) {
                    return Err(TtsError::InvalidArgument("invalid model fd region".into()));
                }
                Ok(Self::Region {
                    dev: meta.dev(),
                    ino: meta.ino(),
                    offset: *offset,
                    len: *len,
                })
            }
            #[cfg(not(unix))]
            ModelSource::MemoryMappedFd { .. } => {
                Err(TtsError::InvalidArgument("unsupported model fd".into()))
            }
        }
    }
}

static GLOBAL_RUNTIME: OnceLock<EngineRuntime> = OnceLock::new();
static DEFAULT_TTS_SLOT: RwLock<Option<DefaultTtsBinding>> = RwLock::new(None);
/// `(voices_dir, monotonic_generation)` so late init reconciliation never overwrites newer updates.
static GLOBAL_VOICES_DIR: Mutex<(Option<PathBuf>, u64)> = Mutex::new((None, 0));
/// Serializes applying the latest `GLOBAL_VOICES_DIR` generation to `DEFAULT_TTS_SLOT`.
static VOICES_DIR_APPLY_MUTEX: Mutex<()> = Mutex::new(());
static INIT_MUTEX: Mutex<()> = Mutex::new(());

/// Return the process-wide multi-model [`EngineRuntime`].
///
/// Pre-registers factories enabled by Cargo features (`VoxCpmModelFactory` under
/// `kleidiai-backend`, `MockModelFactory` under `mock-backend`, and `ProsodyModelFactory`
/// unconditionally).
pub fn runtime() -> &'static EngineRuntime {
    GLOBAL_RUNTIME.get_or_init(|| {
        let rt = EngineRuntime::new(DeviceProfile::probe());
        #[cfg(feature = "kleidiai-backend")]
        rt.register_factory(Arc::new(VoxCpmModelFactory::contract()));
        #[cfg(feature = "mock-backend")]
        rt.register_factory(Arc::new(MockModelFactory));
        rt.register_factory(Arc::new(ProsodyModelFactory));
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
/// Serialized with [`init_engine`] via `INIT_MUTEX`. Service-owned handles that are NOT the
/// default TTS binding (such as the active prosody proxy handle) remain protected and are rejected
/// by [`EngineRuntime::unload`]. The dropped binding's pipeline is released strictly outside locks.
pub fn unload_model(handle: ModelHandle) -> Result<(), TtsError> {
    let old_binding = {
        let _init_guard = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let is_default = DEFAULT_TTS_SLOT
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|b| b.handle == handle);
        if is_default {
            runtime().unload_protected(handle)?;
            DEFAULT_TTS_SLOT
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .take()
        } else {
            runtime().unload(handle)?;
            None
        }
    };
    drop(old_binding);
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
    key: &SourceKey,
    output: OutputMode,
) -> Result<(), TtsError> {
    if binding.source == *key && binding.output == output {
        Ok(())
    } else {
        Err(TtsError::AlreadyInitialized)
    }
}

/// API #1: Serialize cold initialization via `INIT_MUTEX` so concurrent first-time callers
/// never duplicate 1.5 GB model loads, while sharing the runtime's persistent thermal atomic
/// that captures OS thermal notifications even before/during initialization.
pub fn init_engine(source: ModelSource, cache_dir: String) -> Result<(), TtsError> {
    init_with_output(source, cache_dir, OutputMode::Contract)
}

fn init_with_output(
    source: ModelSource,
    cache_dir: String,
    output: OutputMode,
) -> Result<(), TtsError> {
    let key = SourceKey::new(&source)?;
    if let Some(binding) = DEFAULT_TTS_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        return check_source(binding, &key, output);
    }
    let _init_guard = INIT_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(binding) = DEFAULT_TTS_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        return check_source(binding, &key, output);
    }

    let rt = runtime();
    let thermal = rt.thermal().clone();
    let (applied_voices_dir, mut applied_voices_gen) = GLOBAL_VOICES_DIR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();

    #[cfg(all(feature = "mock-backend", not(feature = "kleidiai-backend")))]
    let (handle, pipeline): (ModelHandle, Arc<dyn VoicePipeline>) = {
        let cache_path = Path::new(&cache_dir);
        let handle =
            rt.load_with_arch_protected("mock", &source, cache_path, ModelLoadConfig::default())?;
        let mock = match rt.get_typed::<MockPipeline>(handle) {
            Ok(m) => m,
            Err(e) => {
                let _ = rt.unload_protected(handle);
                return Err(e);
            }
        };
        if let Some(ref dir) = applied_voices_dir {
            if let Err(e) = mock.set_voices_dir(dir) {
                let _ = rt.unload_protected(handle);
                return Err(e);
            }
        }
        (handle, mock as Arc<dyn VoicePipeline>)
    };

    #[cfg(feature = "kleidiai-backend")]
    let (handle, pipeline): (ModelHandle, Arc<dyn VoicePipeline>) = {
        let cache_path = Path::new(&cache_dir);
        let container = Arc::new(QttsContainer::open(&source)?);
        match container.arch() {
            ModelArch::VoxCpm15 => {
                let factory: Arc<dyn ModelFactory> = Arc::new(match output {
                    OutputMode::Native => VoxCpmModelFactory::native(),
                    OutputMode::Contract => VoxCpmModelFactory::contract(),
                });
                let req = ModelLoadRequest {
                    source: &source,
                    package: Some(container),
                    cache_dir: cache_path,
                    device: rt.device_profile(),
                    thermal: thermal.clone(),
                    config: ModelLoadConfig::default(),
                };
                let handle = rt.load_with_factory_protected(&factory, &req)?;
                let vox = match rt.get_typed::<VoxCpm15Pipeline>(handle) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = rt.unload_protected(handle);
                        return Err(e);
                    }
                };
                if let Some(ref dir) = applied_voices_dir {
                    if let Err(e) = vox.set_voices_dir(dir) {
                        let _ = rt.unload_protected(handle);
                        return Err(e);
                    }
                }
                (handle, vox as Arc<dyn VoicePipeline>)
            }
            ModelArch::ProsodyLm => {
                return Err(TtsError::InvalidModel(
                    "prosody_lm model cannot be loaded as the primary TTS engine".into(),
                ));
            }
            ModelArch::Unknown(other) => {
                return Err(TtsError::InvalidModel(format!(
                    "unsupported .qtts model_arch: {other}"
                )));
            }
        }
    };

    #[cfg(all(not(feature = "mock-backend"), not(feature = "kleidiai-backend")))]
    let (handle, pipeline): (ModelHandle, Arc<dyn VoicePipeline>) = {
        let _ = (source, cache_dir, applied_voices_dir, &mut applied_voices_gen);
        return Err(TtsError::InvalidModel(
            "no compute backend feature enabled".into(),
        ));
    };

    {
        let mut slot = DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner());
        *slot = Some(DefaultTtsBinding {
            handle,
            output,
            pipeline: Arc::clone(&pipeline),
            thermal,
            source: key,
        });
    }
    // Close the init_engine vs concurrent set_voices_dir race: reconcile under
    // VOICES_DIR_APPLY_MUTEX using monotonic generations so a stale snapshot can never overwrite
    // a newer set_voices_dir call.
    let _apply_guard = VOICES_DIR_APPLY_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    loop {
        let (latest_voices_dir, latest_gen) = GLOBAL_VOICES_DIR
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if latest_gen == applied_voices_gen {
            break;
        }
        applied_voices_gen = latest_gen;
        if let Some(dir) = latest_voices_dir {
            pipeline.set_voices_dir(&dir)?;
        }
    }
    Ok(())
}

fn current_engine() -> Result<DefaultTtsBinding, TtsError> {
    DEFAULT_TTS_SLOT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .ok_or(TtsError::NotInitialized)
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

/// Curated built-in speaking style / pace presets (Single Source of Truth).
pub fn list_style_presets() -> &'static [StylePreset] {
    builtin_style_presets()
}

/// Whether the currently initialized pipeline natively supports semantic style/pace control prompts.
pub fn supports_style_control() -> bool {
    current_engine().is_ok_and(|eng| eng.pipeline.supports_style_control())
}

/// Configure durable storage directory for custom `.bbvoice` characters (order-independent wrt `init_engine`).
pub fn set_voices_dir(dir: &Path) -> Result<(), TtsError> {
    if dir.as_os_str().is_empty() {
        return Err(TtsError::InvalidArgument("voices_dir must not be empty".into()));
    }
    {
        let mut guard = GLOBAL_VOICES_DIR.lock().unwrap_or_else(|e| e.into_inner());
        guard.0 = Some(dir.to_path_buf());
        guard.1 = guard.1.wrapping_add(1);
    }
    let _apply_guard = VOICES_DIR_APPLY_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (latest_dir, eng_opt) = {
        let guard = GLOBAL_VOICES_DIR.lock().unwrap_or_else(|e| e.into_inner());
        let eng = DEFAULT_TTS_SLOT
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        (guard.0.clone(), eng)
    };
    if let (Some(dir), Some(eng)) = (latest_dir, eng_opt) {
        eng.pipeline.set_voices_dir(&dir)?;
    }
    Ok(())
}

/// Whether the currently initialized pipeline supports zero-shot reference audio voice cloning.
pub fn supports_voice_cloning() -> bool {
    current_engine().is_ok_and(|eng| eng.pipeline.supports_voice_cloning())
}

/// List metadata for all enrolled/persisted custom character voices.
pub fn list_custom_voices() -> Vec<StoredVoiceMeta> {
    match current_engine() {
        Ok(eng) => eng.pipeline.list_custom_voices(),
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
    let eng = current_engine()?;
    let _lease = runtime().acquire_npu_lease(eng.handle)?;
    eng.pipeline
        .create_voice_from_pcm(display_name, pcm_i16, sample_rate, language_tag, cancel)
}

/// Synthesize or freeze a text-designed character voice from a semantic style control prompt
/// and persist it as a permanent `.bbvoice` acoustic anchor.
pub fn create_voice_from_style(
    display_name: &str,
    control_prompt: &str,
    language_tag: Option<&str>,
    cancel: &CancelToken,
) -> Result<StoredVoiceMeta, TtsError> {
    let eng = current_engine()?;
    let _lease = runtime().acquire_npu_lease(eng.handle)?;
    eng.pipeline
        .create_voice_from_style(display_name, control_prompt, language_tag, cancel)
}

/// Delete a persisted custom character voice by ID.
pub fn delete_custom_voice(voice_id: &str) -> Result<bool, TtsError> {
    let eng = current_engine()?;
    eng.pipeline.delete_custom_voice(voice_id)
}

/// Rename a persisted custom character voice by ID.
pub fn rename_custom_voice(
    voice_id: &str,
    display_name: &str,
) -> Result<StoredVoiceMeta, TtsError> {
    let eng = current_engine()?;
    eng.pipeline.rename_custom_voice(voice_id, display_name)
}

/// Import an external standard WAV (`PCM16 RIFF WAVE`, optional `bban` v1 chunk) as a new
/// local custom voice anchor.
pub fn import_anchor_wav(
    wav_bytes: &[u8],
    display_name_override: Option<&str>,
    cancel: &CancelToken,
) -> Result<StoredVoiceMeta, TtsError> {
    let eng = current_engine()?;
    let _lease = runtime().acquire_npu_lease(eng.handle)?;
    eng.pipeline
        .import_anchor_wav(wav_bytes, display_name_override, cancel)
}

/// Export a persisted custom voice as a sanitized, shareable standard WAV + `bban` v1 buffer.
pub fn export_anchor_wav(voice_id: &str, include_transcript: bool) -> Result<Vec<u8>, TtsError> {
    let eng = current_engine()?;
    eng.pipeline.export_anchor_wav(voice_id, include_transcript)
}

/// Whether the currently initialized pipeline has an active, non-poisoned HTP accelerator backend.
pub fn is_htp_active() -> bool {
    current_engine().is_ok_and(|eng| eng.pipeline.is_htp_active())
}

/// Whether the currently initialized pipeline has an active `Batch=4` multi-sentence execution path.
pub fn supports_batch4() -> bool {
    current_engine().is_ok_and(|eng| eng.pipeline.supports_batch4())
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
    let eng = current_engine()?;
    let lease = runtime().acquire_npu_lease(eng.handle)?;
    let thermal = ThermalLevel::from(eng.thermal.load(Ordering::Acquire));
    let alignment = ReaderAlignment::new(
        eng.pipeline.output_sample_rate(),
        &sentences,
        voice_models::text_frontend::ChunkBudget::Standard,
        cancel.clone(),
    );
    let stream = eng.pipeline.synthesize_batch_stream(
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
/// [`ProsodyControlIntent`], injecting the decoupled System 1 resolver when enabled.
pub fn synthesize_stream_with_intent(
    req: SynthesisRequest,
    intent: ProsodyControlIntent,
    cancel: CancelToken,
) -> Result<StreamHandle, TtsError> {
    let eng = current_engine()?;
    let lease = runtime().acquire_npu_lease(eng.handle)?;
    let thermal = ThermalLevel::from(eng.thermal.load(Ordering::Acquire));
    let resolver = match &intent {
        ProsodyControlIntent::ManualOverride(_) => None,
        ProsodyControlIntent::FollowSettings { .. } => Some(prosody::service_resolver()),
    };
    let alignment = ReaderAlignment::new(
        eng.pipeline.output_sample_rate(),
        std::slice::from_ref(&req.text),
        eng.pipeline.stream_chunk_budget(),
        cancel.clone(),
    );
    let stream = eng
        .pipeline
        .synthesize_stream_with_intent(req, intent, resolver, cancel, thermal)?;
    Ok(StreamHandle {
        inner: stream,
        alignment,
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
    let eng = current_engine()?;
    let lease = runtime().acquire_npu_lease(eng.handle)?;
    let thermal = ThermalLevel::from(eng.thermal.load(Ordering::Acquire));
    let stream = eng
        .pipeline
        .synthesize_voice_design_preview(req, control_prompt, cancel, thermal)?;
    Ok(StreamHandle {
        inner: stream,
        alignment: ReaderAlignment::default(),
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

#[cfg(all(test, any(feature = "mock-backend", feature = "kleidiai-backend")))]
mod tests {
    use super::*;

    #[cfg(all(feature = "mock-backend", not(feature = "kleidiai-backend")))]
    static TEST_DEFAULT_MUTEX: Mutex<()> = Mutex::new(());

    #[cfg(all(feature = "mock-backend", not(feature = "kleidiai-backend")))]
    #[test]
    fn end_to_end_6_api_mock_flow() {
        let _serial = TEST_DEFAULT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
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

    #[cfg(all(feature = "mock-backend", not(feature = "kleidiai-backend")))]
    #[test]
    fn default_tts_handle_is_protected_and_stream_holds_tracked_npu_lease() {
        let _serial = TEST_DEFAULT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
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
        let handle = runtime()
            .register_protected(Arc::clone(&exclusive_mock) as Arc<dyn LoadedModel>)
            .expect("register protected exclusive mock");
        {
            let mut slot = DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(DefaultTtsBinding {
                handle,
                output: OutputMode::Contract,
                pipeline: Arc::clone(&exclusive_mock) as Arc<dyn VoicePipeline>,
                thermal: runtime().thermal().clone(),
                source: SourceKey::Path("exclusive_mock.qtts".into()),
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

    #[cfg(all(feature = "mock-backend", not(feature = "kleidiai-backend")))]
    #[test]
    fn multi_model_runtime_park_activate_and_unload_independent_handles() {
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

    #[cfg(feature = "kleidiai-backend")]
    #[test]
    fn kleidiai_backend_6_api_contract_and_error_handling() {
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
}
