//! Vox streaming orchestration. AR and AudioVAE own independent thread pools.
//! The bounded patch channel preserves ordering across sentence boundaries.

mod anchor;
mod batch;
mod custom_voices;
mod pause_policy;
mod resident;
mod stream_driver;
#[cfg(test)]
mod tests;
mod traits;
mod vocoder_worker;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use voice_contract::{
    CancelToken, ModelSource, ProsodyControlIntent, ProsodyResolver, SynthesisRequest,
    ThermalLevel, TtsError, VoiceInfo, AUDIO_SAMPLE_RATE,
};
use voice_hal::{ClusterThreadPool, DeviceProfile, RepackCache};

#[cfg(test)]
pub(crate) use anchor::assess_anchor_waveform_health;
pub(crate) use anchor::VoiceAnchorMode;
use anchor::{
    canonical_anchor_text, synthesize_and_normalize_cold_anchor, ColdAnchorEnv, ColdAnchorOutput,
    ColdAnchorPolicy, ColdAnchorRequest, CANONICAL_BUILTIN_ANCHOR_SEED,
};
use custom_voices::{compile_anchor_wav_to_v2_patches, AnchorEncodeCtx};
#[cfg(test)]
pub(crate) use pause_policy::effective_pause_scale_rate;
#[cfg(test)]
pub(crate) use pause_policy::select_sentence_control_for_mode;
use resident::{ensure_prompt_embeds_cached, BuiltinAnchorGate, EmbedCacheCtx, PreparedVox};
use stream_driver::StreamJob;
use super::accel::{resolve_voxcpm_accel_bundle, VoxCpmHtpBundle};
use super::audio_vae_encoder::AudioVaeEncoder;
use super::voice_cache::save_vcache;
use super::{prompt_cache_key, VoxCpm15Dims, VoxCpm15Engine, VoxCpmSharedCache, VoxCpmVoicePrompt};
#[cfg(test)]
use super::VoxCpmGenerateConfig;
use voice_runtime::accel::{
    parse_android_staged_manifest, AccelOffloadConfig, AccelPolicy, PerfHint,
};
use voice_runtime::decoder::DecoderFactory;
use voice_runtime::diagnostics;
use voice_runtime::observation;
use voice_runtime::package::QttsContainer;
use voice_runtime::stream::{
    StreamItem, StreamSender, WorkerPcmStream, WorkerPermit, STREAM_CHANNEL_CAPACITY,
};
use voice_runtime::{ModelLoadConfig, ResidencyState, VocoderPrecision};
use voice_models::voice_store::{
    is_valid_builtin_anchor_id, is_valid_custom_voice_id, load_builtin_anchor_wav, now_epoch_ms,
    sanitize_voice_display_name, save_builtin_anchor_wav_atomic, AnchorOrigin, AnchorTranscript,
    StoredVoiceMeta, VoiceAnchor, ANCHOR_SCHEMA_VERSION, ANCHOR_WAV_EXTENSION,
};
use voice_models::PcmStream;

/// Load-time telemetry for `VoxCpm15Pipeline`.
#[derive(Debug, Clone)]
pub struct VoxCpmLoadStats {
    pub open_ms: f64,
    pub repack_ms: f64,
    pub repack_cache_hit: bool,
    pub dims: VoxCpm15Dims,
}

/// VoxCPM 1.5 and 2 stream mono PCM16. The public C contract uses 24 kHz.
/// Consumers that query the final rate may select native output before synthesis.
pub struct VoxCpm15Pipeline {
    output_hz: u32,
    decoder_factory: Option<DecoderFactory<[f32]>>,
    container: Arc<QttsContainer>,
    repack: Arc<RepackCache>,
    repack_bytes: u64,
    prepared: Arc<std::sync::RwLock<Option<Arc<PreparedVox>>>>,
    residency: AtomicU8,
    residency_epoch: AtomicU64,
    residency_lock: Arc<std::sync::Mutex<()>>,
    npu_only: bool,
    cache_dir: PathBuf,
    accel_cfg: AccelOffloadConfig,
    staged_backends: Option<Vec<(String, PathBuf)>>,
    npu_reinit_attempts: Arc<std::sync::atomic::AtomicUsize>,
    htp_perf_hint: PerfHint,
    vocoder_precision: VocoderPrecision,
    thermal_status: Option<Arc<AtomicU8>>,
    shared: Arc<VoxCpmSharedCache>,
    profile: DeviceProfile,
    voices: Vec<VoiceInfo>,
    has_audio_encoder: bool,
    voices_dir: Arc<std::sync::RwLock<Option<PathBuf>>>,
    custom_voices: std::sync::RwLock<Vec<StoredVoiceMeta>>,
    custom_digests: Arc<std::sync::RwLock<HashMap<String, [u8; 16]>>>,
    custom_voice_lock: std::sync::Mutex<()>,
    builtin_anchor_lock: Arc<BuiltinAnchorGate>,
    encode_gate: Arc<BuiltinAnchorGate>,
    pub load_stats: VoxCpmLoadStats,
}

impl VoxCpm15Pipeline {
    /// Select decoder-rate PCM before sharing the pipeline with stream workers.
    #[must_use]
    pub fn with_native_output(mut self) -> Self {
        self.output_hz = self.load_stats.dims.sample_rate;
        self
    }

    /// Replace AudioVAE for new Rust streams. Input is time-major latent vectors.
    /// Return native-rate mono samples before resampling or time scaling.
    pub fn with_decoder_factory(mut self, factory: DecoderFactory<[f32]>) -> Self {
        self.decoder_factory = Some(factory);
        self
    }

    /// Subscribe service streams to thermal changes. Standalone callers retain their snapshot.
    pub fn with_thermal_status(mut self, status: Arc<AtomicU8>) -> Self {
        self.thermal_status = Some(status);
        self
    }

    pub fn load(
        source: &ModelSource,
        cache_dir: &Path,
        profile: DeviceProfile,
    ) -> Result<Self, TtsError> {
        Self::load_with_config(source, cache_dir, profile, &ModelLoadConfig::default())
    }

    pub fn load_with_config(
        source: &ModelSource,
        cache_dir: &Path,
        profile: DeviceProfile,
        config: &ModelLoadConfig,
    ) -> Result<Self, TtsError> {
        let t_open = Instant::now();
        let container = Arc::new(QttsContainer::open(source)?);
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        Self::from_container_with_open_ms(container, open_ms, cache_dir, profile, config)
    }

    pub fn from_container(
        container: Arc<QttsContainer>,
        cache_dir: &Path,
        profile: DeviceProfile,
    ) -> Result<Self, TtsError> {
        Self::from_container_with_config(container, cache_dir, profile, &ModelLoadConfig::default())
    }

    pub fn from_container_with_config(
        container: Arc<QttsContainer>,
        cache_dir: &Path,
        profile: DeviceProfile,
        config: &ModelLoadConfig,
    ) -> Result<Self, TtsError> {
        Self::from_container_with_open_ms(container, 0.0, cache_dir, profile, config)
    }

    fn from_container_with_open_ms(
        container: Arc<QttsContainer>,
        open_ms: f64,
        cache_dir: &Path,
        profile: DeviceProfile,
        config: &ModelLoadConfig,
    ) -> Result<Self, TtsError> {
        let t_repack = Instant::now();
        let repack = Arc::new(container.open_or_build_repack_cache(cache_dir, profile.isa_tier)?);
        let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;
        let repack_cache_hit = repack.was_cache_hit();
        let repack_bytes = std::fs::metadata(repack.path())
            .map(|m| m.len())
            .unwrap_or(0);

        // Eagerly parse 73K-vocab tokenizer ONCE and validate all tensors so broken bundles fail fast.
        let shared = Arc::new(VoxCpmSharedCache::from_qtts(&container)?);

        // Opt-in accelerator plugin path:
        // - `AccelPolicy::CpuOnly` skips plugins and staged manifest inspection completely.
        // - Explicit `config.accel.plugin_dir` (CLI / host tests) uses `graph_dir` or `plugin_dir`.
        // - Android auto-discovery (`plugin_dir.is_none()`) is strictly gated on a committed
        //   `.accel_staged_manifest` inside `cache_dir`; if missing, incomplete, or in
        //   `cpu_fallback/`, zero `dlopen`/`probe` is executed (staying cleanly on `CpuOnly`).
        let dims_preview = VoxCpm15Dims::from_qtts(&container)?;
        let vocoder_precision = config.vocoder_precision.unwrap_or(VocoderPrecision::Auto);
        let mut accel_cfg = config.accel.clone();
        let mut staged_backends: Option<Vec<(String, std::path::PathBuf)>> = None;
        if accel_cfg.policy != AccelPolicy::CpuOnly && accel_cfg.plugin_dir.is_none() {
            if let Some(backends) = parse_android_staged_manifest(cache_dir) {
                accel_cfg.plugin_dir = voice_hal::plugin_abi::discover_sibling_plugin_dir();
                staged_backends = Some(backends);
            }
        }
        let htp_perf_hint = accel_cfg.initial_perf_hint;
        let htp_bundle = if dims_preview.is_v2 {
            resolve_voxcpm_accel_bundle(
                &profile,
                cache_dir,
                container.model_fingerprint,
                true,
                dims_preview.dit_mean_mode,
                &accel_cfg,
                staged_backends.as_deref(),
            )
        } else {
            VoxCpmHtpBundle::cpu_only()
        };
        let npu_only = container
            .metadata
            .model_config
            .get("npu_only")
            .and_then(|v| v.as_bool())
            == Some(true);
        let htp_health = Arc::clone(&htp_bundle.health);
        // Fail fast: verify full AudioVAE encoder weights before enabling persistent cloning/design.
        let has_audio_encoder =
            dims_preview.is_v2 && AudioVaeEncoder::load(&container, &dims_preview).is_ok();
        let mut voices = container.voices();
        let prepared = PreparedVox::try_new(
            (Arc::clone(&container), Arc::clone(&repack), htp_health),
            |(model, cache, _)| {
                VoxCpm15Engine::load_with_bundle_and_precision(
                    model,
                    cache,
                    profile.isa_tier,
                    &shared,
                    &htp_bundle,
                    vocoder_precision,
                )
            },
        )?;
        let dims = prepared.borrow_dependent().dims.clone();
        if voices.is_empty() {
            let display_name = if dims.is_v2 {
                "VoxCPM2 默认音色 (48kHz)"
            } else {
                "VoxCPM 1.5 默认音色 (44.1kHz)"
            };
            voices.push(VoiceInfo {
                voice_id: "voxcpm_default".into(),
                display_name: display_name.into(),
                language_tag: "zh-CN".into(),
                preview_text: "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。".into(),
            });
        }
        let load_stats = VoxCpmLoadStats {
            open_ms,
            repack_ms,
            repack_cache_hit,
            dims,
        };

        Ok(Self {
            output_hz: AUDIO_SAMPLE_RATE,
            decoder_factory: None,
            container,
            repack,
            repack_bytes,
            prepared: Arc::new(std::sync::RwLock::new(Some(Arc::new(prepared)))),
            residency: AtomicU8::new(ResidencyState::Active as u8),
            residency_epoch: AtomicU64::new(0),
            residency_lock: Arc::new(std::sync::Mutex::new(())),
            npu_only,
            cache_dir: cache_dir.to_path_buf(),
            accel_cfg,
            staged_backends,
            npu_reinit_attempts: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            htp_perf_hint,
            vocoder_precision,
            thermal_status: None,
            shared,
            profile,
            voices,
            has_audio_encoder,
            voices_dir: Arc::new(std::sync::RwLock::new(None)),
            custom_voices: std::sync::RwLock::new(Vec::new()),
            custom_digests: Arc::new(std::sync::RwLock::new(HashMap::new())),
            custom_voice_lock: std::sync::Mutex::new(()),
            builtin_anchor_lock: Arc::new(BuiltinAnchorGate::new()),
            encode_gate: Arc::new(BuiltinAnchorGate::new()),
            load_stats,
        })
    }

    /// Deterministically lock a built-in voice to a canonical neutral anchor prompt before
    /// sentence #0 (shared by BOTH single-stream and batched B=4 synthesis).
    ///
    /// - Fast path (0ms): returns any prompt already cached in `shared` (including disk-loaded
    ///   anchors from `set_voices_dir`), lazily pre-encoding `LocEnc` embeddings once if needed.
    /// - Slow path (first-ever run): serializes on `builtin_anchor_lock` with double-checked lookup,
    ///   synthesizes the voice's canonical neutral sentence (`control_prompt: None`, deterministic
    ///   seed, `prompt: None`), caps patches to the architecture's prefix ceiling, canonicalizes
    ///   to exact `f16` values, pre-encodes `LocEnc` embeddings, publishes to `shared` (first-writer
    ///   wins), and persists atomically to `<voices_dir>/anchors/<voice_id>.bbvoice` (best-effort).
    /// - Never accepts `custom_*` voice IDs, and never publishes/persists a partial anchor on cancel.
    fn ensure_builtin_prompt_locked(
        voice: &VoiceInfo,
        ctx: &BuiltinAnchorCtx<'_, '_>,
        cancel: &CancelToken,
    ) -> Result<(u64, VoxCpmVoicePrompt), TtsError> {
        let BuiltinAnchorCtx {
            container,
            cache_dir,
            has_audio_encoder,
            eng,
            ar_pool,
            shared,
            voices_dir,
            builtin_anchor_lock,
            encode_gate,
            perf_hint,
            thermal_status,
        } = *ctx;
        let embed_ctx = EmbedCacheCtx {
            eng,
            ar_pool,
            shared,
            perf_hint,
        };
        if is_valid_custom_voice_id(&voice.voice_id) {
            return Err(TtsError::UnknownVoice(voice.voice_id.clone()));
        }
        if let Some((ver, mut prompt)) = shared.get_prompt_snapshot(&voice.voice_id) {
            ensure_prompt_embeds_cached(&voice.voice_id, ver, &mut prompt, &embed_ctx, cancel)?;
            return Ok((ver, prompt));
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        let _anchor_guard = builtin_anchor_lock.lock_cancellable(cancel)?;
        // Double-checked lookup inside lock so concurrent cold starts never duplicate work.
        if let Some((ver, mut prompt)) = shared.get_prompt_snapshot(&voice.voice_id) {
            ensure_prompt_embeds_cached(&voice.voice_id, ver, &mut prompt, &embed_ctx, cancel)?;
            return Ok((ver, prompt));
        }

        let dir_opt = voices_dir.read().unwrap_or_else(|e| e.into_inner()).clone();
        // If a canonical built-in WAV already exists on disk, compile/rebuild from it (L2 -> AudioVaeEncoder).
        if eng.dims.is_v2 && has_audio_encoder {
            if let Some(ref dir) = dir_opt {
                if let Ok(Some(anchor)) = load_builtin_anchor_wav(dir, &voice.voice_id) {
                    let ref_patches = compile_anchor_wav_to_v2_patches(
                        &AnchorEncodeCtx {
                            cache_dir,
                            container,
                            dims: &eng.dims,
                            pool: ar_pool,
                            encode_gate,
                        },
                        &anchor,
                        cancel,
                    )?;
                    let cached_embeds =
                        eng.preencode_prompt_patches(ar_pool, &ref_patches, perf_hint, cancel)?;
                    if cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    let origin = match anchor.meta.origin {
                        AnchorOrigin::Unknown => AnchorOrigin::Bundled,
                        known => known,
                    };
                    let vp = VoxCpmVoicePrompt {
                        origin,
                        prompt_text: String::new(),
                        prompt_patches: ref_patches,
                        cached_feat_embeds: Some(cached_embeds),
                    };
                    let Some((ver, mut winning, inserted)) =
                        shared.publish_prompt_inserted(&voice.voice_id, vp)
                    else {
                        return Err(TtsError::UnknownVoice(voice.voice_id.clone()));
                    };
                    if !inserted {
                        ensure_prompt_embeds_cached(
                            &voice.voice_id,
                            ver,
                            &mut winning,
                            &embed_ctx,
                            cancel,
                        )?;
                    }
                    return Ok((ver, winning));
                }
            }
        }

        let ref_text = canonical_anchor_text(voice);
        let max_lock_patches = if eng.dims.is_v2 {
            super::VOXCPM2_REF_PREFIX_MAX_PATCHES
        } else if eng.execution_profile().offloads_lm() {
            36
        } else {
            64
        };
        let t_anchor = Instant::now();
        let ColdAnchorOutput {
            patches: ref_patches,
            pcm_i16: pcm_i16_opt,
            stopped,
            encoder_normalized,
        } = synthesize_and_normalize_cold_anchor(
            &ColdAnchorRequest {
                ref_text: &ref_text,
                style_control: None,
                policy: ColdAnchorPolicy::FailOpen,
                base_seed: CANONICAL_BUILTIN_ANCHOR_SEED,
                max_lock_patches,
            },
            &ColdAnchorEnv {
                container,
                has_audio_encoder,
                eng,
                ar_pool,
                encode_gate,
                perf_hint,
                thermal_status,
            },
            cancel,
        )?;
        let cached_embeds =
            eng.preencode_prompt_patches(ar_pool, &ref_patches, perf_hint, cancel)?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let vp = VoxCpmVoicePrompt {
            origin: AnchorOrigin::ColdGen,
            prompt_text: if eng.dims.is_v2 {
                String::new()
            } else {
                ref_text.clone()
            },
            prompt_patches: ref_patches,
            cached_feat_embeds: Some(cached_embeds),
        };
        let Some((ver, mut winning_prompt, inserted)) =
            shared.publish_prompt_inserted(&voice.voice_id, vp)
        else {
            return Err(TtsError::UnknownVoice(voice.voice_id.clone()));
        };
        if !inserted {
            ensure_prompt_embeds_cached(
                &voice.voice_id,
                ver,
                &mut winning_prompt,
                &embed_ctx,
                cancel,
            )?;
            return Ok((ver, winning_prompt));
        }

        // Only persist a built-in anchor WAV when encoder-rebuildable on VoxCPM2 with healthy PCM.
        let mut persisted = false;
        if eng.dims.is_v2 && has_audio_encoder && encoder_normalized {
            if let (Some(dir), Some(pcm_i16)) = (dir_opt, pcm_i16_opt) {
                if is_valid_builtin_anchor_id(&voice.voice_id)
                    && !voice_models::voice_store::builtin_anchors_dir(&dir)
                        .join(format!("{}.{ANCHOR_WAV_EXTENSION}", voice.voice_id))
                        .exists()
                {
                    let display_name = sanitize_voice_display_name(&voice.display_name)
                        .unwrap_or_else(|| voice.voice_id.clone());
                    let language_tag = if voice.language_tag.trim().is_empty() {
                        "zh-CN".to_owned()
                    } else {
                        voice.language_tag.clone()
                    };
                    let transcript = stopped.then(|| AnchorTranscript {
                        text: ref_text.clone(),
                        language_tag: language_tag.clone(),
                        confirmed: true,
                    });
                    let anchor = VoiceAnchor {
                        meta: StoredVoiceMeta {
                            schema_version: ANCHOR_SCHEMA_VERSION,
                            origin: AnchorOrigin::ColdGen,
                            voice_id: voice.voice_id.clone(),
                            display_name,
                            language_tag,
                            preview_text: ref_text,
                            created_at_ms: now_epoch_ms(),
                            transcript,
                        },
                        sample_rate: eng.dims.sample_rate,
                        pcm_i16,
                    };
                    if save_builtin_anchor_wav_atomic(&dir, &anchor).is_ok() {
                        save_vcache(
                            cache_dir,
                            &container.model_fingerprint,
                            &anchor.content_digest(),
                            eng.dims.patch_size,
                            eng.dims.feat_dim,
                            &winning_prompt.prompt_patches,
                        );
                        persisted = true;
                    }
                }
            }
        }
        let anchor_ms = t_anchor.elapsed().as_secs_f64() * 1000.0;
        diagnostics::log(|| {
            format!(
                "stage=builtin_anchor_locked voice={} patches={} stopped={stopped} persisted={persisted} ms={anchor_ms:.1}",
                voice.voice_id,
                winning_prompt.prompt_patches.len(),
            )
        });
        Ok((ver, winning_prompt))
    }
}

/// Borrowed execution context for [`VoxCpm15Pipeline::ensure_builtin_prompt_locked`].
pub(in crate::pipeline) struct BuiltinAnchorCtx<'a, 'b> {
    pub(in crate::pipeline) container: &'a QttsContainer,
    pub(in crate::pipeline) cache_dir: &'a Path,
    pub(in crate::pipeline) has_audio_encoder: bool,
    pub(in crate::pipeline) eng: &'a VoxCpm15Engine<'b>,
    pub(in crate::pipeline) ar_pool: &'a ClusterThreadPool,
    pub(in crate::pipeline) shared: &'a VoxCpmSharedCache,
    pub(in crate::pipeline) voices_dir: &'a std::sync::RwLock<Option<PathBuf>>,
    pub(in crate::pipeline) builtin_anchor_lock: &'a BuiltinAnchorGate,
    pub(in crate::pipeline) encode_gate: &'a BuiltinAnchorGate,
    pub(in crate::pipeline) perf_hint: PerfHint,
    pub(in crate::pipeline) thermal_status: Option<&'a AtomicU8>,
}

fn send_item_cancellable(tx: &StreamSender, item: StreamItem, cancel: &CancelToken) -> bool {
    tx.send(item, cancel).is_ok()
}

/// Synchronously validate `voice_id` and snapshot its current `VoxCpmVoicePrompt` while holding
/// `custom_voices` (preserving the `custom_voices -> shared.prompts` lock order).
///
/// - Under [`VoiceAnchorMode::LockedVoice`] (normal synthesis & batch4), ALWAYS keys directly by
///   `voice_id` so built-in voices keep their locked base anchor even when modulated by a style
///   delivery prompt (`brisk`, `calm_low`, etc.).
/// - Under [`VoiceAnchorMode::VoiceDesignPreview`], non-custom voices use an isolated style-scoped
///   key via [`prompt_cache_key`]; custom voice IDs still key directly by `voice_id`.
/// - If `voice_id` is a custom voice ID whose prompt is missing (e.g. concurrently deleted or
///   unloaded), returns `Err(TtsError::UnknownVoice)` instead of synthesizing a random speaker.
pub(crate) fn snapshot_voice_prompt(
    builtin_voices: &[VoiceInfo],
    custom_voices: &std::sync::RwLock<Vec<StoredVoiceMeta>>,
    shared: &VoxCpmSharedCache,
    voice_id: &str,
    anchor_mode: VoiceAnchorMode,
    design_control: Option<&str>,
) -> Result<(String, Option<(u64, VoxCpmVoicePrompt)>), TtsError> {
    let is_custom = is_valid_custom_voice_id(voice_id);
    let cache_key = match anchor_mode {
        VoiceAnchorMode::LockedVoice | VoiceAnchorMode::PublicCheck => voice_id.to_owned(),
        VoiceAnchorMode::VoiceDesignPreview => {
            prompt_cache_key(voice_id, is_custom, design_control)
        }
    };
    if !is_custom && builtin_voices.iter().any(|voice| voice.voice_id == voice_id) {
        let prompt = shared.get_prompt_snapshot(&cache_key);
        return Ok((cache_key, prompt));
    }
    let customs = custom_voices.read().unwrap_or_else(|e| e.into_inner());
    let exists = customs.iter().any(|voice| voice.voice_id == voice_id)
        || builtin_voices.iter().any(|voice| voice.voice_id == voice_id);
    if !exists {
        return Err(TtsError::UnknownVoice(voice_id.to_owned()));
    }
    let prompt = shared.get_prompt_snapshot(&cache_key);
    if is_custom && prompt.is_none() {
        return Err(TtsError::UnknownVoice(voice_id.to_owned()));
    }
    Ok((cache_key, prompt))
}

impl VoxCpm15Pipeline {
    /// Shared pull-mode streaming synthesis worker used by both normal locked-voice synthesis
    /// ([`VoiceAnchorMode::LockedVoice`]) and explicit unsaved Voice Design previews
    /// ([`VoiceAnchorMode::VoiceDesignPreview`]).
    fn synthesize_stream_inner(
        &self,
        req: SynthesisRequest,
        intent: ProsodyControlIntent,
        prosody: Option<Arc<dyn ProsodyResolver>>,
        anchor_mode: VoiceAnchorMode,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let started = Instant::now();
        let checking = anchor_mode == VoiceAnchorMode::PublicCheck;
        let text = req.text.trim().to_owned();
        if text.is_empty() {
            return Err(TtsError::InvalidArgument("text must not be empty".into()));
        }

        let (fallback_control, active_prosody) = match intent {
            ProsodyControlIntent::ManualOverride(c) => (
                if self.load_stats.dims.is_v2 {
                    c.as_deref()
                        .and_then(voice_models::style::sanitize_control_prompt)
                } else {
                    None
                },
                None,
            ),
            ProsodyControlIntent::FollowSettings { fallback_control } => (
                if self.load_stats.dims.is_v2 {
                    fallback_control
                        .as_deref()
                        .and_then(voice_models::style::sanitize_control_prompt)
                } else {
                    None
                },
                if self.load_stats.dims.is_v2 {
                    prosody
                } else {
                    None
                },
            ),
        };
        static STREAM_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let stream_id = STREAM_SEQ.fetch_add(1, Ordering::Relaxed);
        let speech_rate = req.clamped_rate();
        let voice_id = req.voice_id;
        let is_custom_voice = is_valid_custom_voice_id(&voice_id);
        let anchor_mode = if is_custom_voice {
            VoiceAnchorMode::LockedVoice
        } else {
            anchor_mode
        };
        // Never allow AutoProsody to inject per-sentence tags on top of a baked Voice Design preview.
        let active_prosody = if anchor_mode == VoiceAnchorMode::VoiceDesignPreview {
            None
        } else {
            active_prosody
        };
        let builtin_voice_info = if !is_custom_voice {
            self.voices.iter().find(|v| v.voice_id == voice_id).cloned()
        } else {
            None
        };
        let (prompt_key, initial_prompt) = match snapshot_voice_prompt(
            &self.voices,
            &self.custom_voices,
            &self.shared,
            &voice_id,
            anchor_mode,
            fallback_control.as_deref(),
        ) {
            Ok(pair) => pair,
            Err(TtsError::UnknownVoice(_))
                if is_custom_voice
                    && self
                        .custom_digests
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains_key(&voice_id) =>
            {
                (voice_id.clone(), None)
            }
            Err(e) => return Err(e),
        };
        let status = self
            .thermal_status
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicU8::new(thermal as u8)));

        // Full-NPU LM handles own a single stateful KV cache; enforce exclusive admission
        // synchronously before spawning workers so contending streams fail fast instead of
        // blocking behind a slow consumer.
        let max_concurrent = {
            let guard = self.current_prepared()?;
            let (_, _, health) = guard.borrow_owner();
            if guard.borrow_dependent().execution_profile().offloads_lm()
                && (!health.is_poisoned() || self.npu_only)
            {
                1
            } else {
                2
            }
        };
        let permit = WorkerPermit::acquire_with_cap(&status, max_concurrent)?;
        let (tx, rx) = mpsc::sync_channel::<StreamItem>(STREAM_CHANNEL_CAPACITY);
        let output_hz = self.output_hz;
        let tx = StreamSender::new(tx, output_hz)?;
        let budget = tx.budget();

        let observation = observation::Observation::default();
        let job = StreamJob {
            permit,
            tx,
            cancel: cancel.clone(),
            started,
            checking,
            text,
            fallback_control,
            active_prosody,
            stream_id,
            speech_rate,
            voice_id,
            is_custom_voice,
            anchor_mode,
            builtin_voice_info,
            prompt_key,
            initial_prompt,
            decoder_factory: self.decoder_factory.clone(),
            prepared: Arc::clone(&self.prepared),
            residency_lock: Arc::clone(&self.residency_lock),
            npu_only: self.npu_only,
            cache_dir: self.cache_dir.clone(),
            accel_cfg: self.accel_cfg.clone(),
            staged_backends: self.staged_backends.clone(),
            npu_reinit_attempts: Arc::clone(&self.npu_reinit_attempts),
            htp_perf_hint: self.htp_perf_hint,
            vocoder_precision: self.vocoder_precision,
            shared: Arc::clone(&self.shared),
            voices_dir: Arc::clone(&self.voices_dir),
            custom_digests: Arc::clone(&self.custom_digests),
            builtin_anchor_lock: Arc::clone(&self.builtin_anchor_lock),
            encode_gate: Arc::clone(&self.encode_gate),
            has_audio_encoder: self.has_audio_encoder,
            profile: self.profile.clone(),
            status,
            output_hz,
            trace: observation.clone(),
        };
        let worker = std::thread::Builder::new()
            .name("voxcpm15-synth".into())
            .spawn(move || job.run())
            .map_err(|e| TtsError::Internal(format!("spawn voxcpm15 worker failed: {e}")))?;

        Ok(Box::new(
            WorkerPcmStream::new(rx, cancel, worker, budget).observed(observation),
        ))
    }
}


impl VoxCpm15Pipeline {
    pub(super) fn parked_error() -> TtsError {
        TtsError::Internal("VoxCPM model is parked; activate before synthesis".into())
    }

    fn current_prepared(&self) -> Result<Arc<PreparedVox>, TtsError> {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(Self::parked_error)
    }
}


pub use traits::VoxCpmModelFactory;
#[cfg(test)]
use traits::take_resident_if_idle;
