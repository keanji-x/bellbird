//! Vox streaming orchestration. AR and AudioVAE own independent thread pools.
//! The bounded patch channel preserves ordering across sentence boundaries.
use std::path::PathBuf;

use super::audio_vae_encoder::AudioVaeEncoder;
use super::*;
use crate::ref_audio::preprocess_reference_pcm16;
use crate::runtime::subgraph::{
    parse_android_staged_manifest, resolve_voxcpm_accel_bundle, AccelBackendHealth,
    AccelOffloadConfig, AccelPolicy,
};
use crate::observation::{self, enter, Phase};
use crate::voice_store::{
    AnchorOrigin,
    canonicalize_patches_f16, decode_bbvoice, default_preview_text_for_lang, delete_bbvoice,
    generate_custom_voice_id, is_valid_builtin_anchor_id, is_valid_custom_voice_id,
    load_all_bbvoices, load_builtin_anchor, now_epoch_ms, sanitize_voice_display_name,
    save_bbvoice_atomic, save_builtin_anchor_atomic, StoredVoiceMeta, StoredVoiceRecord,
    MAX_CUSTOM_VOICES, MAX_STORED_PATCHES, VOICE_ARCH_VOXCPM15, VOICE_ARCH_VOXCPM2,
};

const CANONICAL_BUILTIN_ANCHOR_TEXT: &str =
    "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。";
const CANONICAL_BUILTIN_ANCHOR_SEED: u64 = 42;
const MIN_BUILTIN_ANCHOR_PATCHES: usize = 6;
const MIN_PREVIEW_CAPTURE_PATCHES: usize = 10;
const MIN_PREVIEW_CAPTURE_LATENT_RMS: f32 = 0.05;
const ANCHOR_MIN_RMS: f32 = 0.025;
const ANCHOR_CLIP_THRESHOLD: f32 = 0.995;
const ANCHOR_MAX_CLIP_RATIO: f32 = 0.001;
const ANCHOR_HIGH_JUMP_THRESHOLD: f32 = 0.35;
const ANCHOR_MAX_HIGH_JUMP_RATIO: f32 = 0.015;
const COLD_ANCHOR_SEED_OFFSETS: [u64; 3] = [0, 101, 202];
const BUILTIN_ANCHOR_WAIT_POLL_MS: u64 = 10;

/// Distinguishes normal locked-voice synthesis from explicit unsaved Voice Design previews.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VoiceAnchorMode {
    /// Normal synthesis: built-in voices ALWAYS lock and reuse their base anchor (`voice_id`),
    /// and enrolled `.bbvoice` custom voices use their enrolled anchor.
    LockedVoice,
    PublicCheck,
    /// Explicit unsaved Voice Design preview in Role Editor: uses an isolated style-scoped
    /// cache key for non-custom voices, applies `control_prompt` on cold start only, and
    /// suppresses `control_prompt` once the Voice Design anchor is captured/cached.
    VoiceDesignPreview,
}

/// Acoustic health assessment for a decoded anchor waveform (48 kHz / 44.1 kHz mono float).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AnchorHealth {
    pub sample_count: usize,
    pub rms: f32,
    pub peak: f32,
    pub clip_count: usize,
    pub clip_ratio: f32,
    pub high_jump_ratio: f32,
    pub all_finite: bool,
    pub is_healthy: bool,
}

impl AnchorHealth {
    fn summary(self) -> (f64, u64, bool) {
        let db = (20.0 * f64::from(self.rms).log10()).max(-120.0);
        let jumps = (self.high_jump_ratio * self.sample_count.saturating_sub(1) as f32).round();
        (db, jumps as u64, self.is_healthy)
    }

    /// Lower penalty score means healthier waveform (used for fail-open candidate selection when
    /// all cold-start seed attempts miss the strict acoustic health gate).
    pub(crate) fn penalty_score(&self) -> f32 {
        if !self.all_finite || self.sample_count == 0 {
            return f32::INFINITY;
        }
        let clip_excess = (self.clip_ratio - ANCHOR_MAX_CLIP_RATIO).max(0.0);
        let jump_excess = (self.high_jump_ratio - ANCHOR_MAX_HIGH_JUMP_RATIO).max(0.0);
        let quiet_shortfall = (ANCHOR_MIN_RMS - self.rms).max(0.0) / ANCHOR_MIN_RMS;
        clip_excess * 100.0 + jump_excess * 50.0 + quiet_shortfall
    }
}

/// Pure acoustic health check for a decoded cold-start anchor waveform.
///
/// Rejects empty/non-finite waveforms, whisper duds (`rms < 0.025`, e.g. `-32` to `-40 dBFS`),
/// clipped buzzing waveforms (`clip_ratio > 0.001` at `|x| >= 0.995`), and harsh high-frequency
/// discontinuity crackles (`high_jump_ratio > 0.015` for `|x[i] - x[i-1]| > 0.35`).
pub(crate) fn assess_anchor_waveform_health(pcm_48k: &[f32]) -> AnchorHealth {
    if pcm_48k.is_empty() {
        return AnchorHealth {
            sample_count: 0,
            rms: 0.0,
            peak: 0.0,
            clip_count: 0,
            clip_ratio: 0.0,
            high_jump_ratio: 0.0,
            all_finite: true,
            is_healthy: false,
        };
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    let mut clip_count = 0usize;
    let mut high_jumps = 0usize;
    let mut all_finite = true;
    let mut prev = 0.0f32;
    for (idx, &x) in pcm_48k.iter().enumerate() {
        if !x.is_finite() {
            all_finite = false;
            continue;
        }
        let abs = x.abs();
        sum_sq += f64::from(x) * f64::from(x);
        if abs > peak {
            peak = abs;
        }
        if abs >= ANCHOR_CLIP_THRESHOLD {
            clip_count += 1;
        }
        if idx > 0 && pcm_48k[idx - 1].is_finite() && (x - prev).abs() > ANCHOR_HIGH_JUMP_THRESHOLD
        {
            high_jumps += 1;
        }
        prev = x;
    }
    let sample_count = pcm_48k.len();
    let rms = if all_finite {
        (sum_sq / sample_count as f64).sqrt() as f32
    } else {
        0.0
    };
    let clip_ratio = clip_count as f32 / sample_count as f32;
    let high_jump_ratio = if sample_count >= 2 {
        high_jumps as f32 / (sample_count - 1) as f32
    } else {
        0.0
    };
    let is_healthy = all_finite
        && rms.is_finite()
        && rms >= ANCHOR_MIN_RMS
        && clip_ratio <= ANCHOR_MAX_CLIP_RATIO
        && high_jump_ratio <= ANCHOR_MAX_HIGH_JUMP_RATIO;
    AnchorHealth {
        sample_count,
        rms,
        peak,
        clip_count,
        clip_ratio,
        high_jump_ratio,
        all_finite,
        is_healthy,
    }
}

/// Validate streaming cold-start Voice Design preview latents before publishing to `shared`.
///
/// Requires at least `MIN_PREVIEW_CAPTURE_PATCHES` (`10`) and at most `max_patches`, all finite
/// non-empty patch vectors, and a non-degenerate overall latent RMS (`>= 0.05`).
pub(crate) fn is_valid_preview_capture_latents(patches: &[Vec<f32>], max_patches: usize) -> bool {
    if patches.len() < MIN_PREVIEW_CAPTURE_PATCHES || patches.len() > max_patches {
        return false;
    }
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for p in patches {
        if p.is_empty() {
            return false;
        }
        for &v in p {
            if !v.is_finite() {
                return false;
            }
            sum_sq += f64::from(v) * f64::from(v);
            count += 1;
        }
    }
    if count == 0 {
        return false;
    }
    let rms = (sum_sq / count as f64).sqrt() as f32;
    rms.is_finite() && rms >= MIN_PREVIEW_CAPTURE_LATENT_RMS
}

/// Resolve per-sentence static control prompt for the active [`VoiceAnchorMode`].
///
/// Under [`VoiceAnchorMode::VoiceDesignPreview`] once a Voice Design anchor is active
/// (`has_active_prompt == true`, either Sentence 2..N after cold capture or Sentence 1..N on a
/// warm preview cache hit), ALWAYS returns `None` so the baked-in design prompt is never
/// double-applied on top of `[103, ref_patches, 104]`.
pub(crate) fn select_sentence_control_for_mode(
    anchor_mode: VoiceAnchorMode,
    is_custom_voice: bool,
    has_active_prompt: bool,
    fallback_control: Option<&str>,
) -> Option<String> {
    if anchor_mode == VoiceAnchorMode::VoiceDesignPreview && !is_custom_voice && has_active_prompt {
        return None;
    }
    fallback_control.map(str::to_owned)
}

/// Cancellable mutual-exclusion gate for built-in voice anchor cold-start and directory reload.
///
/// Strict lock ordering across `VoxCpm15Pipeline`:
/// `custom_voice_lock -> builtin_anchor_lock -> custom_voices -> voices_dir -> shared.prompts`.
struct BuiltinAnchorGate {
    locked: std::sync::Mutex<bool>,
    cv: std::sync::Condvar,
}

struct BuiltinAnchorGuard<'a> {
    gate: &'a BuiltinAnchorGate,
}

impl BuiltinAnchorGate {
    fn new() -> Self {
        Self {
            locked: std::sync::Mutex::new(false),
            cv: std::sync::Condvar::new(),
        }
    }

    fn lock_blocking(&self) -> BuiltinAnchorGuard<'_> {
        let mut locked = self.locked.lock().unwrap_or_else(|e| e.into_inner());
        while *locked {
            locked = self.cv.wait(locked).unwrap_or_else(|e| e.into_inner());
        }
        *locked = true;
        BuiltinAnchorGuard { gate: self }
    }

    fn lock_cancellable(&self, cancel: &CancelToken) -> Result<BuiltinAnchorGuard<'_>, TtsError> {
        let mut locked = self.locked.lock().unwrap_or_else(|e| e.into_inner());
        while *locked {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let (guard, _) = self
                .cv
                .wait_timeout(
                    locked,
                    std::time::Duration::from_millis(BUILTIN_ANCHOR_WAIT_POLL_MS),
                )
                .unwrap_or_else(|e| e.into_inner());
            locked = guard;
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        *locked = true;
        Ok(BuiltinAnchorGuard { gate: self })
    }
}

impl Drop for BuiltinAnchorGuard<'_> {
    fn drop(&mut self) {
        let mut locked = self.gate.locked.lock().unwrap_or_else(|e| e.into_inner());
        *locked = false;
        // Wake all waiters so a concurrently cancelled `lock_cancellable` waiter cannot consume a
        // `notify_one` signal and leave an indefinite `lock_blocking` waiter deadlocked.
        self.gate.cv.notify_all();
    }
}

/// Load-time telemetry for `VoxCpm15Pipeline`.
#[derive(Debug, Clone)]
pub struct VoxCpmLoadStats {
    pub open_ms: f64,
    pub repack_ms: f64,
    pub repack_cache_hit: bool,
    pub dims: VoxCpm15Dims,
}

/// Maximum bounded Full-NPU session re-initializations for `npu_only` slim bundles
/// (which strip CPU fallback weights and therefore cannot degrade to `CpuOnly`).
const MAX_NPU_ONLY_REINITS: usize = 2;

// Keep validated views tied to the lifetime of both mappings plus the resident's
// matched accelerator health latch (atomically swapped together on recovery).
self_cell::self_cell! {
    struct PreparedVox {
        owner: (Arc<QttsContainer>, Arc<RepackCache>, Arc<AccelBackendHealth>),
        #[covariant]
        dependent: VoxCpm15Engine,
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PreparedVox>();
};

/// Production `VoxCPM 1.5` pipeline implementing the unified `VoicePipeline` trait.
///
/// Serves the frozen `24 kHz` `voice-contract` C-ABI via stateful `44.1 kHz -> 24 kHz`
/// windowed-sinc resampling while running AR+LocDiT on Perf cores and causal AudioVAE on Prime cores.
pub struct VoxCpm15Pipeline {
    decoder_factory: Option<DecoderFactory<[f32]>>,
    prepared: Arc<std::sync::RwLock<Arc<PreparedVox>>>,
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
    custom_voice_lock: std::sync::Mutex<()>,
    builtin_anchor_lock: Arc<BuiltinAnchorGate>,
    pub load_stats: VoxCpmLoadStats,
}

impl VoxCpm15Pipeline {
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
        let has_audio_encoder =
            dims_preview.is_v2 && AudioVaeEncoder::has_encoder_weights(&container);
        let mut voices = container.voices();
        let prepared = PreparedVox::try_new(
            (container, repack, htp_health),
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
            decoder_factory: None,
            prepared: Arc::new(std::sync::RwLock::new(Arc::new(prepared))),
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
            custom_voice_lock: std::sync::Mutex::new(()),
            builtin_anchor_lock: Arc::new(BuiltinAnchorGate::new()),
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
    #[allow(clippy::too_many_arguments)]
    fn ensure_builtin_prompt_locked(
        voice: &VoiceInfo,
        container: &QttsContainer,
        has_audio_encoder: bool,
        eng: &VoxCpm15Engine,
        ar_pool: &ClusterThreadPool,
        shared: &VoxCpmSharedCache,
        voices_dir: &std::sync::RwLock<Option<PathBuf>>,
        builtin_anchor_lock: &BuiltinAnchorGate,
        perf_hint: PerfHint,
        thermal_status: Option<&AtomicU8>,
        cancel: &CancelToken,
    ) -> Result<(u64, VoxCpmVoicePrompt), TtsError> {
        if is_valid_custom_voice_id(&voice.voice_id) {
            return Err(TtsError::UnknownVoice(voice.voice_id.clone()));
        }
        if let Some((ver, mut prompt)) = shared.get_prompt_snapshot(&voice.voice_id) {
            ensure_prompt_embeds_cached(
                &voice.voice_id,
                ver,
                &mut prompt,
                eng,
                ar_pool,
                shared,
                perf_hint,
                cancel,
            )?;
            return Ok((ver, prompt));
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        let _anchor_guard = builtin_anchor_lock.lock_cancellable(cancel)?;
        // Double-checked lookup inside lock so concurrent cold starts never duplicate work.
        if let Some((ver, mut prompt)) = shared.get_prompt_snapshot(&voice.voice_id) {
            ensure_prompt_embeds_cached(
                &voice.voice_id,
                ver,
                &mut prompt,
                eng,
                ar_pool,
                shared,
                perf_hint,
                cancel,
            )?;
            return Ok((ver, prompt));
        }

        let ref_text = canonical_anchor_text(voice);
        let max_lock_patches = if eng.dims.is_v2 {
            super::VOXCPM2_REF_PREFIX_MAX_PATCHES
        } else if eng.execution_profile().offloads_lm() {
            36
        } else {
            MAX_STORED_PATCHES
        };
        let t_anchor = Instant::now();
        let (ref_patches, stopped, encoder_normalized) = synthesize_and_normalize_cold_anchor(
            &ref_text,
            None,
            CANONICAL_BUILTIN_ANCHOR_SEED,
            max_lock_patches,
            container,
            has_audio_encoder,
            eng,
            ar_pool,
            perf_hint,
            thermal_status,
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
            encoder_normalized,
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
                eng,
                ar_pool,
                shared,
                perf_hint,
                cancel,
            )?;
            return Ok((ver, winning_prompt));
        }

        let dir_opt = voices_dir.read().unwrap_or_else(|e| e.into_inner()).clone();
        let mut persisted = false;
        if let Some(dir) = dir_opt {
            if is_valid_builtin_anchor_id(&voice.voice_id) {
                let arch_tag = if eng.dims.is_v2 {
                    VOICE_ARCH_VOXCPM2
                } else {
                    VOICE_ARCH_VOXCPM15
                };
                let display_name = sanitize_voice_display_name(&voice.display_name)
                    .unwrap_or_else(|| voice.voice_id.clone());
                let language_tag = if voice.language_tag.trim().is_empty() {
                    "zh-CN".to_owned()
                } else {
                    voice.language_tag.clone()
                };
                let record = StoredVoiceRecord {
                    meta: StoredVoiceMeta {
                        origin: AnchorOrigin::ColdGen,
                        voice_id: voice.voice_id.clone(),
                        display_name,
                        language_tag,
                        preview_text: ref_text,
                        created_at_ms: now_epoch_ms(),
                    },
                    arch_tag,
                    patch_size: eng.dims.patch_size,
                    feat_dim: eng.dims.feat_dim,
                    prompt_patches: winning_prompt.prompt_patches.clone(),
                };
                match save_builtin_anchor_atomic(&dir, &record) {
                    Ok(()) => persisted = true,
                    Err(err) => {
                        crate::diagnostics::log(|| {
                            format!(
                                "stage=builtin_anchor_save_err voice={} err={err}",
                                voice.voice_id
                            )
                        });
                    }
                }
            }
        }
        let anchor_ms = t_anchor.elapsed().as_secs_f64() * 1000.0;
        crate::diagnostics::log(|| {
            format!(
                "stage=builtin_anchor_locked voice={} patches={} stopped={stopped} persisted={persisted} ms={anchor_ms:.1}",
                voice.voice_id,
                winning_prompt.prompt_patches.len(),
            )
        });
        Ok((ver, winning_prompt))
    }
}

fn canonical_anchor_text(voice: &VoiceInfo) -> String {
    let trimmed = voice.preview_text.trim();
    if trimmed.chars().count() >= 12 {
        trimmed.to_owned()
    } else {
        CANONICAL_BUILTIN_ANCHOR_TEXT.to_owned()
    }
}

/// Convert a decoded anchor waveform into clean `-20 dBFS` `AudioVaeEncoder` latent space
/// (matching VoxCPM2's training distribution for `[103, ref_audio, 104]`).
///
/// Lazily loads `AudioVaeEncoder` against the already-mmap'd `.qtts` container and drops it
/// immediately afterward (0 residual RSS). Propagates `Cancelled`; non-fatal preprocessing or
/// encoder errors return `Ok(None)` so callers fall back cleanly to validated raw patches.
fn try_reencode_anchor_waveform(
    pcm_native: &[f32],
    container: &QttsContainer,
    dims: &VoxCpm15Dims,
    pool: &ClusterThreadPool,
    cancel: &CancelToken,
) -> Result<Option<Vec<Vec<f32>>>, TtsError> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if !dims.is_v2 || pcm_native.is_empty() || !pcm_native.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }
    let pcm_i16: Vec<i16> = pcm_native
        .iter()
        .map(|&x| (x.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();
    let patch_samples = dims.patch_size * dims.encoder_hop_length;
    let (clean_pcm, _ref_stats) = match preprocess_reference_pcm16(
        &pcm_i16,
        dims.sample_rate,
        dims.encode_sample_rate,
        patch_samples,
        super::VOXCPM2_REF_PREFIX_MAX_PATCHES,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            crate::diagnostics::log(|| {
                format!("stage=anchor_reencode_skip reason=preprocess err={err}")
            });
            return Ok(None);
        }
    };
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    let encoder = match AudioVaeEncoder::load(container, dims) {
        Ok(enc) => enc,
        Err(err) => {
            crate::diagnostics::log(|| {
                format!("stage=anchor_reencode_skip reason=load_encoder err={err}")
            });
            return Ok(None);
        }
    };
    let encoded_res = encoder.encode_patches(pool, &clean_pcm, dims.patch_size, cancel);
    drop(encoder);
    let encoded = match encoded_res {
        Ok(patches) => patches,
        Err(TtsError::Cancelled) => return Err(TtsError::Cancelled),
        Err(err) => {
            crate::diagnostics::log(|| {
                format!("stage=anchor_reencode_skip reason=encode err={err}")
            });
            return Ok(None);
        }
    };
    let pd = dims.patch_size * dims.feat_dim;
    if encoded.len() < MIN_BUILTIN_ANCHOR_PATCHES
        || encoded.len() > super::VOXCPM2_REF_PREFIX_MAX_PATCHES
        || !encoded
            .iter()
            .all(|p| p.len() == pd && p.iter().all(|v| v.is_finite()))
    {
        return Ok(None);
    }
    Ok(Some(encoded))
}

/// Canonicalized latent patches paired with `encoder_normalized` (`true` iff the patches already
/// passed through `AudioVaeEncoder` and do not need a redundant decode/re-encode round-trip).
pub(crate) type NormalizedPatches = (Vec<Vec<f32>>, bool);

/// Core decision helper for refining streaming Voice Design S1 captured patches before publishing.
///
/// On VoxCPM2 (`is_v2 == true`), decodes `captured_patches`, checks acoustic health via
/// [`assess_anchor_waveform_health`], and when an `AudioVaeEncoder` is bundled
/// (`has_audio_encoder == true`), re-encodes the decoded waveform into clean `-20 dBFS`
/// `AudioVaeEncoder` latent space (matching `synthesize_and_normalize_cold_anchor`).
///
/// Returns:
/// - `Ok(Some((canonical_patches, encoder_normalized)))` when the anchor is healthy (with
///   `encoder_normalized == true` iff `is_v2 && has_audio_encoder` actually re-encoded via
///   `AudioVaeEncoder`).
/// - `Ok(None)` when the capture fails waveform health, decode fails non-fatally, or
///   `has_audio_encoder` is true and re-encoding finds no usable voiced speech (preventing S2..N
///   from locking onto an unvoiced/whispery/noisy S1).
/// - `Err(TtsError::Cancelled)` if cancelled at any stage.
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_preview_captured_patches_with<FDecode, FReencode>(
    captured_patches: Vec<Vec<f32>>,
    is_v2: bool,
    patch_size: usize,
    feat_dim: usize,
    has_audio_encoder: bool,
    cancel: &CancelToken,
    decode_fn: FDecode,
    reencode_fn: FReencode,
) -> Result<Option<NormalizedPatches>, TtsError>
where
    FDecode: FnOnce(&[f32], usize, &CancelToken) -> Result<Vec<f32>, TtsError>,
    FReencode: FnOnce(&[f32], &CancelToken) -> Result<Option<Vec<Vec<f32>>>, TtsError>,
{
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }

    let (mut ref_patches, encoder_normalized) = if is_v2 {
        let Some(pd) = patch_size.checked_mul(feat_dim) else {
            return Ok(None);
        };
        if pd == 0
            || captured_patches.is_empty()
            || !captured_patches
                .iter()
                .all(|p| p.len() == pd && p.iter().all(|v| v.is_finite()))
        {
            return Ok(None);
        }
        let Some(t_frames) = captured_patches.len().checked_mul(patch_size) else {
            return Ok(None);
        };
        let mut flat = Vec::with_capacity(captured_patches.len().saturating_mul(pd));
        for p in &captured_patches {
            flat.extend_from_slice(p);
        }
        let pcm = match decode_fn(&flat, t_frames, cancel) {
            Ok(pcm) => pcm,
            Err(TtsError::Cancelled) => return Err(TtsError::Cancelled),
            Err(err) => {
                crate::diagnostics::log(|| format!("stage=preview_anchor_decode_skip err={err}"));
                return Ok(None);
            }
        };
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        let health = assess_anchor_waveform_health(&pcm);
        crate::diagnostics::log(|| {
            format!(
                "stage=preview_anchor_health patches={} rms={:.4} peak={:.4} clips={} jump={:.4} healthy={}",
                captured_patches.len(),
                health.rms,
                health.peak,
                health.clip_count,
                health.high_jump_ratio,
                health.is_healthy
            )
        });
        if !health.is_healthy {
            return Ok(None);
        }

        if has_audio_encoder {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            match reencode_fn(&pcm, cancel) {
                Ok(Some(reencoded)) => {
                    if reencoded.is_empty()
                        || reencoded.len() > super::VOXCPM2_REF_PREFIX_MAX_PATCHES
                        || !reencoded
                            .iter()
                            .all(|p| p.len() == pd && p.iter().all(|v| v.is_finite()))
                    {
                        crate::diagnostics::log(|| {
                            format!(
                                "stage=preview_anchor_reencode_skip raw_patches={} reason=invalid_shape",
                                captured_patches.len()
                            )
                        });
                        return Ok(None);
                    }
                    crate::diagnostics::log(|| {
                        format!(
                            "stage=preview_anchor_reencoded raw_patches={} enc_patches={}",
                            captured_patches.len(),
                            reencoded.len()
                        )
                    });
                    (reencoded, true)
                }
                Ok(None) => {
                    crate::diagnostics::log(|| {
                        format!(
                            "stage=preview_anchor_reencode_skip raw_patches={} reason=no_voiced_speech",
                            captured_patches.len()
                        )
                    });
                    return Ok(None);
                }
                Err(TtsError::Cancelled) => return Err(TtsError::Cancelled),
                Err(err) => {
                    crate::diagnostics::log(|| {
                        format!(
                            "stage=preview_anchor_reencode_skip raw_patches={} err={err}",
                            captured_patches.len()
                        )
                    });
                    return Ok(None);
                }
            }
        } else {
            (captured_patches, false)
        }
    } else {
        (captured_patches, false)
    };

    canonicalize_patches_f16(&mut ref_patches);
    Ok(Some((ref_patches, encoder_normalized)))
}

/// Decode, health-check, and (when bundled) `AudioVaeEncoder`-reencode streaming Voice Design S1
/// captured patches before publishing into `VoxCpmSharedCache`.
fn refine_preview_captured_patches(
    captured_patches: Vec<Vec<f32>>,
    container: &QttsContainer,
    has_audio_encoder: bool,
    eng: &VoxCpm15Engine,
    ar_pool: &ClusterThreadPool,
    cancel: &CancelToken,
) -> Result<Option<NormalizedPatches>, TtsError> {
    refine_preview_captured_patches_with(
        captured_patches,
        eng.dims.is_v2,
        eng.dims.patch_size,
        eng.dims.feat_dim,
        has_audio_encoder,
        cancel,
        |flat, t_frames, tok| eng.audio_vae.decode_full(ar_pool, flat, t_frames, tok),
        |pcm, tok| try_reencode_anchor_waveform(pcm, container, &eng.dims, ar_pool, tok),
    )
}

/// Optionally align cached Voice Design preview patches into clean `-20 dBFS` `AudioVaeEncoder`
/// latent space without holding any pipeline lock (`custom_voice_lock`, `custom_voices`, or
/// `shared.prompts`). Falls back cleanly to `cached_patches` on any non-cancel failure.
/// Returns `(patches, encoder_normalized)`.
fn normalize_cached_style_patches(
    cached_patches: Vec<Vec<f32>>,
    prepared: &std::sync::RwLock<Arc<PreparedVox>>,
    profile: &DeviceProfile,
    has_audio_encoder: bool,
    cancel: &CancelToken,
) -> Result<NormalizedPatches, TtsError> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if !has_audio_encoder || cached_patches.is_empty() {
        return Ok((cached_patches, false));
    }
    let resident = Arc::clone(&prepared.read().unwrap_or_else(|e| e.into_inner()));
    let container = &resident.borrow_owner().0;
    let eng = resident.borrow_dependent();
    if !eng.dims.is_v2 {
        return Ok((cached_patches, false));
    }
    let pd = eng.dims.patch_size * eng.dims.feat_dim;
    if !cached_patches
        .iter()
        .all(|p| p.len() == pd && p.iter().all(|v| v.is_finite()))
    {
        return Ok((cached_patches, false));
    }
    let threads = profile.cooperative_mask(true).len().clamp(1, 4);
    let pool = ClusterThreadPool::for_role(profile, ClusterRole::PerfSteady, Some(threads));
    let mut flat = Vec::with_capacity(cached_patches.len() * pd);
    for p in &cached_patches {
        flat.extend_from_slice(p);
    }
    let t_frames = cached_patches.len() * eng.dims.patch_size;
    let pcm_native = match eng.audio_vae.decode_full(&pool, &flat, t_frames, cancel) {
        Ok(pcm) => pcm,
        Err(TtsError::Cancelled) => return Err(TtsError::Cancelled),
        Err(err) => {
            crate::diagnostics::log(|| {
                format!("stage=style_cache_normalize_skip reason=decode err={err}")
            });
            return Ok((cached_patches, false));
        }
    };
    if let Some(mut reencoded) =
        try_reencode_anchor_waveform(&pcm_native, container, &eng.dims, &pool, cancel)?
    {
        canonicalize_patches_f16(&mut reencoded);
        crate::diagnostics::log(|| {
            format!(
                "stage=style_cache_normalized in_patches={} out_patches={}",
                cached_patches.len(),
                reencoded.len()
            )
        });
        Ok((reencoded, true))
    } else {
        Ok((cached_patches, false))
    }
}

/// Synthesize a cold-start acoustic anchor with up to 3 deterministic seed attempts, checking
/// decoded waveform acoustic health (`assess_anchor_waveform_health`) and aligning VoxCPM2
/// anchors into `-20 dBFS` `AudioVaeEncoder` latent space when encoder weights are bundled.
///
/// Shared by both `ensure_builtin_prompt_locked` (`style_control = None`) and
/// `create_voice_from_style` cold synthesis (`style_control = Some(clean_control)`).
/// Returns `(canonical_patches, stopped_by_head, encoder_normalized)`.
#[allow(clippy::too_many_arguments)]
fn synthesize_and_normalize_cold_anchor(
    ref_text: &str,
    style_control: Option<&str>,
    base_seed: u64,
    max_lock_patches: usize,
    container: &QttsContainer,
    has_audio_encoder: bool,
    eng: &VoxCpm15Engine,
    ar_pool: &ClusterThreadPool,
    perf_hint: PerfHint,
    thermal_status: Option<&AtomicU8>,
    cancel: &CancelToken,
) -> Result<(Vec<Vec<f32>>, bool, bool), TtsError> {
    let pd = eng.dims.patch_size * eng.dims.feat_dim;
    // Cap VoxCPM2 AR generation directly at `max_lock_patches` (30) so cold-start anchoring
    // never wastes AR steps on tail patches that would be truncated anyway. On VoxCPM 1.5 the
    // prompt pairs `ref_text` with full utterance latents, so allow `+1` to detect overflow.
    let lock_max_len = if eng.dims.is_v2 {
        max_lock_patches
    } else {
        max_lock_patches + 1
    };

    struct ColdAnchorCandidate {
        patches: Vec<Vec<f32>>,
        pcm: Option<Vec<f32>>,
        health: AnchorHealth,
        stopped: bool,
    }

    let mut best_candidate: Option<ColdAnchorCandidate> = None;
    let mut last_invalid_detail = String::new();

    for (attempt, &offset) in COLD_ANCHOR_SEED_OFFSETS.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let seed = base_seed.wrapping_add(offset);
        let lock_cfg = VoxCpmGenerateConfig {
            text: ref_text.to_owned(),
            max_len: lock_max_len,
            retry_badcase: false,
            seed,
            prompt: None,
            perf_hint,
            style_control: style_control.map(str::to_owned),
            ..Default::default()
        };
        let mut ref_patches: Vec<Vec<f32>> = Vec::with_capacity(max_lock_patches);
        let mut emitted_patches = 0usize;
        let (_latents, stopped, _tok_n, _pre_ms, _ar_ms) = eng.generate_latents_with_thermal(
            ar_pool,
            &lock_cfg,
            cancel,
            thermal_status,
            |_idx, patch| {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                emitted_patches += 1;
                if ref_patches.len() < max_lock_patches {
                    ref_patches.push(patch.to_vec());
                }
                Ok(())
            },
        )?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        let v15_incomplete = !eng.dims.is_v2 && (!stopped || emitted_patches > max_lock_patches);
        if ref_patches.len() < MIN_BUILTIN_ANCHOR_PATCHES
            || v15_incomplete
            || !ref_patches
                .iter()
                .all(|p| p.len() == pd && p.iter().all(|v| v.is_finite()))
        {
            last_invalid_detail = format!(
                "attempt={attempt} seed={seed} patches={} emitted={emitted_patches} stopped={stopped}",
                ref_patches.len()
            );
            continue;
        }

        let mut flat = Vec::with_capacity(ref_patches.len() * pd);
        for p in &ref_patches {
            flat.extend_from_slice(p);
        }
        let t_frames = ref_patches.len() * eng.dims.patch_size;
        let pcm_opt = match eng.audio_vae.decode_full(ar_pool, &flat, t_frames, cancel) {
            Ok(pcm) => Some(pcm),
            Err(TtsError::Cancelled) => return Err(TtsError::Cancelled),
            Err(err) => {
                crate::diagnostics::log(|| {
                    format!("stage=cold_anchor_decode_skip attempt={attempt} seed={seed} err={err}")
                });
                None
            }
        };

        if let Some(pcm) = pcm_opt {
            let health = assess_anchor_waveform_health(&pcm);
            crate::diagnostics::log(|| {
                format!(
                    "stage=cold_anchor_health attempt={attempt} seed={seed} patches={} rms={:.4} peak={:.4} clips={} jump={:.4} healthy={}",
                    ref_patches.len(),
                    health.rms,
                    health.peak,
                    health.clip_count,
                    health.high_jump_ratio,
                    health.is_healthy
                )
            });
            if health.is_healthy {
                best_candidate = Some(ColdAnchorCandidate {
                    patches: ref_patches,
                    pcm: Some(pcm),
                    health,
                    stopped,
                });
                break;
            }
            if health.all_finite {
                let replace = match &best_candidate {
                    None => true,
                    Some(prev) => health.penalty_score() < prev.health.penalty_score(),
                };
                if replace {
                    best_candidate = Some(ColdAnchorCandidate {
                        patches: ref_patches,
                        pcm: Some(pcm),
                        health,
                        stopped,
                    });
                }
            }
        } else if best_candidate.is_none() {
            let fallback_health = AnchorHealth {
                sample_count: 0,
                rms: 0.0,
                peak: 0.0,
                clip_count: 0,
                clip_ratio: 0.0,
                high_jump_ratio: 0.0,
                all_finite: true,
                is_healthy: true,
            };
            best_candidate = Some(ColdAnchorCandidate {
                patches: ref_patches,
                pcm: None,
                health: fallback_health,
                stopped,
            });
            break;
        }
    }

    let Some(ColdAnchorCandidate {
        patches: mut chosen_patches,
        pcm: chosen_pcm,
        health: _health,
        stopped,
    }) = best_candidate
    else {
        return Err(TtsError::Internal(format!(
            "cold anchor synthesis produced invalid patches across {} attempts ({last_invalid_detail})",
            COLD_ANCHOR_SEED_OFFSETS.len()
        )));
    };

    if chosen_pcm.is_some() {
        observation::record(|s| s.anchor_health = Some(_health.summary()));
    }
    let mut encoder_normalized = false;
    if eng.dims.is_v2 && has_audio_encoder {
        if let Some(ref pcm_native) = chosen_pcm {
            if let Some(reencoded) =
                try_reencode_anchor_waveform(pcm_native, container, &eng.dims, ar_pool, cancel)?
            {
                crate::diagnostics::log(|| {
                    format!(
                        "stage=cold_anchor_reencoded raw_patches={} enc_patches={}",
                        chosen_patches.len(),
                        reencoded.len()
                    )
                });
                chosen_patches = reencoded;
                encoder_normalized = true;
            }
        }
    }

    canonicalize_patches_f16(&mut chosen_patches);
    Ok((chosen_patches, stopped, encoder_normalized))
}

/// Maximum wait time when acquiring a `WorkerPermit` during cold-path Voice Design creation
/// (gives a stopping UI preview stream time to unwind and drop its permit on Full-NPU devices).
const STYLE_ANCHOR_PERMIT_WAIT_MS: u64 = 3_000;
const STYLE_ANCHOR_PERMIT_POLL_MS: u64 = 15;

/// Recover a poisoned resident `PreparedVox` using either bounded Full-NPU re-initialization
/// (for `npu_only` slim bundles) or clean `CpuOnly` fallback (for full hybrid bundles).
#[allow(clippy::too_many_arguments)]
fn recover_prepared_resident(
    prepared: &std::sync::RwLock<Arc<PreparedVox>>,
    npu_only: bool,
    cache_dir: &Path,
    accel_cfg: &AccelOffloadConfig,
    staged_backends: Option<&[(String, PathBuf)]>,
    npu_reinit_attempts: &std::sync::atomic::AtomicUsize,
    profile: &DeviceProfile,
    shared: &Arc<VoxCpmSharedCache>,
    vocoder_precision: VocoderPrecision,
) -> Result<(Arc<PreparedVox>, bool), TtsError> {
    crate::runtime::subgraph::recover_resident_if_needed(
        prepared,
        |cur| {
            let (_, _, health) = cur.borrow_owner();
            health.is_poisoned()
                && (npu_only
                    || cur.borrow_dependent().execution_profile().offloads_loc_dit())
        },
        |cur| {
            let (container, repack, _) = cur.borrow_owner();
            if npu_only {
                let attempt = npu_reinit_attempts.fetch_add(1, Ordering::AcqRel);
                if attempt >= MAX_NPU_ONLY_REINITS {
                    return Err(TtsError::InvalidModel(format!(
                        "NPU-only slim VoxCPM2 exceeded bounded NPU recovery attempts ({MAX_NPU_ONLY_REINITS})"
                    )));
                }
                crate::diagnostics::log(|| {
                    format!(
                        "[voice-hetero] NPU-only slim bundle poisoned; attempting bounded Full-NPU re-init ({}/{MAX_NPU_ONLY_REINITS})",
                        attempt + 1
                    )
                });
                let fresh_bundle = resolve_voxcpm_accel_bundle(
                    profile,
                    cache_dir,
                    container.model_fingerprint,
                    true,
                    cur.borrow_dependent().dims.dit_mean_mode,
                    accel_cfg,
                    staged_backends,
                );
                let fresh_health = Arc::clone(&fresh_bundle.health);
                PreparedVox::try_new(
                    (Arc::clone(container), Arc::clone(repack), fresh_health),
                    |(model, cache, _)| {
                        VoxCpm15Engine::load_with_bundle_and_precision(
                            model,
                            cache,
                            profile.isa_tier,
                            shared,
                            &fresh_bundle,
                            vocoder_precision,
                        )
                    },
                )
            } else {
                crate::diagnostics::log(|| {
                    "[voice-hetero] accelerator backend poisoned on prior request; recovering resident engine onto CpuOnly"
                        .into()
                });
                let cpu_bundle = VoxCpmHtpBundle::cpu_only();
                let cpu_health = Arc::clone(&cpu_bundle.health);
                PreparedVox::try_new(
                    (Arc::clone(container), Arc::clone(repack), cpu_health),
                    |(model, cache, _)| {
                        VoxCpm15Engine::load_with_bundle_and_precision(
                            model,
                            cache,
                            profile.isa_tier,
                            shared,
                            &cpu_bundle,
                            vocoder_precision,
                        )
                    },
                )
            }
        },
    )
}

fn try_extract_cached_style_patches(
    shared: &VoxCpmSharedCache,
    style_key: &str,
    pd: usize,
) -> Option<NormalizedPatches> {
    let (_, cached) = shared.get_prompt_snapshot(style_key)?;
    if cached.prompt_patches.len() < MIN_BUILTIN_ANCHOR_PATCHES
        || !cached
            .prompt_patches
            .iter()
            .all(|p| p.len() == pd && p.iter().all(|v| v.is_finite()))
    {
        return None;
    }
    let encoder_normalized = cached.encoder_normalized;
    let mut patches = cached.prompt_patches;
    if patches.len() > super::VOXCPM2_REF_PREFIX_MAX_PATCHES {
        patches.truncate(super::VOXCPM2_REF_PREFIX_MAX_PATCHES);
    }
    canonicalize_patches_f16(&mut patches);
    Some((patches, encoder_normalized))
}

/// Resolve a WYSIWYG style preview cache hit, skipping `normalize_cached` iff the cached entry
/// is already verified in-memory to be `AudioVaeEncoder` output (`encoder_normalized == true`).
fn try_resolve_cached_style_patches<N>(
    shared: &VoxCpmSharedCache,
    style_key: &str,
    pd: usize,
    cancel: &CancelToken,
    normalize_cached: N,
) -> Result<Option<NormalizedPatches>, TtsError>
where
    N: FnOnce(Vec<Vec<f32>>, &CancelToken) -> Result<NormalizedPatches, TtsError>,
{
    let Some((patches, already_normalized)) =
        try_extract_cached_style_patches(shared, style_key, pd)
    else {
        return Ok(None);
    };
    if already_normalized {
        Ok(Some((patches, true)))
    } else {
        normalize_cached(patches, cancel).map(Some)
    }
}

enum PermitOrCachedStyle<P> {
    Permit(P),
    Cached(NormalizedPatches),
}

/// Acquire a synthesis worker permit with bounded cancellable polling, re-checking the
/// WYSIWYG preview cache on every retry iteration and once more immediately after acquiring
/// the permit (closing the race where a stopping preview publishes just before releasing).
#[allow(clippy::too_many_arguments)]
fn acquire_style_anchor_permit_or_cached<P, A, N>(
    shared: &VoxCpmSharedCache,
    style_key: &str,
    pd: usize,
    cancel: &CancelToken,
    deadline: Instant,
    poll_interval: std::time::Duration,
    mut try_acquire: A,
    mut normalize_cached: N,
) -> Result<PermitOrCachedStyle<P>, TtsError>
where
    A: FnMut() -> Result<P, TtsError>,
    N: FnMut(Vec<Vec<f32>>, &CancelToken) -> Result<NormalizedPatches, TtsError>,
{
    let permit = loop {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if let Some(resolved) = try_resolve_cached_style_patches(
            shared,
            style_key,
            pd,
            cancel,
            &mut normalize_cached,
        )? {
            return Ok(PermitOrCachedStyle::Cached(resolved));
        }
        match try_acquire() {
            Ok(permit) => break permit,
            Err(err) => {
                if Instant::now() >= deadline {
                    return Err(err);
                }
                std::thread::sleep(poll_interval);
            }
        }
    };
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if let Some(resolved) =
        try_resolve_cached_style_patches(shared, style_key, pd, cancel, &mut normalize_cached)?
    {
        return Ok(PermitOrCachedStyle::Cached(resolved));
    }
    Ok(PermitOrCachedStyle::Permit(permit))
}

/// Core implementation of text-designed Voice Design anchor creation shared by
/// `VoxCpm15Pipeline::create_voice_from_style` and unit tests.
///
/// Strict lock ordering preserved:
/// `custom_voice_lock -> builtin_anchor_lock -> custom_voices -> voices_dir -> shared.prompts`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn create_voice_from_style_with_synth<F>(
    is_v2: bool,
    patch_size: usize,
    feat_dim: usize,
    builtin_voices: &[VoiceInfo],
    shared: &VoxCpmSharedCache,
    voices_dir: &std::sync::RwLock<Option<PathBuf>>,
    custom_voices: &std::sync::RwLock<Vec<StoredVoiceMeta>>,
    custom_voice_lock: &std::sync::Mutex<()>,
    display_name: &str,
    control_prompt: &str,
    language_tag: Option<&str>,
    cancel: &CancelToken,
    synthesize_cold: F,
) -> Result<StoredVoiceMeta, TtsError>
where
    F: FnOnce(&VoiceInfo, &str, &CancelToken) -> Result<(Vec<Vec<f32>>, Option<Vec<f32>>), TtsError>,
{
    create_voice_from_style_impl(
        is_v2,
        patch_size,
        feat_dim,
        builtin_voices,
        shared,
        voices_dir,
        custom_voices,
        custom_voice_lock,
        display_name,
        control_prompt,
        language_tag,
        cancel,
        |patches, _| Ok((patches, false)),
        |base, ctrl, tok| {
            let (patches, embeds) = synthesize_cold(base, ctrl, tok)?;
            Ok((patches, embeds, false))
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn create_voice_from_style_impl<N, F>(
    is_v2: bool,
    patch_size: usize,
    feat_dim: usize,
    builtin_voices: &[VoiceInfo],
    shared: &VoxCpmSharedCache,
    voices_dir: &std::sync::RwLock<Option<PathBuf>>,
    custom_voices: &std::sync::RwLock<Vec<StoredVoiceMeta>>,
    custom_voice_lock: &std::sync::Mutex<()>,
    display_name: &str,
    control_prompt: &str,
    language_tag: Option<&str>,
    cancel: &CancelToken,
    normalize_cached: N,
    synthesize_cold: F,
) -> Result<StoredVoiceMeta, TtsError>
where
    N: FnOnce(Vec<Vec<f32>>, &CancelToken) -> Result<NormalizedPatches, TtsError>,
    F: FnOnce(
        &VoiceInfo,
        &str,
        &CancelToken,
    ) -> Result<(Vec<Vec<f32>>, Option<Vec<f32>>, bool), TtsError>,
{
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if !is_v2 {
        return Err(TtsError::InvalidModel(
            "voice design anchor creation requires VoxCPM2".into(),
        ));
    }
    let clean_name = sanitize_voice_display_name(display_name)
        .ok_or_else(|| TtsError::InvalidArgument("display_name must not be empty".into()))?;
    let clean_control = crate::style::sanitize_control_prompt(control_prompt)
        .ok_or_else(|| TtsError::InvalidArgument("control_prompt must not be empty".into()))?;

    // Fail fast before synthesis if store is unconfigured or already at capacity.
    if custom_voices
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .len()
        >= MAX_CUSTOM_VOICES
    {
        return Err(TtsError::InvalidArgument(format!(
            "maximum custom voices ({MAX_CUSTOM_VOICES}) reached; delete one before creating another"
        )));
    }
    if voices_dir
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .is_none()
    {
        return Err(TtsError::InvalidArgument(
            "voices_dir must be configured before creating a designed voice anchor".into(),
        ));
    }

    let fallback_voice;
    let base_voice: &VoiceInfo = match builtin_voices
        .iter()
        .find(|v| v.voice_id == "voxcpm_default")
        .or_else(|| builtin_voices.first())
    {
        Some(v) => v,
        None => {
            fallback_voice = VoiceInfo {
                voice_id: "voxcpm_default".into(),
                display_name: "VoxCPM2 默认音色 (48kHz)".into(),
                language_tag: "zh-CN".into(),
                preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
            };
            &fallback_voice
        }
    };
    let style_key = super::prompt_cache_key(&base_voice.voice_id, false, Some(&clean_control));
    let pd = patch_size
        .checked_mul(feat_dim)
        .filter(|&n| n > 0)
        .ok_or_else(|| TtsError::InvalidArgument("invalid patch dimensions".into()))?;

    // WYSIWYG cache hit: reuse exact previewed style-keyed patches when valid.
    // Skip redundant `AudioVAE -> AudioVaeEncoder` round-trip when the preview already
    // normalized the patches into clean `-20 dBFS` `AudioVaeEncoder` latent space.
    let mut cache_hit = false;
    let (patches, cached_feat_embeds, encoder_normalized) =
        if let Some((normalized, norm_flag)) =
            try_resolve_cached_style_patches(shared, &style_key, pd, cancel, normalize_cached)?
        {
            cache_hit = true;
            // Drop pre-f16 embeddings so lazy LocEnc encoding matches exact stored f16 values.
            (normalized, None, norm_flag)
        } else {
            synthesize_cold(base_voice, &clean_control, cancel)?
        };
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if patches.len() < MIN_BUILTIN_ANCHOR_PATCHES
        || patches.len() > super::VOXCPM2_REF_PREFIX_MAX_PATCHES
        || !patches
            .iter()
            .all(|p| p.len() == pd && p.iter().all(|v| v.is_finite()))
    {
        return Err(TtsError::Internal(format!(
            "voice design anchor produced invalid patches (patches={})",
            patches.len()
        )));
    }

    let lang = language_tag
        .map(str::trim)
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 16
                && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
        })
        .unwrap_or("zh-CN")
        .to_owned();
    let preview_text = default_preview_text_for_lang(&lang);
    let patch_count = patches.len();

    let _guard = custom_voice_lock
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    let mut customs = custom_voices
        .write()
        .unwrap_or_else(|e| e.into_inner());
    if customs.len() >= MAX_CUSTOM_VOICES {
        return Err(TtsError::InvalidArgument(format!(
            "maximum custom voices ({MAX_CUSTOM_VOICES}) reached"
        )));
    }
    let voices_dir_guard = voices_dir.read().unwrap_or_else(|e| e.into_inner());
    let Some(dir) = voices_dir_guard.as_ref() else {
        return Err(TtsError::InvalidArgument(
            "voices_dir must be configured before creating a designed voice anchor".into(),
        ));
    };

    let mut voice_id = generate_custom_voice_id();
    while customs.iter().any(|v| v.voice_id == voice_id)
        || builtin_voices.iter().any(|v| v.voice_id == voice_id)
        || dir.join(format!("{voice_id}.bbvoice")).exists()
    {
        voice_id = generate_custom_voice_id();
    }
    let meta = StoredVoiceMeta {
        origin: AnchorOrigin::Designed,
        voice_id: voice_id.clone(),
        display_name: clean_name,
        language_tag: lang,
        preview_text,
        created_at_ms: now_epoch_ms(),
    };
    let record = StoredVoiceRecord {
        meta: meta.clone(),
        arch_tag: VOICE_ARCH_VOXCPM2,
        patch_size,
        feat_dim,
        prompt_patches: patches.clone(),
    };
    save_bbvoice_atomic(dir, &record)?;
    drop(voices_dir_guard);

    shared.set_prompt(
        &voice_id,
        VoxCpmVoicePrompt {
            origin: AnchorOrigin::Designed,
            prompt_text: String::new(),
            prompt_patches: patches,
            cached_feat_embeds,
            encoder_normalized,
        },
    );
    customs.push(meta.clone());

    crate::diagnostics::log(|| {
        format!(
            "stage=voice_design_anchor voice={} patches={patch_count} cache_hit={cache_hit}",
            meta.voice_id
        )
    });
    Ok(meta)
}

#[allow(clippy::too_many_arguments)]
fn ensure_prompt_embeds_cached(
    voice_id: &str,
    version: u64,
    prompt: &mut VoxCpmVoicePrompt,
    eng: &VoxCpm15Engine,
    ar_pool: &ClusterThreadPool,
    shared: &VoxCpmSharedCache,
    perf_hint: PerfHint,
    cancel: &CancelToken,
) -> Result<(), TtsError> {
    if prompt.cached_feat_embeds.is_none() && !prompt.prompt_patches.is_empty() {
        let _phase = enter(Phase::AnchorInit);
        let start = Instant::now();
        let result = eng.preencode_prompt_patches(ar_pool, &prompt.prompt_patches, perf_hint, cancel);
        observation::record(|s| {
            s.anchor_ms += start.elapsed().as_secs_f64() * 1000.;
            s.anchor_failed |= result.is_err();
        });
        let embeds = result?;
        let _ = shared.set_prompt_embeds_if_present(voice_id, version, embeds.clone());
        prompt.cached_feat_embeds = Some(embeds);
    }
    Ok(())
}

/// Load persisted or pre-bundled built-in voice anchors from `<dir>/anchors/<voice_id>.bbvoice`
/// into `shared.prompts` without touching `custom_voices`.
fn load_builtin_anchors_into_cache(
    dir: &Path,
    builtin_voices: &[VoiceInfo],
    shared: &VoxCpmSharedCache,
    arch_tag: u32,
    patch_size: usize,
    feat_dim: usize,
    is_v2: bool,
) -> usize {
    let mut loaded_count = 0usize;
    for voice in builtin_voices {
        if !is_valid_builtin_anchor_id(&voice.voice_id) {
            continue;
        }
        match load_builtin_anchor(dir, &voice.voice_id, arch_tag, patch_size, feat_dim) {
            Ok(Some(rec)) => {
                let prompt_text = if is_v2 {
                    String::new()
                } else if !rec.meta.preview_text.trim().is_empty() {
                    rec.meta.preview_text
                } else {
                    continue;
                };
                let mut patches = rec.prompt_patches;
                if is_v2 && patches.len() > super::VOXCPM2_REF_PREFIX_MAX_PATCHES {
                    patches.truncate(super::VOXCPM2_REF_PREFIX_MAX_PATCHES);
                }
                let patch_count = patches.len();
                let already_same = shared
                    .get_prompt_snapshot(&voice.voice_id)
                    .is_some_and(|(_, cur)| {
                        cur.prompt_patches == patches && cur.prompt_text == prompt_text
                    });
                if !already_same {
                    // `.bbvoice` files do not persist encoder-normalization provenance; mark
                    // disk-reloaded anchors `encoder_normalized: false` honestly.
                    shared.set_prompt(
                        &voice.voice_id,
                        VoxCpmVoicePrompt {
                            origin: match rec.meta.origin {
                                AnchorOrigin::Unknown => AnchorOrigin::Bundled,
                                known => known,
                            },
                            prompt_text,
                            prompt_patches: patches,
                            cached_feat_embeds: None,
                            encoder_normalized: false,
                        },
                    );
                }
                loaded_count += 1;
                crate::diagnostics::log(|| {
                    format!(
                        "stage=builtin_anchor_loaded voice={} patches={patch_count} reused={already_same}",
                        voice.voice_id
                    )
                });
            }
            Ok(None) => {}
            Err(err) => {
                crate::diagnostics::log(|| {
                    format!(
                        "stage=builtin_anchor_load_skip voice={} err={err}",
                        voice.voice_id
                    )
                });
            }
        }
    }
    loaded_count
}

/// Reload persisted custom VoxCPM2 `.bbvoice` records from `dir` into `shared` and `custom_voices`.
///
/// Disk-reloaded records always use `encoder_normalized: false` because `.bbvoice` does not encode
/// whether the stored patches originally passed through `AudioVaeEncoder`.
fn load_custom_voices_into_cache(
    dir: &Path,
    builtin_voices: &[VoiceInfo],
    shared: &VoxCpmSharedCache,
    custom_voices: &std::sync::RwLock<Vec<StoredVoiceMeta>>,
    patch_size: usize,
    feat_dim: usize,
) -> usize {
    let loaded = load_all_bbvoices(dir, VOICE_ARCH_VOXCPM2, patch_size, feat_dim);
    let mut customs = custom_voices.write().unwrap_or_else(|e| e.into_inner());
    // Purge previously loaded custom voice prompts before replacing from the new directory.
    for old in customs.iter() {
        shared.remove_prompt(&old.voice_id);
    }
    customs.clear();
    for rec in loaded {
        if builtin_voices
            .iter()
            .any(|v| v.voice_id == rec.meta.voice_id)
        {
            continue;
        }
        if customs.len() >= MAX_CUSTOM_VOICES {
            break;
        }
        shared.set_prompt(
            &rec.meta.voice_id,
            VoxCpmVoicePrompt {
                origin: rec.meta.origin,
                prompt_text: String::new(),
                prompt_patches: rec.prompt_patches,
                cached_feat_embeds: None,
                encoder_normalized: false,
            },
        );
        customs.push(rec.meta);
    }
    customs.len()
}

fn has_ascii_word(lower: &str, word: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'')
        .any(|tok| tok == word)
}

fn has_ascii_phrase(lower: &str, w1: &str, w2: &str) -> bool {
    let mut prev: Option<&str> = None;
    for tok in lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'')
        .filter(|t| !t.is_empty())
    {
        if prev == Some(w1) && tok == w2 {
            return true;
        }
        prev = Some(tok);
    }
    false
}

/// Compute the effective speed multiplier used to tighten inter-sentence pauses.
///
/// - Only infers pause tightening from `control_prompt` on VoxCPM2 when `speech_rate` is near
///   native `1.0x` (`(speech_rate - 1.0).abs() < 0.05`) so explicit slow (`0.8x`) or fast
///   (`1.5x`) rates are never overridden.
/// - Skips inference when negation or slow cues (`不快`, `不要加快`, `别加快`, `慢`, `缓`,
///   `not`, `don't`, `never`, `no`, `without`, `slow`, etc.) appear, checks mild/brisk cues
///   (`slightly faster`, `语速偏快`, `轻快`, `brisk`) BEFORE strong fast cues (`语速很快`,
///   `语速极快`, `紧凑`, `fast`), and matches ASCII words/phrases cleanly.
pub(crate) fn effective_pause_scale_rate(
    speech_rate: f32,
    is_v2: bool,
    control_prompt: Option<&str>,
) -> f32 {
    if !speech_rate.is_finite() || !is_v2 || (speech_rate - 1.0).abs() >= 0.05 {
        return speech_rate;
    }
    let Some(ctrl) = control_prompt.map(str::trim).filter(|s| !s.is_empty()) else {
        return speech_rate;
    };
    let lower = ctrl.to_ascii_lowercase();

    // Reject negation or slow/gentle cues first so negated or slow prompts never tighten pauses.
    if ctrl.contains("不快")
        || ctrl.contains("不要快")
        || ctrl.contains("别快")
        || ctrl.contains("不要加快")
        || ctrl.contains("别加快")
        || ctrl.contains("别太快")
        || ctrl.contains("不太快")
        || ctrl.contains("不要太快")
        || ctrl.contains("不急")
        || ctrl.contains("慢")
        || ctrl.contains("缓")
        || ctrl.contains("舒缓")
        || ctrl.contains("轻柔")
        || ctrl.contains("柔和")
        || has_ascii_word(&lower, "not")
        || has_ascii_word(&lower, "don't")
        || has_ascii_word(&lower, "dont")
        || has_ascii_word(&lower, "never")
        || has_ascii_word(&lower, "no")
        || has_ascii_word(&lower, "without")
        || has_ascii_word(&lower, "slow")
        || has_ascii_word(&lower, "slower")
        || has_ascii_word(&lower, "slowly")
    {
        return speech_rate;
    }

    // Check mild/brisk cues BEFORE fast cues (so `"slightly faster"` -> 1.15, not 1.30).
    if ctrl.contains("语速偏快")
        || ctrl.contains("略快")
        || ctrl.contains("轻快")
        || ctrl.contains("稍快")
        || ctrl.contains("加快")
        || has_ascii_phrase(&lower, "slightly", "faster")
        || has_ascii_phrase(&lower, "slightly", "fast")
        || has_ascii_word(&lower, "brisk")
        || has_ascii_word(&lower, "faster")
        || has_ascii_word(&lower, "quick")
    {
        return 1.15;
    }

    // Strong fast-pace cues (~1.30x pause tightening).
    if ctrl.contains("语速很快")
        || ctrl.contains("语速极快")
        || ctrl.contains("紧凑")
        || ctrl.contains("飞快")
        || has_ascii_word(&lower, "fast_crisp")
        || has_ascii_phrase(&lower, "very", "fast")
        || has_ascii_word(&lower, "fast")
    {
        return 1.30;
    }

    speech_rate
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
    #[allow(clippy::too_many_arguments)]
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
                    c.as_deref().and_then(crate::style::sanitize_control_prompt)
                } else {
                    None
                },
                None,
            ),
            ProsodyControlIntent::FollowSettings { fallback_control } => (
                if self.load_stats.dims.is_v2 {
                    fallback_control
                        .as_deref()
                        .and_then(crate::style::sanitize_control_prompt)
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
        let builtin_voice_info = if !is_custom_voice {
            self.voices.iter().find(|v| v.voice_id == voice_id).cloned()
        } else {
            None
        };
        let (prompt_key, initial_prompt) = snapshot_voice_prompt(
            &self.voices,
            &self.custom_voices,
            &self.shared,
            &voice_id,
            anchor_mode,
            fallback_control.as_deref(),
        )?;
        let decoder_factory = self.decoder_factory.clone();
        let prepared = Arc::clone(&self.prepared);
        let npu_only = self.npu_only;
        let cache_dir = self.cache_dir.clone();
        let accel_cfg = self.accel_cfg.clone();
        let staged_backends = self.staged_backends.clone();
        let npu_reinit_attempts = Arc::clone(&self.npu_reinit_attempts);
        let htp_perf_hint = self.htp_perf_hint;
        let vocoder_precision = self.vocoder_precision;
        let shared = Arc::clone(&self.shared);
        let voices_dir = Arc::clone(&self.voices_dir);
        let builtin_anchor_lock = Arc::clone(&self.builtin_anchor_lock);
        let has_audio_encoder = self.has_audio_encoder;
        let profile = self.profile.clone();
        let status = self
            .thermal_status
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicU8::new(thermal as u8)));
        let cancel_worker = cancel.clone();

        // Full-NPU LM handles own a single stateful KV cache; enforce exclusive admission
        // synchronously before spawning workers so contending streams fail fast instead of
        // blocking behind a slow consumer.
        let max_concurrent = {
            let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
            let (_, _, health) = guard.borrow_owner();
            if guard.borrow_dependent().execution_profile().offloads_lm()
                && (!health.is_poisoned() || npu_only)
            {
                1
            } else {
                2
            }
        };
        let permit = WorkerPermit::acquire_with_cap(&status, max_concurrent)?;
        let (tx, rx) = mpsc::sync_channel::<StreamItem>(STREAM_CHANNEL_CAPACITY);
        let tx = StreamSender::new(tx);
        let budget = tx.budget();

        let observation = observation::Observation::default();
        let trace = observation.clone();
        let worker = std::thread::Builder::new()
            .name("voxcpm15-synth".into())
            .spawn(move || {
                let _permit = permit;
                if cancel_worker.is_cancelled() {
                    return;
                }
                let bind_start = Instant::now();
                let (resident, reused) = match recover_prepared_resident(
                    &prepared,
                    npu_only,
                    &cache_dir,
                    &accel_cfg,
                    staged_backends.as_deref(),
                    &npu_reinit_attempts,
                    &profile,
                    &shared,
                    vocoder_precision,
                ) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = send_item_cancellable(
                            &tx,
                            StreamItem::Error(e),
                            &cancel_worker,
                        );
                        return;
                    }
                };
                let bind_us = bind_start.elapsed().as_micros();
                let container = &resident.borrow_owner().0;
                let eng = resident.borrow_dependent();
                let exec_profile = eng.execution_profile();
                let htp_offloaded = exec_profile.offloads_loc_dit();
                let lm_offloaded = exec_profile.offloads_lm();
                let level = || ThermalLevel::from(status.load(Ordering::Acquire));
                let select_ar = |lvl: ThermalLevel| {
                    if lm_offloaded {
                        // Full-NPU mode: base_lm + res_lm + LocDiT + LocEnc all execute on HTP;
                        // CPU only runs tiny scalar glue (FSQ/fusion/stop_head) -> 1 Perf thread,
                        // 0 worker threads, 0 spin barriers!
                        1
                    } else if htp_offloaded {
                        // With LocDiT/LocEnc offloaded to HTP NPU, CPU only runs memory-bound LM
                        // layers; cap to the HAL bandwidth sweet spot (<=4 Perf cores) for cool
                        // sustained audiobook playback.
                        crate::runtime::thermal::select_ar_threads_for_batch(&profile, lvl, 2)
                    } else {
                        crate::runtime::thermal::select_thermal_threads(&profile, lvl).0
                    }
                };
                let ar_threads = select_ar(level());
                let mut ar_pool = ClusterThreadPool::for_role(
                    &profile,
                    ClusterRole::PerfSteady,
                    Some(ar_threads),
                );
                // Pin caller thread (worker 0) to its exclusive slot `mask[0]` symmetrically with
                // workers `1..N-1` on `mask[1..N-1]`, preventing EAS from colliding worker 0 onto
                // a spinning worker core or migrating it onto high-watt Prime cores.
                let _ = ar_pool.pin_caller_slot();

                let mut voc_pool = if htp_offloaded {
                    // Keep AudioVAE on the sustained Perf cluster as well (single dedicated Perf
                    // core when available -> 0 worker threads, 0 spin barriers, 0 Prime core heat).
                    let perf_mask = profile.cooperative_mask(true);
                    let voc_cores = if perf_mask.len() > ar_pool.core_ids().len() {
                        vec![perf_mask[ar_pool.core_ids().len()]]
                    } else {
                        perf_mask.into_iter().take(1).collect()
                    };
                    ClusterThreadPool::with_cores(ClusterRole::PerfSteady, voc_cores)
                } else {
                    let (_, voc_threads) =
                        crate::runtime::thermal::select_thermal_threads(&profile, level());
                    ClusterThreadPool::for_role(
                        &profile,
                        ClusterRole::VocoderAsync,
                        Some(voc_threads),
                    )
                };

                let chunk_budget = ChunkBudget::for_lm_max_seq(eng.external_lm_max_seq());
                let sentences = StageTimer::new(Stage::Frontend, "cpu")
                    .measure(|| split_with_ranges_budget(&text, chunk_budget));
                crate::diagnostics::log(|| {
                    format!(
                        "stage=vox sentences={} budget={chunk_budget:?} reused={reused} bind_us={bind_us}",
                        sentences.len()
                    )
                });
                if sentences.is_empty() {
                    let _ = send_item_cancellable(&tx, StreamItem::Done, &cancel_worker);
                    return;
                }

                let is_styled_voice_design = anchor_mode == VoiceAnchorMode::VoiceDesignPreview
                    && !is_custom_voice
                    && super::is_style_prompt_cache_key(&prompt_key);
                let anchor = enter(Phase::AnchorInit);
                let anchor_start = Instant::now();
                let setup_ms = started.elapsed().as_secs_f64() * 1000.;
                let _check = checking.then(observation::public_check);
                let _scope = trace.attach();
                trace.update(|s| {
                    s.catalog = eng.catalog;
                    s.speed = (speech_rate * 100.0).round() as u32;
                    s.scaler = (speech_rate - 1.0).abs() >= 1e-3;
                });
                let mut active_prompt = initial_prompt;
                if active_prompt.is_none() && !is_styled_voice_design {
                    let Some(ref b_voice) = builtin_voice_info else {
                        let _ = send_item_cancellable(
                            &tx,
                            StreamItem::Error(TtsError::UnknownVoice(voice_id)),
                            &cancel_worker,
                        );
                        return;
                    };
                    let anchor_perf_hint = if htp_offloaded && level() < ThermalLevel::Moderate {
                        htp_perf_hint
                    } else {
                        PerfHint::from_thermal(level())
                    };
                    // The anchor has its own AR loop. Never attribute its EOS, tensors,
                    // or patches to the caller, even if it fails before publication.
                    let cold = observation::Observation::default();
                    let nested = cold.attach();
                    let result = VoxCpm15Pipeline::ensure_builtin_prompt_locked(
                        b_voice,
                        container,
                        has_audio_encoder,
                        eng,
                        &ar_pool,
                        &shared,
                        &voices_dir,
                        &builtin_anchor_lock,
                        anchor_perf_hint,
                        Some(&status),
                        &cancel_worker,
                    );
                    drop(nested);
                    trace.update(|s| {
                        s.anchor_health = cold.update(|a| a.anchor_health);
                        s.anchor_ms = anchor_start.elapsed().as_secs_f64() * 1000.;
                        s.anchor_failed = result.is_err();
                        s.setup_ms = Some(setup_ms);
                        s.kind = AnchorOrigin::ColdGen as u8;
                    });
                    match result {
                        Ok(locked) => active_prompt = Some(locked),
                        Err(e) => {
                            let _ =
                                send_item_cancellable(&tx, StreamItem::Error(e), &cancel_worker);
                            return;
                        }
                    }
                }

                trace.update(|s| {
                    s.setup_ms = Some(setup_ms);
                    s.anchor_ms = anchor_start.elapsed().as_secs_f64() * 1000.;
                    if let Some((version, prompt)) = &mut active_prompt {
                        if let Some(health) = s.anchor_health {
                            shared.store_health(&prompt_key, *version, health);
                        } else {
                            s.anchor_health = shared.health(&prompt_key, *version);
                        }
                        s.anchor_patches = prompt.prompt_patches.len();
                        s.kind = prompt.origin as u8;
                        if checking { prompt.cached_feat_embeds = None; }
                    }
                });
                drop(anchor);
                if checking && !matches!(active_prompt.as_ref().map(|(_, p)| p.origin),
                    Some(AnchorOrigin::Bundled | AnchorOrigin::ColdGen)) {
                    let _ = send_item_cancellable(&tx, StreamItem::Error(TtsError::InvalidModel(
                        "public anchor unavailable".into())), &cancel_worker);
                    return;
                }
                let audit = if checking {
                    active_prompt.as_ref().map(|(version, prompt)| (*version, prompt.prompt_patches.clone()))
                } else { None };
                enum VocMsg {
                    SentenceStart { gain_db: f32 },
                    Patch(Vec<f32>),
                    SentenceBreak { pause_ms: u32, scale_rate: f32 },
                }

                let (patch_tx, patch_rx) =
                    mpsc::sync_channel::<VocMsg>(VOCODER_JOB_QUEUE_CAPACITY);
                let p_frames = eng.dims.patch_size;
                let native_sr = eng.dims.sample_rate;
                let failed = Arc::new(AtomicBool::new(false));
                let failed_voc = Arc::clone(&failed);
                let ar_done_flag = AtomicBool::new(false);

                let res = std::thread::scope(|s| {
                    let tx_voc = tx.clone();
                    let cancel_voc = cancel_worker.clone();
                    let audio_vae = &eng.audio_vae;
                    let factory = decoder_factory.as_ref();

                    let profile_ref = &profile;
                    let ar_done_ref = &ar_done_flag;
                    let voc_trace = &trace;
                    let anchor_cache = &shared;
                    let anchor_key = &prompt_key;
                    let voc_handle = s.spawn(move || -> Result<(), TtsError> {
                        let _ = voc_pool.pin_caller_slot();
                        let mut decoder = DecoderSession::new(
                            factory,
                            || Box::new(AudioVaeStage::new(audio_vae)),
                            audio_vae.hop_length,
                            Stage::AudioVae,
                        )?;
                        let mut resample = StageTimer::new(Stage::Resample, "cpu");
                        let mut sonic = StageTimer::new(Stage::Sonic, "cpu");
                        let mut send = StageTimer::new(Stage::PcmSend, "cpu");
                        let mut resampler =
                            StreamingResampler::new(native_sr, AUDIO_SAMPLE_RATE);
                        let mut trimmer = StreamingSilenceTrimmer::new(AUDIO_SAMPLE_RATE as usize);
                        let mut scaler = SonicStreamScaler::new(AUDIO_SAMPLE_RATE as usize);
                        let use_rate = (speech_rate - 1.0).abs() >= 1e-3;
                        let mut active_gain_db = 0.0f32;
                        let mut emitted_first = false;

                        let mut batch_buf: Vec<f32> = Vec::new();

                        let mut first_send = true;
                        let mut emit_24k = |samples_24k: &[f32], gain_db: f32| -> bool {
                            if samples_24k.is_empty() {
                                return true;
                            }
                            let mut bytes =
                                vec![0u8; samples_24k.len() * AUDIO_BYTES_PER_SAMPLE];
                            let n = f32_to_pcm16_le_with_gain_limit(samples_24k, gain_db, &mut bytes);
                            bytes.truncate(n);
                            if first_send {
                                first_send = false;
                                voc_trace.update(|s| s.first_emit_ms = Some(started.elapsed().as_secs_f64() * 1000.));
                            }
                            send.measure(|| {
                                send_item_cancellable(
                                    &tx_voc,
                                    StreamItem::PcmBytes(bytes),
                                    &cancel_voc,
                                )
                            })
                        };

                        let flush_tail =
                            |resampler: &mut StreamingResampler,
                             resample: &mut StageTimer,
                             trimmer: &mut StreamingSilenceTrimmer,
                             scaler: &mut SonicStreamScaler,
                             sonic: &mut StageTimer,
                             gain_db: f32,
                             emit_24k: &mut dyn FnMut(&[f32], f32) -> bool|
                             -> bool {
                                let tail_24k = resample.measure(|| resampler.push(&[], true));
                                let mut trimmed_tail = trimmer.push(&tail_24k);
                                trimmed_tail.extend_from_slice(&trimmer.flush());
                                let out_tail = if use_rate {
                                    let mut s = sonic.measure(|| scaler.push(&trimmed_tail, speech_rate));
                                    s.extend_from_slice(&sonic.measure(|| scaler.flush(speech_rate)));
                                    s
                                } else {
                                    trimmed_tail
                                };
                                emit_24k(&out_tail, gain_db)
                            };

                        while let Ok(msg) = patch_rx.recv() {
                            if cancel_voc.is_cancelled() || failed_voc.load(Ordering::Acquire) {
                                return Err(TtsError::Cancelled);
                            }
                            let mut break_pause: Option<(u32, f32)> = None;
                            let mut next_gain_db: Option<f32> = None;
                            match msg {
                                VocMsg::SentenceStart { gain_db } => {
                                    active_gain_db = gain_db;
                                    continue;
                                }
                                VocMsg::SentenceBreak {
                                    pause_ms,
                                    scale_rate,
                                } => {
                                    break_pause = Some((pause_ms, scale_rate));
                                }
                                VocMsg::Patch(patch) => {
                                    batch_buf.clear();
                                    batch_buf.extend_from_slice(&patch);
                                    let mut batched_patches = 1usize;
                                    if emitted_first {
                                        while batched_patches < 4 {
                                            match patch_rx.try_recv() {
                                                Ok(VocMsg::Patch(next_p)) => {
                                                    batch_buf.extend_from_slice(&next_p);
                                                    batched_patches += 1;
                                                }
                                                Ok(VocMsg::SentenceBreak {
                                                    pause_ms,
                                                    scale_rate,
                                                }) => {
                                                    break_pause = Some((pause_ms, scale_rate));
                                                    break;
                                                }
                                                Ok(VocMsg::SentenceStart { gain_db }) => {
                                                    next_gain_db = Some(gain_db);
                                                    break;
                                                }
                                                Err(_) => break,
                                            }
                                        }
                                    }
                                    if !htp_offloaded {
                                        crate::runtime::thermal::refresh_vocoder_pool(
                                            &mut voc_pool,
                                            profile_ref,
                                            level(),
                                            ar_done_ref.load(Ordering::Acquire),
                                            true,
                                            None,
                                        );
                                    }
                                    let phase = enter(Phase::RunVae);
                                    let begin = Instant::now();
                                    let decoded = decoder.decode(
                                        &batch_buf,
                                        batched_patches * p_frames,
                                        &voc_pool,
                                        &cancel_voc,
                                    );
                                    let ms = begin.elapsed().as_secs_f64() * 1000.;
                                    voc_trace.update(|s| s.vae += ms);
                                    drop(phase);
                                    let pcm_44k = decoded?;
                                    let pcm_24k = resample.measure(|| resampler.push(&pcm_44k, false));
                                    let trimmed_24k = trimmer.push(&pcm_24k);
                                    let out_24k = if use_rate {
                                        sonic.measure(|| scaler.push(&trimmed_24k, speech_rate))
                                    } else {
                                        trimmed_24k
                                    };
                                    if !emit_24k(&out_24k, active_gain_db) {
                                        return Err(TtsError::Cancelled);
                                    }
                                    emitted_first = true;
                                }
                            }
                            if let Some((pause_ms, scale_rate)) = break_pause {
                                let clamped_ms = (pause_ms as usize).min(1500);
                                let scaled_ms = scale_pause_ms(clamped_ms, scale_rate);
                                let pause_samples = (AUDIO_SAMPLE_RATE as usize * scaled_ms) / 1000;
                                let silence = vec![0u8; pause_samples * AUDIO_BYTES_PER_SAMPLE];
                                if !flush_tail(
                                    &mut resampler,
                                    &mut resample,
                                    &mut trimmer,
                                    &mut scaler,
                                    &mut sonic,
                                    active_gain_db,
                                    &mut emit_24k,
                                ) || (!silence.is_empty()
                                    && !send_item_cancellable(
                                        &tx_voc,
                                        StreamItem::PcmBytes(silence),
                                        &cancel_voc,
                                    ))
                                {
                                    return Err(TtsError::Cancelled);
                                }
                                decoder.reset();
                                resampler.reset();
                                trimmer.reset();
                                scaler.reset();
                                active_gain_db = 0.0;
                            }
                            if let Some(g) = next_gain_db {
                                active_gain_db = g;
                            }
                        }

                        let _ = flush_tail(
                            &mut resampler,
                            &mut resample,
                            &mut trimmer,
                            &mut scaler,
                            &mut sonic,
                            active_gain_db,
                            &mut emit_24k,
                        );
                        voc_trace.update(|s| s.total = Some(started.elapsed().as_secs_f64() * 1000.));
                        // Extra decode is confined to explicit public checks, after the last
                        // output. Never forward the anchor waveform to the PCM channel.
                        if let Some((version, patches)) = audit {
                            let _phase = enter(Phase::AnchorInit);
                            let begin = Instant::now();
                            let frames = patches.len() * p_frames;
                            let flat = patches.concat();
                            let health = audio_vae.decode_full(&voc_pool, &flat, frames, &cancel_voc)
                                .ok().map(|pcm| assess_anchor_waveform_health(&pcm).summary());
                            if let Some(summary) = health {
                                anchor_cache.store_health(anchor_key, version, summary);
                            }
                            voc_trace.update(|s| {
                                s.anchor_health = health;
                                s.audit_ms = begin.elapsed().as_secs_f64() * 1000.;
                            });
                        }
                        Ok(())
                    });

                    // Stream every sentence with persistent voice-locking prompt!
                    let mut ar_res: Result<(), TtsError> = Ok(());
                    let mut prev_pause_ms = INTER_SENTENCE_PAUSE_MS as u32;
                    let mut prev_pause_scale_rate = speech_rate;

                    for (s_idx, sentence_obj) in sentences.iter().enumerate() {
                        if cancel_worker.is_cancelled() {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
                        if s_idx > 0
                            && patch_tx
                                .send(VocMsg::SentenceBreak {
                                    pause_ms: prev_pause_ms,
                                    scale_rate: prev_pause_scale_rate,
                                })
                                .is_err()
                        {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
                        let sentence = &sentence_obj.spoken;
                        let raw_slice = text.get(sentence_obj.source.clone()).unwrap_or(sentence);
                        let threads = select_ar(level());
                        if ar_pool.num_threads() != threads {
                            ar_pool = ClusterThreadPool::for_role(
                                &profile,
                                ClusterRole::PerfSteady,
                                Some(threads),
                            );
                            let _ = ar_pool.pin_caller_slot();
                        }
                        if active_prompt.is_none() && !is_custom_voice {
                            active_prompt = shared.get_prompt_snapshot(&prompt_key);
                        }
                        let perf_hint = if htp_offloaded && level() < ThermalLevel::Moderate {
                            htp_perf_hint
                        } else {
                            PerfHint::from_thermal(level())
                        };
                        // Lazily pre-encode `LocEnc` embeddings once for disk-loaded `.bbvoice`
                        // anchors/characters so all subsequent sentences skip `LocEnc` and hit KV cache.
                        if let Some((prompt_version, ref mut pr)) = active_prompt {
                            if let Err(err) = ensure_prompt_embeds_cached(
                                &prompt_key,
                                prompt_version,
                                pr,
                                eng,
                                &ar_pool,
                                &shared,
                                perf_hint,
                                &cancel_worker,
                            ) {
                                ar_res = Err(err);
                                break;
                            }
                        }

                        // Resolve per-sentence prosody control:
                        // - Under `VoiceDesignPreview` with an active anchor (Sentence 2..N after
                        //   capture or warm preview hit): ALWAYS `None` (never double-apply the
                        //   already baked-in Voice Design prompt!).
                        // - Under `LockedVoice` with an active anchor: AutoProsody (if active) or
                        //   explicit fallback delivery modulation.
                        // - On cold start (VoiceDesignPreview Sentence 1): forward `clean_control`
                        //   to synthesize the persona from text.
                        let break_pause_ms = sentence_obj.break_after.default_pause_ms();
                        let (mut sent_control, sent_pause_ms, sent_gain_db, from_auto_prosody) =
                            if active_prompt.is_some() {
                                if is_styled_voice_design {
                                    (
                                        select_sentence_control_for_mode(
                                            anchor_mode,
                                            is_custom_voice,
                                            true,
                                            fallback_control.as_deref(),
                                        ),
                                        break_pause_ms,
                                        0.0,
                                        false,
                                    )
                                } else if let Some(resolver) = active_prosody.as_ref() {
                                    let req = ProsodyRequest {
                                        raw_text: raw_slice,
                                        spoken_text: sentence,
                                        stream_id,
                                        sentence_index: s_idx,
                                        thermal: level(),
                                        cancel: &cancel_worker,
                                        timeout_ms: 450,
                                    };
                                    if let Some(dec) = resolver.resolve(&req) {
                                        let effective_pause = match sentence_obj.break_after {
                                            crate::text_frontend::BreakKind::Clause => {
                                                dec.pause_after_ms.min(break_pause_ms)
                                            }
                                            crate::text_frontend::BreakKind::Paragraph => {
                                                dec.pause_after_ms.max(break_pause_ms)
                                            }
                                            crate::text_frontend::BreakKind::End => 0,
                                            _ => dec.pause_after_ms,
                                        };
                                        (
                                            dec.control_prompt
                                                .as_deref()
                                                .and_then(crate::style::sanitize_control_prompt),
                                            effective_pause,
                                            dec.gain_db,
                                            true,
                                        )
                                    } else {
                                        (
                                            fallback_control.clone(),
                                            break_pause_ms,
                                            0.0,
                                            false,
                                        )
                                    }
                                } else {
                                    (
                                        fallback_control.clone(),
                                        break_pause_ms,
                                        0.0,
                                        false,
                                    )
                                }
                            } else {
                                (
                                    select_sentence_control_for_mode(
                                        anchor_mode,
                                        is_custom_voice,
                                        false,
                                        fallback_control.as_deref(),
                                    ),
                                    break_pause_ms,
                                    0.0,
                                    false,
                                )
                            };

                        // Drop optional auto-prosody control tag when adding it would leave fewer
                        // than 64 HTP decode slots (never altering OFF or ManualOverride paths).
                        if from_auto_prosody && lm_offloaded {
                            let htp_max_seq = eng.external_lm_max_seq().unwrap_or(256);
                            const MIN_HTP_DECODE_HEADROOM: usize = 64;
                            if let Some(ref ctrl) = sent_control {
                                let ref_patches = active_prompt
                                    .as_ref()
                                    .map_or(0, |(_, p)| p.prompt_patches.len());
                                let exact_prefill = eng.exact_controlled_prefill_len(
                                    ref_patches,
                                    sentence,
                                    ctrl,
                                );
                                if exact_prefill + MIN_HTP_DECODE_HEADROOM > htp_max_seq {
                                    sent_control = None;
                                }
                            }
                        }
                        trace.update(|s| s.style |= sent_control.is_some());
                        prev_pause_ms = sent_pause_ms;
                        prev_pause_scale_rate = effective_pause_scale_rate(
                            speech_rate,
                            eng.dims.is_v2,
                            sent_control.as_deref(),
                        );

                        // Intra-paragraph 1-sentence async lookahead while Full-NPU HTP synthesizes
                        // sentence `i`. Only prefetch when BOTH LocDiT and LM run on HTP so
                        // hybrid/CPU-fallback devices never contend with System 1 CPU threads.
                        if htp_offloaded && lm_offloaded {
                            if let (Some(resolver), Some(next_sent)) =
                                (active_prosody.as_ref(), sentences.get(s_idx + 1))
                            {
                                let next_raw = text
                                    .get(next_sent.source.clone())
                                    .unwrap_or(&next_sent.spoken);
                                let next_req = ProsodyRequest {
                                    raw_text: next_raw,
                                    spoken_text: &next_sent.spoken,
                                    stream_id,
                                    sentence_index: s_idx + 1,
                                    thermal: level(),
                                    cancel: &cancel_worker,
                                    timeout_ms: 450,
                                };
                                resolver.prefetch(&next_req);
                            }
                        }

                        if sent_gain_db.abs() >= 1e-3
                            && patch_tx
                                .send(VocMsg::SentenceStart {
                                    gain_db: sent_gain_db,
                                })
                                .is_err()
                        {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
                        let cfg = VoxCpmGenerateConfig {
                            text: sentence.clone(),
                            retry_badcase: false, // Streaming mode yields immediately
                            seed: 42u64.wrapping_add(s_idx as u64),
                            prompt: active_prompt.as_ref().map(|(_, p)| p.clone()),
                            perf_hint,
                            style_control: sent_control,
                            ..Default::default()
                        };
                        let capture_style_design_prompt =
                            active_prompt.is_none() && is_styled_voice_design && !is_custom_voice;
                        let max_lock_patches = if eng.dims.is_v2 {
                            super::VOXCPM2_REF_PREFIX_MAX_PATCHES
                        } else if lm_offloaded {
                            36
                        } else {
                            80
                        };
                        let mut captured_patches: Vec<Vec<f32>> = Vec::new();
                        let mut emitted_patches = 0usize;
                        let step_res = eng.generate_latents_with_thermal(
                            &ar_pool,
                            &cfg,
                            &cancel_worker,
                            Some(&status),
                            |_idx, patch| {
                                if s_idx == 0 && emitted_patches == 0 {
                                    trace.update(|s| s.first_patch_ms = Some(started.elapsed().as_secs_f64() * 1000.));
                                }
                                emitted_patches += 1;
                                if capture_style_design_prompt
                                    && captured_patches.len() < max_lock_patches
                                {
                                    captured_patches.push(patch.to_vec());
                                }
                                if patch_tx.send(VocMsg::Patch(patch.to_vec())).is_err() {
                                    return Err(TtsError::Cancelled);
                                }
                                Ok(())
                            },
                        );
                        match step_res {
                            Ok((_latents, stopped, _tok_n, _pre_ms, _ar_ms)) => {
                                // Text-only Voice Design preview cold start locks in memory on the
                                // first healthy finished sentence without polluting the neutral
                                // built-in voice anchor on disk. Subsequent sentences will pass
                                // `style_control = None` to avoid double-application buzz.
                                if capture_style_design_prompt
                                    && stopped
                                    && emitted_patches <= 80
                                    && is_valid_preview_capture_latents(
                                        &captured_patches,
                                        max_lock_patches,
                                    )
                                {
                                    match refine_preview_captured_patches(
                                        captured_patches,
                                        container,
                                        has_audio_encoder,
                                        eng,
                                        &ar_pool,
                                        &cancel_worker,
                                    ) {
                                        Ok(Some((ref_patches, encoder_normalized))) => {
                                            let preencode_perf_hint = if htp_offloaded
                                                && level() < ThermalLevel::Moderate
                                            {
                                                htp_perf_hint
                                            } else {
                                                PerfHint::from_thermal(level())
                                            };
                                            let cached_embeds = match eng.preencode_prompt_patches(
                                                &ar_pool,
                                                &ref_patches,
                                                preencode_perf_hint,
                                                &cancel_worker,
                                            ) {
                                                Ok(embeds) => Some(embeds),
                                                Err(err) => {
                                                    ar_res = Err(err);
                                                    break;
                                                }
                                            };
                                            let vp = VoxCpmVoicePrompt {
                                                origin: AnchorOrigin::Designed,
                                                prompt_text: if eng.dims.is_v2 {
                                                    String::new()
                                                } else {
                                                    sentence.clone()
                                                },
                                                prompt_patches: ref_patches,
                                                cached_feat_embeds: cached_embeds,
                                                encoder_normalized,
                                            };
                                            if let Some(published) =
                                                shared.publish_prompt(&prompt_key, vp)
                                            {
                                                active_prompt = Some(published);
                                            }
                                        }
                                        Ok(None) => {}
                                        Err(err) => {
                                            ar_res = Err(err);
                                            break;
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                ar_res = Err(e);
                                break;
                            }
                        }
                    }
                    if ar_res.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    drop(ar_pool);
                    ar_done_ref.store(true, Ordering::Release);
                    drop(patch_tx);

                    let voc_res = voc_handle.join().unwrap_or_else(|_| {
                        Err(TtsError::Internal("AudioVAE thread panicked".into()))
                    });
                    match (ar_res, voc_res) {
                        (Err(TtsError::Cancelled), Err(err)) => Err(err),
                        (ar, voc) => ar.and(voc),
                    }
                });

                match res {
                    Ok(()) => {
                        let _ = send_item_cancellable(&tx, StreamItem::Done, &cancel_worker);
                    }
                    Err(e) => {
                        let _ = send_item_cancellable(&tx, StreamItem::Error(e), &cancel_worker);
                    }
                }
            })
            .map_err(|e| TtsError::Internal(format!("spawn voxcpm15 worker failed: {e}")))?;

        Ok(Box::new(
            WorkerPcmStream::new(rx, cancel, worker).with_budget(budget).observed(observation),
        ))
    }
}

impl VoicePipeline for VoxCpm15Pipeline {
    fn public_self_check(&self, thermal: ThermalLevel) -> Result<Box<dyn PcmStream>, TtsError> {
        if !self.load_stats.dims.is_v2 {
            return Err(TtsError::InvalidModel("self-check requires VoxCPM2".into()));
        }
        self.synthesize_stream_inner(
            SynthesisRequest {
                text: "清晨的阳光照进窗台，小鸟在树上轻轻歌唱。".into(),
                voice_id: "voxcpm_default".into(),
                speech_rate: 1.0,
            },
            ProsodyControlIntent::ManualOverride(None),
            None,
            VoiceAnchorMode::PublicCheck,
            CancelToken::new(),
            thermal,
        )
    }

    fn pipeline_name(&self) -> &'static str {
        if self.load_stats.dims.is_v2 {
            "voxcpm2-48khz-kleidiai"
        } else {
            "voxcpm-1.5-44khz-kleidiai"
        }
    }

    fn list_voices(&self) -> Vec<VoiceInfo> {
        let mut out = self.voices.clone();
        let customs = self.custom_voices.read().unwrap_or_else(|e| e.into_inner());
        for meta in customs.iter() {
            out.push(VoiceInfo {
                voice_id: meta.voice_id.clone(),
                display_name: meta.display_name.clone(),
                language_tag: meta.language_tag.clone(),
                preview_text: meta.preview_text.clone(),
            });
        }
        out
    }

    fn supports_style_control(&self) -> bool {
        self.load_stats.dims.is_v2
    }

    fn supports_voice_cloning(&self) -> bool {
        self.has_audio_encoder
    }

    fn set_voices_dir(&self, dir: &Path) -> Result<(), TtsError> {
        let _guard = self
            .custom_voice_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _anchor_guard = self.builtin_anchor_lock.lock_blocking();
        std::fs::create_dir_all(dir)
            .map_err(|e| TtsError::Internal(format!("create voices dir failed: {e}")))?;
        *self.voices_dir.write().unwrap_or_else(|e| e.into_inner()) = Some(dir.to_path_buf());

        let arch_tag = if self.load_stats.dims.is_v2 {
            VOICE_ARCH_VOXCPM2
        } else {
            VOICE_ARCH_VOXCPM15
        };
        load_builtin_anchors_into_cache(
            dir,
            &self.voices,
            &self.shared,
            arch_tag,
            self.load_stats.dims.patch_size,
            self.load_stats.dims.feat_dim,
            self.load_stats.dims.is_v2,
        );

        if !self.load_stats.dims.is_v2 {
            return Ok(());
        }
        load_custom_voices_into_cache(
            dir,
            &self.voices,
            &self.shared,
            &self.custom_voices,
            self.load_stats.dims.patch_size,
            self.load_stats.dims.feat_dim,
        );
        Ok(())
    }

    fn list_custom_voices(&self) -> Vec<StoredVoiceMeta> {
        self.custom_voices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn create_voice_from_pcm(
        &self,
        display_name: &str,
        pcm_i16: &[i16],
        sample_rate: u32,
        language_tag: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<StoredVoiceMeta, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if !self.has_audio_encoder {
            return Err(TtsError::InvalidModel(
                "active VoxCPM model does not bundle AudioVAE encoder weights".into(),
            ));
        }
        let clean_name = sanitize_voice_display_name(display_name)
            .ok_or_else(|| TtsError::InvalidArgument("display_name must not be empty".into()))?;

        // Fail fast before heavy encoding if store is already at capacity.
        if self
            .custom_voices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .len()
            >= MAX_CUSTOM_VOICES
        {
            return Err(TtsError::InvalidArgument(format!(
                "maximum custom voices ({MAX_CUSTOM_VOICES}) reached; delete one before creating another"
            )));
        }

        let dims = &self.load_stats.dims;
        let patch_samples = dims.patch_size * dims.encoder_hop_length;
        let (clean_pcm, ref_stats) = preprocess_reference_pcm16(
            pcm_i16,
            sample_rate,
            dims.encode_sample_rate,
            patch_samples,
            super::VOXCPM2_REF_PREFIX_MAX_PATCHES,
        )?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        // Lazily bind AudioVAE V2 Encoder against the already-mmap'd `.qtts` container, encode on
        // Perf cores, and drop immediately afterward (0 residual RSS during steady-state playback).
        let container = {
            let cur = self.prepared.read().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&cur.borrow_owner().0)
        };
        let t_enc = Instant::now();
        let encoder = AudioVaeEncoder::load(&container, dims)?;
        let ar_threads = self
            .profile
            .cooperative_mask(true)
            .len()
            .clamp(1, 4);
        let pool = ClusterThreadPool::for_role(&self.profile, ClusterRole::PerfSteady, Some(ar_threads));
        let mut patches = encoder.encode_patches(&pool, &clean_pcm, dims.patch_size, cancel)?;
        drop(pool);
        drop(encoder);
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
        if patches.len() < crate::ref_audio::MIN_REF_PATCHES {
            return Err(TtsError::InvalidArgument(
                "encoded reference audio produced too few acoustic patches".into(),
            ));
        }
        crate::voice_store::canonicalize_patches_f16(&mut patches);
        crate::diagnostics::log(|| {
            format!(
                "stage=voice_enroll patches={} in={:.2}s trimmed={:.2}s out={:.2}s gain={:.2} enc_ms={:.1}",
                patches.len(),
                ref_stats.input_secs,
                ref_stats.trimmed_secs,
                ref_stats.output_secs,
                ref_stats.gain_applied,
                enc_ms,
            )
        });

        let lang = language_tag
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 16 && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
            .unwrap_or("zh-CN")
            .to_owned();
        let preview_text = default_preview_text_for_lang(&lang);

        let _guard = self
            .custom_voice_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let mut customs = self
            .custom_voices
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if customs.len() >= MAX_CUSTOM_VOICES {
            return Err(TtsError::InvalidArgument(format!(
                "maximum custom voices ({MAX_CUSTOM_VOICES}) reached"
            )));
        }
        let voices_dir_guard = self.voices_dir.read().unwrap_or_else(|e| e.into_inner());
        // Generate & deduplicate voice_id under custom_voice_lock so backward clock jumps
        // across restarts can never collide with an existing custom voice in RAM or on disk.
        let mut voice_id = generate_custom_voice_id();
        while customs.iter().any(|v| v.voice_id == voice_id)
            || self.voices.iter().any(|v| v.voice_id == voice_id)
            || voices_dir_guard
                .as_ref()
                .is_some_and(|dir| dir.join(format!("{voice_id}.bbvoice")).exists())
        {
            voice_id = generate_custom_voice_id();
        }
        let meta = StoredVoiceMeta {
            origin: AnchorOrigin::Cloned,
            voice_id: voice_id.clone(),
            display_name: clean_name,
            language_tag: lang,
            preview_text,
            created_at_ms: now_epoch_ms(),
        };
        let record = StoredVoiceRecord {
            meta: meta.clone(),
            arch_tag: VOICE_ARCH_VOXCPM2,
            patch_size: dims.patch_size,
            feat_dim: dims.feat_dim,
            prompt_patches: patches.clone(),
        };
        if let Some(dir) = voices_dir_guard.as_ref() {
            save_bbvoice_atomic(dir, &record)?;
        }
        drop(voices_dir_guard);
        self.shared.set_prompt(
            &voice_id,
            VoxCpmVoicePrompt {
                origin: AnchorOrigin::Cloned,
                prompt_text: String::new(),
                prompt_patches: patches,
                cached_feat_embeds: None,
                encoder_normalized: true,
            },
        );
        customs.push(meta.clone());
        Ok(meta)
    }

    fn create_voice_from_style(
        &self,
        display_name: &str,
        control_prompt: &str,
        language_tag: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<StoredVoiceMeta, TtsError> {
        let dims = &self.load_stats.dims;
        create_voice_from_style_impl(
            dims.is_v2,
            dims.patch_size,
            dims.feat_dim,
            &self.voices,
            &self.shared,
            &self.voices_dir,
            &self.custom_voices,
            &self.custom_voice_lock,
            display_name,
            control_prompt,
            language_tag,
            cancel,
            |cached_patches, cancel| {
                normalize_cached_style_patches(
                    cached_patches,
                    &self.prepared,
                    &self.profile,
                    self.has_audio_encoder,
                    cancel,
                )
            },
            |base_voice, clean_control, cancel| {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                let status = self
                    .thermal_status
                    .clone()
                    .unwrap_or_else(|| Arc::new(AtomicU8::new(ThermalLevel::None as u8)));
                let style_key =
                    super::prompt_cache_key(&base_voice.voice_id, false, Some(clean_control));
                let pd = self.load_stats.dims.patch_size * self.load_stats.dims.feat_dim;

                // Acquire a worker permit with a bounded cancellable retry loop so tapping Save
                // immediately after stopping Preview on Full-NPU (`max_concurrent == 1`) or
                // Moderate-thermal devices waits cleanly for the preview worker to unwind, and
                // re-checks the WYSIWYG cache in case the stopping preview just published it.
                let permit_deadline = Instant::now()
                    + std::time::Duration::from_millis(STYLE_ANCHOR_PERMIT_WAIT_MS);
                let _permit = match acquire_style_anchor_permit_or_cached(
                    &self.shared,
                    &style_key,
                    pd,
                    cancel,
                    permit_deadline,
                    std::time::Duration::from_millis(STYLE_ANCHOR_PERMIT_POLL_MS),
                    || {
                        let max_concurrent = {
                            let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
                            let (_, _, health) = guard.borrow_owner();
                            if guard.borrow_dependent().execution_profile().offloads_lm()
                                && (!health.is_poisoned() || self.npu_only)
                            {
                                1
                            } else {
                                2
                            }
                        };
                        WorkerPermit::acquire_with_cap(&status, max_concurrent)
                    },
                    |patches, cancel| {
                        normalize_cached_style_patches(
                            patches,
                            &self.prepared,
                            &self.profile,
                            self.has_audio_encoder,
                            cancel,
                        )
                    },
                )? {
                    PermitOrCachedStyle::Cached((normalized, norm_flag)) => {
                        return Ok((normalized, None, norm_flag));
                    }
                    PermitOrCachedStyle::Permit(permit) => permit,
                };
                let (resident, _reused) = recover_prepared_resident(
                    &self.prepared,
                    self.npu_only,
                    &self.cache_dir,
                    &self.accel_cfg,
                    self.staged_backends.as_deref(),
                    &self.npu_reinit_attempts,
                    &self.profile,
                    &self.shared,
                    self.vocoder_precision,
                )?;
                let container = &resident.borrow_owner().0;
                let eng = resident.borrow_dependent();
                let exec_profile = eng.execution_profile();
                let htp_offloaded = exec_profile.offloads_loc_dit();
                let lm_offloaded = exec_profile.offloads_lm();
                let lvl = ThermalLevel::from(status.load(Ordering::Acquire));
                let ar_threads = if lm_offloaded {
                    1
                } else if htp_offloaded {
                    crate::runtime::thermal::select_ar_threads_for_batch(&self.profile, lvl, 2)
                } else {
                    crate::runtime::thermal::select_thermal_threads(&self.profile, lvl).0
                };
                let ar_pool = ClusterThreadPool::for_role(
                    &self.profile,
                    ClusterRole::PerfSteady,
                    Some(ar_threads),
                );
                let perf_hint = if htp_offloaded && lvl < ThermalLevel::Moderate {
                    self.htp_perf_hint
                } else {
                    PerfHint::from_thermal(lvl)
                };
                let ref_text = canonical_anchor_text(base_voice);
                let (ref_patches, _stopped, encoder_normalized) =
                    synthesize_and_normalize_cold_anchor(
                        &ref_text,
                        Some(clean_control),
                        CANONICAL_BUILTIN_ANCHOR_SEED,
                        super::VOXCPM2_REF_PREFIX_MAX_PATCHES,
                        container,
                        self.has_audio_encoder,
                        eng,
                        &ar_pool,
                        perf_hint,
                        Some(&status),
                        cancel,
                    )?;
                let embeds =
                    eng.preencode_prompt_patches(&ar_pool, &ref_patches, perf_hint, cancel)?;
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                Ok((ref_patches, Some(embeds), encoder_normalized))
            },
        )
    }

    fn delete_custom_voice(&self, voice_id: &str) -> Result<bool, TtsError> {
        if !is_valid_custom_voice_id(voice_id) {
            return Err(TtsError::InvalidArgument(format!(
                "cannot delete non-custom voice_id: {voice_id}"
            )));
        }
        let _guard = self
            .custom_voice_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut customs = self
            .custom_voices
            .write()
            .unwrap_or_else(|e| e.into_inner());
        // Delete on disk BEFORE mutating in-memory state so I/O failures never cause memory/disk divergence.
        let removed_disk = if let Some(dir) = self
            .voices_dir
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            delete_bbvoice(dir, voice_id)?
        } else {
            false
        };
        let before = customs.len();
        customs.retain(|v| v.voice_id != voice_id);
        let removed_mem = customs.len() != before;
        self.shared.remove_prompt(voice_id);
        Ok(removed_mem || removed_disk)
    }

    fn rename_custom_voice(
        &self,
        voice_id: &str,
        display_name: &str,
    ) -> Result<StoredVoiceMeta, TtsError> {
        if !is_valid_custom_voice_id(voice_id) {
            return Err(TtsError::InvalidArgument(format!(
                "cannot rename non-custom voice_id: {voice_id}"
            )));
        }
        let clean_name = sanitize_voice_display_name(display_name)
            .ok_or_else(|| TtsError::InvalidArgument("display_name must not be empty".into()))?;
        let _guard = self
            .custom_voice_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut customs = self
            .custom_voices
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let Some(entry) = customs.iter_mut().find(|v| v.voice_id == voice_id) else {
            return Err(TtsError::UnknownVoice(voice_id.to_owned()));
        };
        let mut updated_meta = entry.clone();
        updated_meta.display_name = clean_name;

        if let Some(dir) = self
            .voices_dir
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            let path = dir.join(format!("{voice_id}.bbvoice"));
            let bytes = crate::voice_store::read_bbvoice_bounded(&path)?;
            let mut rec = decode_bbvoice(&bytes)?;
            rec.meta.display_name = updated_meta.display_name.clone();
            save_bbvoice_atomic(dir, &rec)?;
        }
        *entry = updated_meta.clone();
        Ok(updated_meta)
    }

    fn is_htp_active(&self) -> bool {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        if guard.borrow_owner().2.is_poisoned() {
            return false;
        }
        guard
            .borrow_dependent()
            .execution_profile()
            .offloads_loc_dit()
    }

    fn supports_batch4(&self) -> bool {
        if !self.load_stats.dims.is_v2 {
            return false;
        }
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        if guard.borrow_owner().2.is_poisoned() {
            return false;
        }
        let eng = guard.borrow_dependent();
        eng.has_loc_dit_b4() && !eng.execution_profile().offloads_lm()
    }

    fn stream_chunk_budget(&self) -> ChunkBudget {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        if guard.borrow_owner().2.is_poisoned() {
            return ChunkBudget::Standard;
        }
        ChunkBudget::for_lm_max_seq(guard.borrow_dependent().external_lm_max_seq())
    }

    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_with_control(req, None, cancel, thermal)
    }

    fn synthesize_stream_with_control(
        &self,
        req: SynthesisRequest,
        control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_with_intent(
            req,
            ProsodyControlIntent::ManualOverride(control_prompt),
            None,
            cancel,
            thermal,
        )
    }

    fn synthesize_stream_with_intent(
        &self,
        req: SynthesisRequest,
        intent: ProsodyControlIntent,
        prosody: Option<Arc<dyn ProsodyResolver>>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_inner(
            req,
            intent,
            prosody,
            VoiceAnchorMode::LockedVoice,
            cancel,
            thermal,
        )
    }

    fn synthesize_voice_design_preview(
        &self,
        req: SynthesisRequest,
        control_prompt: String,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        let clean_ctrl = if self.load_stats.dims.is_v2 {
            crate::style::sanitize_control_prompt(&control_prompt)
        } else {
            None
        };
        let is_custom = is_valid_custom_voice_id(&req.voice_id);
        let anchor_mode = if clean_ctrl.is_some() && !is_custom {
            VoiceAnchorMode::VoiceDesignPreview
        } else {
            VoiceAnchorMode::LockedVoice
        };
        self.synthesize_stream_inner(
            req,
            ProsodyControlIntent::ManualOverride(clean_ctrl),
            None,
            anchor_mode,
            cancel,
            thermal,
        )
    }

    fn synthesize_batch_stream(
        &self,
        sentences: Vec<String>,
        voice_id: String,
        speech_rate: f32,
        control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn crate::BatchPcmStream>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if !self.supports_batch4() {
            return Err(TtsError::InvalidArgument(
                "Hybrid B=4 not active on current VoxCPM2 profile".into(),
            ));
        }
        if !speech_rate.is_finite() {
            return Err(TtsError::InvalidArgument(
                "speech_rate must be finite".into(),
            ));
        }
        let speech_rate = speech_rate.clamp(0.5, 2.5);
        let style_control = control_prompt
            .as_deref()
            .and_then(crate::style::sanitize_control_prompt);
        let is_custom_voice = is_valid_custom_voice_id(&voice_id);
        let builtin_voice_info = if !is_custom_voice {
            self.voices.iter().find(|voice| voice.voice_id == voice_id).cloned()
        } else {
            None
        };
        let (prompt_key, initial_prompt) = snapshot_voice_prompt(
            &self.voices,
            &self.custom_voices,
            &self.shared,
            &voice_id,
            VoiceAnchorMode::LockedVoice,
            None,
        )?;
        let prepared = Arc::clone(&self.prepared);
        let shared = Arc::clone(&self.shared);
        let voices_dir = Arc::clone(&self.voices_dir);
        let builtin_anchor_lock = Arc::clone(&self.builtin_anchor_lock);
        let has_audio_encoder = self.has_audio_encoder;
        let profile = self.profile.clone();
        let decoder_factory = self.decoder_factory.clone();
        let htp_perf_hint = self.htp_perf_hint;
        let status = self
            .thermal_status
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicU8::new(thermal as u8)));
        let permit = WorkerPermit::acquire_with_cap(&status, 1)?;
        let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(16);
        let cancel_worker = cancel.clone();

        let worker = std::thread::Builder::new()
            .name("voxcpm15-batch4".into())
            .spawn(move || {
                let _permit = permit;
                if cancel_worker.is_cancelled() {
                    let _ = send_batch_cancellable(
                        &tx,
                        BatchStreamItem::Error(TtsError::Cancelled),
                        &cancel_worker,
                    );
                    return;
                }
                if sentences.is_empty() {
                    let _ = send_batch_cancellable(&tx, BatchStreamItem::Done, &cancel_worker);
                    return;
                }

                // Preprocess & bound every input item through the shared text frontend so:
                // 1) empty/punctuation-only items emit 0 patches (never gibberish);
                // 2) oversized items are split into KV-safe segments mapped back to their caller index.
                let batch_plan = plan_batch_segments(&sentences);
                if batch_plan.segments.is_empty() {
                    for sentence_idx in 0..sentences.len() {
                        if !send_batch_cancellable(
                            &tx,
                            BatchStreamItem::Pcm {
                                sentence_idx: sentence_idx as u32,
                                bytes: Vec::new(),
                                sentence_done: true,
                            },
                            &cancel_worker,
                        ) {
                            return;
                        }
                    }
                    let _ = send_batch_cancellable(&tx, BatchStreamItem::Done, &cancel_worker);
                    return;
                }

                let resident = Arc::clone(&prepared.read().unwrap_or_else(|e| e.into_inner()));
                let container = &resident.borrow_owner().0;
                let eng = resident.borrow_dependent();
                let level = || ThermalLevel::from(status.load(Ordering::Acquire));

                let ar_threads =
                    crate::runtime::thermal::select_ar_threads_for_batch(&profile, level(), 4);
                let ar_pool =
                    ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(ar_threads));
                let _ = ar_pool.pin_caller_slot();

                let perf_mask = profile.cooperative_mask(true);
                let voc_cores = if perf_mask.len() > ar_pool.core_ids().len() {
                    vec![perf_mask[ar_pool.core_ids().len()]]
                } else {
                    perf_mask.into_iter().take(1).collect()
                };
                let voc_pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, voc_cores);

                let lock_perf_hint = if level() < ThermalLevel::Moderate {
                    htp_perf_hint
                } else {
                    PerfHint::from_thermal(level())
                };
                let mut active_prompt_snap = initial_prompt;
                if active_prompt_snap.is_none() && !is_custom_voice {
                    active_prompt_snap = shared.get_prompt_snapshot(&prompt_key);
                }
                let active_prompt: Option<VoxCpmVoicePrompt> = match active_prompt_snap {
                    Some((prompt_version, mut pr)) => {
                        if let Err(e) = ensure_prompt_embeds_cached(
                            &prompt_key,
                            prompt_version,
                            &mut pr,
                            eng,
                            &ar_pool,
                            &shared,
                            lock_perf_hint,
                            &cancel_worker,
                        ) {
                            let _ = send_batch_cancellable(
                                &tx,
                                BatchStreamItem::Error(e),
                                &cancel_worker,
                            );
                            return;
                        }
                        Some(pr)
                    }
                    None if !is_custom_voice => {
                        let Some(ref b_voice) = builtin_voice_info else {
                            let _ = send_batch_cancellable(
                                &tx,
                                BatchStreamItem::Error(TtsError::UnknownVoice(voice_id)),
                                &cancel_worker,
                            );
                            return;
                        };
                        match VoxCpm15Pipeline::ensure_builtin_prompt_locked(
                            b_voice,
                            container,
                            has_audio_encoder,
                            eng,
                            &ar_pool,
                            &shared,
                            &voices_dir,
                            &builtin_anchor_lock,
                            lock_perf_hint,
                            Some(&status),
                            &cancel_worker,
                        ) {
                            Ok((_, pr)) => Some(pr),
                            Err(e) => {
                                let _ = send_batch_cancellable(
                                    &tx,
                                    BatchStreamItem::Error(e),
                                    &cancel_worker,
                                );
                                return;
                            }
                        }
                    }
                    None => None,
                };

                let perf_hint = if level() < ThermalLevel::Moderate {
                    htp_perf_hint
                } else {
                    PerfHint::from_thermal(level())
                };
                let cfg = VoxCpmGenerateConfig {
                    retry_badcase: false,
                    seed: 42,
                    prompt: active_prompt,
                    perf_hint,
                    style_control,
                    ..Default::default()
                };

                let (patch_tx, patch_rx) =
                    mpsc::sync_channel::<super::BatchPatchEvent>(VOCODER_JOB_QUEUE_CAPACITY * 2);
                let p_frames = eng.dims.patch_size;
                let native_sr = eng.dims.sample_rate;
                let failed = Arc::new(AtomicBool::new(false));
                let failed_voc = Arc::clone(&failed);

                let res = std::thread::scope(|s| {
                    let tx_voc = tx.clone();
                    let cancel_voc = cancel_worker.clone();
                    let audio_vae = &eng.audio_vae;
                    let factory = decoder_factory.as_ref();

                    let voc_handle = s.spawn(move || -> Result<(), TtsError> {
                        let _ = voc_pool.pin_caller_slot();
                        let mut decoder = DecoderSession::new(
                            factory,
                            || Box::new(AudioVaeStage::new(audio_vae)),
                            audio_vae.hop_length,
                            Stage::AudioVae,
                        )?;
                        let mut resampler =
                            StreamingResampler::new(native_sr, AUDIO_SAMPLE_RATE);
                        let mut trimmer = StreamingSilenceTrimmer::new(AUDIO_SAMPLE_RATE as usize);
                        let mut scaler = SonicStreamScaler::new(AUDIO_SAMPLE_RATE as usize);
                        let use_rate = (speech_rate - 1.0).abs() >= 1e-3;
                        let mut batch_buf: Vec<f32> = Vec::new();
                        let mut emitted_any = false;

                        let emit_bytes = |sentence_idx: usize,
                                          samples_24k: &[f32],
                                          sentence_done: bool|
                         -> bool {
                            if samples_24k.is_empty() && !sentence_done {
                                return true;
                            }
                            let mut bytes =
                                vec![0u8; samples_24k.len() * AUDIO_BYTES_PER_SAMPLE];
                            if !samples_24k.is_empty() {
                                let n = f32_to_pcm16_le_with_gain_limit(samples_24k, 0.0, &mut bytes);
                                bytes.truncate(n);
                            }
                            send_batch_cancellable(
                                &tx_voc,
                                BatchStreamItem::Pcm {
                                    sentence_idx: sentence_idx as u32,
                                    bytes,
                                    sentence_done,
                                },
                                &cancel_voc,
                            )
                        };

                        let flush_segment = |sentence_idx: usize,
                                             sentence_done: bool,
                                             decoder: &mut DecoderSession<'_, [f32]>,
                                             resampler: &mut StreamingResampler,
                                             trimmer: &mut StreamingSilenceTrimmer,
                                             scaler: &mut SonicStreamScaler|
                         -> Result<(), TtsError> {
                            let tail_24k = resampler.push(&[], true);
                            let mut trimmed_tail = trimmer.push(&tail_24k);
                            trimmed_tail.extend_from_slice(&trimmer.flush());
                            let out_tail = if use_rate {
                                let mut s = scaler.push(&trimmed_tail, speech_rate);
                                s.extend_from_slice(&scaler.flush(speech_rate));
                                s
                            } else {
                                trimmed_tail
                            };
                            if !emit_bytes(sentence_idx, &out_tail, sentence_done) {
                                return Err(TtsError::Cancelled);
                            }
                            decoder.reset();
                            resampler.reset();
                            trimmer.reset();
                            scaler.reset();
                            Ok(())
                        };

                        // Clean 1-slot peek loop guarantees decoder/resampler/trimmer/scaler are
                        // ALWAYS reset across every segment/sentence boundary.
                        let mut peeked: Option<super::BatchPatchEvent> = None;
                        loop {
                            let ev = match peeked.take() {
                                Some(ev) => ev,
                                None => match patch_rx.recv() {
                                    Ok(ev) => ev,
                                    Err(_) => break,
                                },
                            };
                            if cancel_voc.is_cancelled() || failed_voc.load(Ordering::Acquire) {
                                return Err(TtsError::Cancelled);
                            }
                            match ev {
                                super::BatchPatchEvent::SegmentBreak { sentence_idx } => {
                                    flush_segment(
                                        sentence_idx,
                                        false,
                                        &mut decoder,
                                        &mut resampler,
                                        &mut trimmer,
                                        &mut scaler,
                                    )?;
                                }
                                super::BatchPatchEvent::SentenceEnd { sentence_idx } => {
                                    flush_segment(
                                        sentence_idx,
                                        true,
                                        &mut decoder,
                                        &mut resampler,
                                        &mut trimmer,
                                        &mut scaler,
                                    )?;
                                }
                                super::BatchPatchEvent::Patch {
                                    sentence_idx,
                                    patch,
                                } => {
                                    batch_buf.clear();
                                    batch_buf.extend_from_slice(&patch);
                                    let mut batched_patches = 1usize;

                                    if emitted_any {
                                        while batched_patches < 4 {
                                            match patch_rx.try_recv() {
                                                Ok(super::BatchPatchEvent::Patch {
                                                    sentence_idx: next_idx,
                                                    patch: next_p,
                                                }) if next_idx == sentence_idx => {
                                                    batch_buf.extend_from_slice(&next_p);
                                                    batched_patches += 1;
                                                }
                                                Ok(other) => {
                                                    peeked = Some(other);
                                                    break;
                                                }
                                                Err(_) => break,
                                            }
                                        }
                                    }

                                    let pcm_native = decoder.decode(
                                        &batch_buf,
                                        batched_patches * p_frames,
                                        &voc_pool,
                                        &cancel_voc,
                                    )?;
                                    let pcm_24k = resampler.push(&pcm_native, false);
                                    let trimmed_24k = trimmer.push(&pcm_24k);
                                    let out_24k = if use_rate {
                                        scaler.push(&trimmed_24k, speech_rate)
                                    } else {
                                        trimmed_24k
                                    };
                                    if !emit_bytes(sentence_idx, &out_24k, false) {
                                        return Err(TtsError::Cancelled);
                                    }
                                    emitted_any = true;
                                }
                            }
                        }
                        Ok(())
                    });

                    let seg_texts: Vec<String> =
                        batch_plan.segments.iter().map(|seg| seg.text.clone()).collect();
                    let mut next_owner_to_emit = 0usize;
                    let total_owners = sentences.len();

                    let ar_res = eng
                        .generate_latents_sentences_batch_with_thermal(
                            &ar_pool,
                            &seg_texts,
                            4,
                            &cfg,
                            &cancel_worker,
                            Some(&status),
                            |ev| match ev {
                                super::BatchPatchEvent::Patch {
                                    sentence_idx: seg_idx,
                                    patch,
                                } => {
                                    let owner = batch_plan.segments[seg_idx].owner_idx;
                                    while next_owner_to_emit < owner {
                                        patch_tx
                                            .send(super::BatchPatchEvent::SentenceEnd {
                                                sentence_idx: next_owner_to_emit,
                                            })
                                            .map_err(|_| TtsError::Cancelled)?;
                                        next_owner_to_emit += 1;
                                    }
                                    patch_tx
                                        .send(super::BatchPatchEvent::Patch {
                                            sentence_idx: owner,
                                            patch,
                                        })
                                        .map_err(|_| TtsError::Cancelled)
                                }
                                super::BatchPatchEvent::SentenceEnd {
                                    sentence_idx: seg_idx,
                                } => {
                                    let seg = &batch_plan.segments[seg_idx];
                                    let owner = seg.owner_idx;
                                    while next_owner_to_emit < owner {
                                        patch_tx
                                            .send(super::BatchPatchEvent::SentenceEnd {
                                                sentence_idx: next_owner_to_emit,
                                            })
                                            .map_err(|_| TtsError::Cancelled)?;
                                        next_owner_to_emit += 1;
                                    }
                                    if seg.is_last_for_owner {
                                        next_owner_to_emit = owner + 1;
                                        patch_tx
                                            .send(super::BatchPatchEvent::SentenceEnd {
                                                sentence_idx: owner,
                                            })
                                            .map_err(|_| TtsError::Cancelled)
                                    } else {
                                        patch_tx
                                            .send(super::BatchPatchEvent::SegmentBreak {
                                                sentence_idx: owner,
                                            })
                                            .map_err(|_| TtsError::Cancelled)
                                    }
                                }
                                super::BatchPatchEvent::SegmentBreak { .. } => Ok(()),
                            },
                        )
                        .and_then(|_| {
                            while next_owner_to_emit < total_owners {
                                patch_tx
                                    .send(super::BatchPatchEvent::SentenceEnd {
                                        sentence_idx: next_owner_to_emit,
                                    })
                                    .map_err(|_| TtsError::Cancelled)?;
                                next_owner_to_emit += 1;
                            }
                            Ok(())
                        });
                    if ar_res.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    drop(ar_pool);
                    drop(patch_tx);

                    let voc_res = voc_handle.join().unwrap_or_else(|_| {
                        Err(TtsError::Internal("AudioVAE B=4 thread panicked".into()))
                    });
                    match (ar_res, voc_res) {
                        (Err(TtsError::Cancelled), Err(err)) => Err(err),
                        (ar, voc) => ar.and(voc),
                    }
                });

                match res {
                    Ok(()) => {
                        let _ = send_batch_cancellable(&tx, BatchStreamItem::Done, &cancel_worker);
                    }
                    Err(e) => {
                        let _ =
                            send_batch_cancellable(&tx, BatchStreamItem::Error(e), &cancel_worker);
                    }
                }
            })
            .map_err(|e| TtsError::Internal(format!("spawn voxcpm15-batch4 failed: {e}")))?;

        Ok(Box::new(BatchChannelStream::new(rx, cancel, worker)))
    }
}

const MAX_BATCH_SEGMENT_CHARS: usize = 96;

struct PlannedBatchSegment {
    owner_idx: usize,
    text: String,
    is_last_for_owner: bool,
}

struct PlannedBatch {
    segments: Vec<PlannedBatchSegment>,
}

/// Preprocess caller batch sentences through `split_sentences` and cap each segment to
/// `MAX_BATCH_SEGMENT_CHARS` so empty/punctuation-only items emit 0 patches and oversized items
/// never overflow the B=4 KV cache.
fn plan_batch_segments(sentences: &[String]) -> PlannedBatch {
    let mut segments = Vec::new();
    for (owner_idx, raw) in sentences.iter().enumerate() {
        let mut owner_parts: Vec<String> = Vec::new();
        for piece in crate::text_frontend::split_sentences(raw) {
            let trimmed = piece.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.chars().count() <= MAX_BATCH_SEGMENT_CHARS {
                owner_parts.push(trimmed.to_owned());
            } else {
                // Hard char-boundary split for abnormally long unpunctuated runs.
                let mut start_byte = 0usize;
                let mut count = 0usize;
                for (byte_idx, _) in trimmed.char_indices() {
                    if count == MAX_BATCH_SEGMENT_CHARS {
                        let chunk = trimmed[start_byte..byte_idx].trim();
                        if !chunk.is_empty() {
                            owner_parts.push(chunk.to_owned());
                        }
                        start_byte = byte_idx;
                        count = 0;
                    }
                    count += 1;
                }
                let tail = trimmed[start_byte..].trim();
                if !tail.is_empty() {
                    owner_parts.push(tail.to_owned());
                }
            }
        }
        let n = owner_parts.len();
        for (i, text) in owner_parts.into_iter().enumerate() {
            segments.push(PlannedBatchSegment {
                owner_idx,
                text,
                is_last_for_owner: i + 1 == n,
            });
        }
    }
    PlannedBatch { segments }
}

/// Replay exactly the same owner-local cuts for optional reader-side alignment.
pub(crate) fn batch_alignment_segments(raw: &str) -> Vec<String> {
    plan_batch_segments(&[raw.to_owned()])
        .segments
        .into_iter()
        .map(|segment| segment.text)
        .collect()
}

pub(crate) enum BatchStreamItem {
    Pcm {
        sentence_idx: u32,
        bytes: Vec<u8>,
        sentence_done: bool,
    },
    Done,
    Error(TtsError),
}

fn send_batch_cancellable(
    tx: &mpsc::SyncSender<BatchStreamItem>,
    mut item: BatchStreamItem,
    cancel: &CancelToken,
) -> bool {
    loop {
        if cancel.is_cancelled() && !matches!(item, BatchStreamItem::Error(_)) {
            return false;
        }
        match tx.try_send(item) {
            Ok(()) => return true,
            Err(mpsc::TrySendError::Full(back)) => {
                if cancel.is_cancelled() {
                    return false;
                }
                item = back;
                std::thread::sleep(std::time::Duration::from_millis(8));
            }
            Err(mpsc::TrySendError::Disconnected(_)) => return false,
        }
    }
}

pub(crate) struct BatchChannelStream {
    rx: Option<mpsc::Receiver<BatchStreamItem>>,
    cancel: CancelToken,
    worker: Option<std::thread::JoinHandle<()>>,
    pending: Option<(u32, Vec<u8>, usize, bool)>,
    finished: bool,
}

impl BatchChannelStream {
    pub(crate) fn new(
        rx: mpsc::Receiver<BatchStreamItem>,
        cancel: CancelToken,
        worker: std::thread::JoinHandle<()>,
    ) -> Self {
        Self {
            rx: Some(rx),
            cancel,
            worker: Some(worker),
            pending: None,
            finished: false,
        }
    }
}

impl Drop for BatchChannelStream {
    fn drop(&mut self) {
        self.cancel.cancel();
        // Drop receiver first so a worker blocked on channel send wakes immediately on disconnect.
        drop(self.rx.take());
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl crate::BatchPcmStream for BatchChannelStream {
    fn read_pcm_into(
        &mut self,
        out_buf: &mut [u8],
    ) -> Result<Option<crate::BatchChunkMeta>, TtsError> {
        if self.finished {
            return Ok(None);
        }
        if out_buf.len() < AUDIO_BYTES_PER_SAMPLE {
            return Err(TtsError::InvalidArgument(
                "output buffer smaller than one PCM16 sample".into(),
            ));
        }

        loop {
            if self.cancel.is_cancelled() {
                self.finished = true;
                self.pending = None;
                return Err(TtsError::Cancelled);
            }

            if let Some((sentence_idx, bytes, offset, item_done)) = self.pending.take() {
                let remaining = bytes.len().saturating_sub(offset);
                let max_even = out_buf.len() & !1;
                let take = remaining.min(max_even) & !1;
                if take > 0 {
                    out_buf[..take].copy_from_slice(&bytes[offset..offset + take]);
                }
                let next_offset = offset + take;
                let fully_drained = next_offset >= bytes.len();
                if !fully_drained {
                    self.pending = Some((sentence_idx, bytes, next_offset, item_done));
                }
                return Ok(Some(crate::BatchChunkMeta {
                    bytes_written: take as u32,
                    sentence_index: sentence_idx,
                    sentence_done: item_done && fully_drained,
                    is_final: false,
                }));
            }

            let Some(rx) = self.rx.as_ref() else {
                self.finished = true;
                return Err(TtsError::Internal(
                    "batch stream receiver already closed".into(),
                ));
            };

            match rx.recv_timeout(std::time::Duration::from_millis(20)) {
                Ok(BatchStreamItem::Pcm {
                    sentence_idx,
                    bytes,
                    sentence_done,
                }) => {
                    self.pending = Some((sentence_idx, bytes, 0, sentence_done));
                }
                Ok(BatchStreamItem::Done) => {
                    self.finished = true;
                    return Ok(Some(crate::BatchChunkMeta {
                        bytes_written: 0,
                        sentence_index: 0,
                        sentence_done: false,
                        is_final: true,
                    }));
                }
                Ok(BatchStreamItem::Error(e)) => {
                    self.finished = true;
                    return Err(e);
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.finished = true;
                    if self.cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    return Err(TtsError::Internal(
                        "batch worker exited unexpectedly".into(),
                    ));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BatchPcmStream;

    #[test]
    fn batch_channel_stream_propagates_cancel_error_and_panic() {
        // 1. External CancelToken -> MUST return Err(TtsError::Cancelled), never Ok(is_final=true).
        {
            let cancel = CancelToken::new();
            let (_tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
            let worker = std::thread::spawn(|| {});
            let mut stream = BatchChannelStream::new(rx, cancel.clone(), worker);
            cancel.cancel();
            let mut buf = [0u8; 64];
            assert_eq!(stream.read_pcm_into(&mut buf), Err(TtsError::Cancelled));
        }

        // 2. Worker sending BatchStreamItem::Error(Cancelled) -> MUST return Err(Cancelled).
        {
            let cancel = CancelToken::new();
            let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
            let worker = std::thread::spawn(move || {
                let _ = tx.send(BatchStreamItem::Error(TtsError::Cancelled));
            });
            let mut stream = BatchChannelStream::new(rx, cancel, worker);
            let mut buf = [0u8; 64];
            assert_eq!(stream.read_pcm_into(&mut buf), Err(TtsError::Cancelled));
        }

        // 3. Worker error -> propagates Err(Internal).
        {
            let cancel = CancelToken::new();
            let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
            let worker = std::thread::spawn(move || {
                let _ = tx.send(BatchStreamItem::Error(TtsError::Internal(
                    "decoder failed".into(),
                )));
            });
            let mut stream = BatchChannelStream::new(rx, cancel, worker);
            let mut buf = [0u8; 64];
            assert!(matches!(
                stream.read_pcm_into(&mut buf),
                Err(TtsError::Internal(msg)) if msg.contains("decoder failed")
            ));
        }

        // 4. Unexpected worker panic/disconnect without Done -> MUST return Err(Internal), never Ok(is_final=true).
        {
            let cancel = CancelToken::new();
            let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
            let worker = std::thread::spawn(move || {
                let _tx = tx;
                panic!("simulated batch worker panic");
            });
            let mut stream = BatchChannelStream::new(rx, cancel, worker);
            let mut buf = [0u8; 64];
            assert!(matches!(
                stream.read_pcm_into(&mut buf),
                Err(TtsError::Internal(msg)) if msg.contains("exited unexpectedly")
            ));
        }

        // 5. Drop unblocks a worker stuck on a full SyncSender without deadlocking.
        {
            let cancel = CancelToken::new();
            let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(1);
            tx.send(BatchStreamItem::Pcm {
                sentence_idx: 0,
                bytes: vec![1, 2, 3, 4],
                sentence_done: false,
            })
            .unwrap();
            let worker = std::thread::spawn(move || {
                // Blocks until receiver is dropped in BatchChannelStream::drop!
                let _ = tx.send(BatchStreamItem::Pcm {
                    sentence_idx: 0,
                    bytes: vec![5, 6, 7, 8],
                    sentence_done: true,
                });
            });
            let stream = BatchChannelStream::new(rx, cancel, worker);
            drop(stream);
        }
    }

    #[test]
    fn empty_prompt_tokens_guard_catches_audio_start_only_tokens() {
        // encode_tts_prompt("") still appends VOXCPM15_AUDIO_START_TOKEN (101) with text_len=0.
        assert!(super::super::is_empty_prompt_tokens(&[101], 0));
        assert!(super::super::is_empty_prompt_tokens(&[], 0));
        assert!(!super::super::is_empty_prompt_tokens(&[42, 101], 1));
    }

    #[test]
    fn plan_batch_segments_skips_empty_punctuation_and_splits_oversized() {
        let oversized = "甲".repeat(250);
        let inputs = vec![
            "你好世界。".to_string(),
            "...".to_string(),
            "！？   ".to_string(),
            "".to_string(),
            oversized,
            "再见。".to_string(),
        ];
        let plan = plan_batch_segments(&inputs);

        // Indices 1, 2, 3 (punctuation/empty) must produce ZERO segments (no gibberish).
        assert!(plan.segments.iter().all(|s| !matches!(s.owner_idx, 1..=3)));
        assert_eq!(plan.segments[0].owner_idx, 0);
        assert!(plan.segments[0].is_last_for_owner);

        // Oversized index 4 must be split into multiple bounded segments, with only the last marked final.
        let owner4: Vec<&PlannedBatchSegment> =
            plan.segments.iter().filter(|s| s.owner_idx == 4).collect();
        assert!(owner4.len() >= 3);
        assert!(owner4
            .iter()
            .all(|s| s.text.chars().count() <= MAX_BATCH_SEGMENT_CHARS));
        for (i, seg) in owner4.iter().enumerate() {
            assert_eq!(seg.is_last_for_owner, i + 1 == owner4.len());
        }

        let last = plan.segments.last().unwrap();
        assert_eq!(last.owner_idx, 5);
        assert!(last.is_last_for_owner);
    }

    fn tiny_shared_cache() -> VoxCpmSharedCache {
        let json = r#"{
            "added_tokens": [{"id": 0, "content": "<unk>", "special": true}],
            "model": {"type": "BPE", "unk_token": "<unk>", "vocab": {"<unk>": 0, "a": 1}, "merges": []}
        }"#;
        let tok = VoxCpmTokenizer::from_json_bytes(json.as_bytes()).expect("parse tiny tokenizer");
        VoxCpmSharedCache::with_tokenizer(tok)
    }

    #[test]
    fn custom_voice_snapshot_rejects_missing_prompt_and_disallows_ghost_publish() {
        let shared = tiny_shared_cache();
        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "Default".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
        }];
        let custom_id = "custom_0123456789abcdef";
        assert!(is_valid_custom_voice_id(custom_id));
        let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
            origin: Default::default(),
            voice_id: custom_id.into(),
            display_name: "Test Custom".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
            created_at_ms: 1,
        }]);

        // 1. Built-in voice on cold start is allowed with None prompt and may publish cold-start lock.
        let (builtin_key, builtin_snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            VoiceAnchorMode::LockedVoice,
            None,
        )
        .expect("built-in voice should resolve");
        assert_eq!(builtin_key, "voxcpm_default");
        assert!(builtin_snap.is_none());
        let candidate = VoxCpmVoicePrompt {
            origin: Default::default(),
            prompt_text: String::new(),
            prompt_patches: vec![vec![0.25f32; 8]],
            cached_feat_embeds: None,
            encoder_normalized: false,
        };
        assert!(shared
            .publish_prompt("voxcpm_default", candidate.clone())
            .is_some());
        assert!(shared.get_prompt("voxcpm_default").is_some());

        // 2. Custom voice listed in metadata but missing its enrolled prompt MUST fail with UnknownVoice
        //    rather than synthesizing a random speaker!
        let missing_err = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            custom_id,
            VoiceAnchorMode::LockedVoice,
            None,
        )
        .expect_err("custom voice without prompt must fail");
        assert!(matches!(missing_err, TtsError::UnknownVoice(ref id) if id == custom_id));

        // 3. Cold-start publish_prompt MUST refuse custom voice IDs (both direct and style-scoped)
        //    so concurrent deletion cannot resurrect an orphaned ghost prompt.
        assert!(shared.publish_prompt(custom_id, candidate.clone()).is_none());
        let forged_style_key = format!("{custom_id}{STYLE_PROMPT_KEY_SEP}fast");
        assert!(shared
            .publish_prompt(&forged_style_key, candidate.clone())
            .is_none());
        assert!(shared.get_prompt(custom_id).is_none());
        assert!(shared.get_prompt(&forged_style_key).is_none());

        // 4. Enrolled custom voice snapshots its prompt synchronously; deleting it afterwards
        //    keeps the in-flight snapshot intact and never leaks a ghost prompt back into cache.
        shared.set_prompt(custom_id, candidate.clone());
        let (custom_key, custom_opt) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            custom_id,
            VoiceAnchorMode::LockedVoice,
            Some("语速很快"),
        )
        .expect("enrolled custom voice should snapshot");
        assert_eq!(custom_key, custom_id);
        let (custom_ver, custom_snap) = custom_opt.expect("custom voice prompt must be Some");
        assert_eq!(custom_snap.prompt_patches, candidate.prompt_patches);

        // Simulate concurrent delete_custom_voice:
        custom_voices.write().unwrap().clear();
        shared.remove_prompt(custom_id);
        // Any subsequent request fails with UnknownVoice, and update/publish cannot resurrect it.
        assert!(matches!(
            snapshot_voice_prompt(
                &builtin,
                &custom_voices,
                &shared,
                custom_id,
                VoiceAnchorMode::LockedVoice,
                None,
            ),
            Err(TtsError::UnknownVoice(_))
        ));
        assert!(!shared.set_prompt_embeds_if_present(custom_id, custom_ver, vec![1.0; 4]));
        assert!(shared.publish_prompt(custom_id, candidate).is_none());
        assert!(shared.get_prompt(custom_id).is_none());
    }

    #[test]
    fn replacing_same_id_custom_voice_rejects_stale_prompt_embeds() {
        let shared = tiny_shared_cache();
        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "Default".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
        }];
        let custom_id = "custom_abcdef0123456789";
        let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
            origin: Default::default(),
            voice_id: custom_id.into(),
            display_name: "Voice A".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
            created_at_ms: 1,
        }]);

        let prompt_v1 = VoxCpmVoicePrompt {
            origin: Default::default(),
            prompt_text: String::new(),
            prompt_patches: vec![vec![0.1f32; 8]],
            cached_feat_embeds: None,
            encoder_normalized: false,
        };
        shared.set_prompt(custom_id, prompt_v1.clone());
        let (_, snap_opt1) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            custom_id,
            VoiceAnchorMode::LockedVoice,
            None,
        )
        .expect("v1 should snapshot");
        let (ver1, snap1) = snap_opt1.expect("v1 prompt present");
        assert_eq!(snap1.prompt_patches, prompt_v1.prompt_patches);

        // Simulate reloading another voice directory containing a different voice under the same ID.
        let prompt_v2 = VoxCpmVoicePrompt {
            origin: Default::default(),
            prompt_text: String::new(),
            prompt_patches: vec![vec![0.9f32; 8]],
            cached_feat_embeds: None,
            encoder_normalized: false,
        };
        shared.set_prompt(custom_id, prompt_v2.clone());

        // Stale in-flight embeddings from v1 MUST be rejected and MUST NOT poison v2!
        assert!(!shared.set_prompt_embeds_if_present(custom_id, ver1, vec![1.0f32; 4]));
        let after_stale = shared
            .get_prompt(custom_id)
            .expect("v2 prompt must still be present");
        assert_eq!(after_stale.prompt_patches, prompt_v2.prompt_patches);
        assert!(after_stale.cached_feat_embeds.is_none());

        // Fresh embeddings matching v2's version MUST be accepted.
        let (_, snap_opt2) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            custom_id,
            VoiceAnchorMode::LockedVoice,
            None,
        )
        .expect("v2 should snapshot");
        let (ver2, snap2) = snap_opt2.expect("v2 prompt present");
        assert!(ver2 > ver1);
        shared.store_health(custom_id, ver1, (-90., 128, false));
        assert_eq!(shared.health(custom_id, ver2), None);
        shared.store_health(custom_id, ver2, (-19., 0, true));
        assert_eq!(shared.health(custom_id, ver2), Some((-19., 0, true)));
        assert_eq!(snap2.prompt_patches, prompt_v2.prompt_patches);
        assert!(shared.set_prompt_embeds_if_present(custom_id, ver2, vec![2.0f32; 4]));
        let after_fresh = shared
            .get_prompt(custom_id)
            .expect("v2 prompt must still be present");
        assert_eq!(after_fresh.cached_feat_embeds, Some(vec![2.0f32; 4]));
    }

    #[test]
    fn cold_start_voice_design_encodes_control_without_inflating_target_text_len() {
        let json = r#"{
            "added_tokens": [{"id": 0, "content": "<unk>", "special": true}],
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {
                    "<unk>": 0,
                    "▁": 2,
                    "(": 3,
                    ")": 4,
                    "甜": 5,
                    "美": 6,
                    "你": 7,
                    "好": 8,
                    "▁(": 9,
                    "▁你": 10
                },
                "merges": ["▁ (", "▁ 你"]
            }
        }"#;
        let tok = VoxCpmTokenizer::from_json_bytes(json.as_bytes()).expect("parse tokenizer");

        let control_tokens = tok.encode_control_tag("甜美");
        assert!(!control_tokens.is_empty());
        let (after_tokens, after_text_len) = tok.encode_tts_prompt_after_control("你好");
        assert_eq!(after_text_len, 2);
        assert_eq!(
            after_tokens.last().copied(),
            Some(super::super::VOXCPM15_AUDIO_START_TOKEN)
        );

        // VoxCPM2 cold start injects `[control_tokens..., target_tokens...]` while keeping
        // `target_text_len` equal to the spoken text length only.
        let (v2_tokens, v2_text_len) =
            super::super::encode_cold_start_prompt_tokens(&tok, true, "你好", Some("甜美"));
        assert_eq!(v2_text_len, after_text_len);
        assert_eq!(v2_tokens.len(), control_tokens.len() + after_tokens.len());
        assert_eq!(&v2_tokens[..control_tokens.len()], &control_tokens[..]);
        assert_eq!(&v2_tokens[control_tokens.len()..], &after_tokens[..]);

        // VoxCPM 1.5 MUST ignore style_control and match plain `encode_tts_prompt`.
        let plain = tok.encode_tts_prompt("你好");
        let v15 = super::super::encode_cold_start_prompt_tokens(&tok, false, "你好", Some("甜美"));
        assert_eq!(v15, plain);

        // Empty sentence with non-empty style_control still yields `target_text_len == 0`
        // so `is_empty_prompt_tokens` rejects it cleanly.
        let (empty_tokens, empty_len) =
            super::super::encode_cold_start_prompt_tokens(&tok, true, "", Some("甜美"));
        assert_eq!(empty_len, 0);
        assert!(super::super::is_empty_prompt_tokens(&empty_tokens, empty_len));

        // Punctuation-only control sanitizes to empty and falls back to plain prompt.
        let blank_ctrl =
            super::super::encode_cold_start_prompt_tokens(&tok, true, "你好", Some(" () "));
        assert_eq!(blank_ctrl, plain);
    }

    #[test]
    fn style_prompt_cache_keys_isolate_text_only_roles_and_evict_bounded() {
        let shared = tiny_shared_cache();
        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "Default".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
        }];
        let custom_id = "custom_0011223344556677";
        let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
            origin: Default::default(),
            voice_id: custom_id.into(),
            display_name: "Cloned".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
            created_at_ms: 1,
        }]);

        let make_prompt = |val: f32| VoxCpmVoicePrompt {
            origin: Default::default(),
            prompt_text: String::new(),
            prompt_patches: vec![vec![val; 8]],
            cached_feat_embeds: None,
            encoder_normalized: false,
        };

        // Enroll custom voice and publish base neutral voice anchor.
        shared.set_prompt(custom_id, make_prompt(9.0));
        shared
            .publish_prompt("voxcpm_default", make_prompt(0.5))
            .expect("base voice publish");

        // Under normal LockedVoice mode, built-in presets with non-empty control prompts MUST
        // keep `"voxcpm_default"` and reuse the locked base anchor (never drawing a random speaker).
        for preset in [
            "语速偏快，自然流畅",
            "语速很快，紧凑利落",
            "沉稳克制，语调低沉舒缓",
            "温柔舒缓，娓娓道来",
        ] {
            let (locked_key, locked_snap) = snapshot_voice_prompt(
                &builtin,
                &custom_voices,
                &shared,
                "voxcpm_default",
                VoiceAnchorMode::LockedVoice,
                Some(preset),
            )
            .unwrap();
            assert_eq!(locked_key, "voxcpm_default");
            assert_eq!(
                locked_snap.expect("must hit locked base anchor").1.prompt_patches[0][0],
                0.5
            );
        }

        // Under explicit VoiceDesignPreview mode, two distinct text-only Voice Design styles get
        // distinct keys and never collide with each other or pollute `"voxcpm_default"`.
        let (girl_key, girl_snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            VoiceAnchorMode::VoiceDesignPreview,
            Some("年轻甜美少女，嗓音清脆软萌"),
        )
        .unwrap();
        let (uncle_key, uncle_snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            VoiceAnchorMode::VoiceDesignPreview,
            Some("沉稳中年男声，低沉磁性"),
        )
        .unwrap();
        assert_ne!(girl_key, "voxcpm_default");
        assert_ne!(uncle_key, "voxcpm_default");
        assert_ne!(girl_key, uncle_key);
        assert!(girl_snap.is_none());
        assert!(uncle_snap.is_none());

        shared
            .publish_prompt(&girl_key, make_prompt(1.0))
            .expect("publish girl");
        shared
            .publish_prompt(&uncle_key, make_prompt(2.0))
            .expect("publish uncle");

        assert_eq!(
            shared.get_prompt("voxcpm_default").unwrap().prompt_patches[0][0],
            0.5
        );
        assert_eq!(
            shared.get_prompt(&girl_key).unwrap().prompt_patches[0][0],
            1.0
        );
        assert_eq!(
            shared.get_prompt(&uncle_key).unwrap().prompt_patches[0][0],
            2.0
        );

        // Custom voice ignores explicit style_control for cache key derivation.
        assert_eq!(
            prompt_cache_key(custom_id, true, Some("年轻甜美少女")),
            custom_id
        );

        // Publish more than MAX_STYLE_PROMPT_CACHE_ENTRIES dynamic style keys; oldest style keys
        // are evicted, while newest stay and base + custom prompts are NEVER evicted.
        let mut keys = vec![girl_key.clone(), uncle_key.clone()];
        let extra = MAX_STYLE_PROMPT_CACHE_ENTRIES + 3;
        for i in 0..extra {
            let k = prompt_cache_key("voxcpm_default", false, Some(&format!("风格样本{i}")));
            shared
                .publish_prompt(&k, make_prompt(100.0 + i as f32))
                .expect("publish dynamic style");
            keys.push(k);
        }

        // Total inserted = 2 + (16 + 3) = 21 -> oldest 5 style keys must be evicted.
        let evicted = keys.len() - MAX_STYLE_PROMPT_CACHE_ENTRIES;
        for k in &keys[..evicted] {
            assert!(
                shared.get_prompt(k).is_none(),
                "expected oldest style key {k} to be evicted"
            );
        }
        for k in &keys[evicted..] {
            assert!(
                shared.get_prompt(k).is_some(),
                "expected recent style key {k} to remain cached"
            );
        }
        // Base built-in voice and custom voice MUST still be intact!
        assert_eq!(
            shared.get_prompt("voxcpm_default").unwrap().prompt_patches[0][0],
            0.5
        );
        assert_eq!(
            shared.get_prompt(custom_id).unwrap().prompt_patches[0][0],
            9.0
        );
    }

    #[test]
    fn prefill_bounds_guard_htp_and_cpu_max_seq_without_control_cap_inflation() {
        let cfg = VoxCpmGenerateConfig {
            min_len: 2,
            max_len: 2000,
            retry_badcase_ratio_threshold: 8.5,
            ..Default::default()
        };

        // Short spoken sentence (target_text_len=4) with 24 control tokens (prefill_len=29):
        // cap is computed strictly from target_text_len=4 => (4 * 8.5 + 10) = 44, NOT 29 * 8.5 + 10.
        let max_len_no_ctrl =
            super::super::compute_prefill_effective_max_len(5, 4, &cfg, 2048, Some(256)).unwrap();
        let max_len_with_ctrl =
            super::super::compute_prefill_effective_max_len(29, 4, &cfg, 2048, Some(256)).unwrap();
        assert_eq!(max_len_no_ctrl, 44);
        assert_eq!(max_len_with_ctrl, 44);

        // HTP static KV boundary: `prefill_len + 1 < max_seq` (254 + 1 < 256 OK; 255 + 1 >= 256 Err).
        let edge_ok =
            super::super::compute_prefill_effective_max_len(254, 4, &cfg, 2048, Some(256)).unwrap();
        assert_eq!(edge_ok, 2);
        let edge_err =
            super::super::compute_prefill_effective_max_len(255, 4, &cfg, 2048, Some(256))
                .expect_err("prefill_len=255 must fail when HTP max_seq=256");
        assert!(matches!(edge_err, TtsError::InvalidArgument(_)));

        // CPU RoPE boundary: `prefill_len + 1 < rope_max_seq`.
        let cpu_ok =
            super::super::compute_prefill_effective_max_len(126, 4, &cfg, 128, None).unwrap();
        assert_eq!(cpu_ok, 2);
        let cpu_err = super::super::compute_prefill_effective_max_len(127, 4, &cfg, 128, None)
            .expect_err("prefill_len=127 must fail when rope_max_seq=128");
        assert!(matches!(cpu_err, TtsError::InvalidArgument(_)));
    }

    #[test]
    fn effective_pause_scale_rate_detects_fast_and_brisk_controls_and_honors_speech_rate() {
        // Explicit speech_rate away from 1.0 (both slow 0.8x and fast 1.5x/2.0x) is NEVER overridden.
        assert!((effective_pause_scale_rate(0.8, true, Some("语速很快，紧凑利落")) - 0.8).abs() < 1e-6);
        assert!((effective_pause_scale_rate(0.8, true, Some("fast")) - 0.8).abs() < 1e-6);
        assert!((effective_pause_scale_rate(2.0, true, None) - 2.0).abs() < 1e-6);
        assert!((effective_pause_scale_rate(1.5, true, Some("温柔舒缓")) - 1.5).abs() < 1e-6);
        assert!((effective_pause_scale_rate(1.5, false, Some("语速很快")) - 1.5).abs() < 1e-6);

        // VoxCPM2 native 1.0x fast-pace control cues tighten inter-sentence pauses.
        assert!(
            (effective_pause_scale_rate(1.0, true, Some("语速很快，紧凑利落")) - 1.30).abs()
                < 1e-6
        );
        assert!((effective_pause_scale_rate(1.0, true, Some("fast_crisp")) - 1.30).abs() < 1e-6);
        assert!((effective_pause_scale_rate(1.0, true, Some("fast pace")) - 1.30).abs() < 1e-6);

        // Mild/brisk cues take precedence over substring matches (e.g. `"slightly faster"` -> 1.15).
        assert!(
            (effective_pause_scale_rate(1.0, true, Some("slightly faster")) - 1.15).abs() < 1e-6
        );
        assert!(
            (effective_pause_scale_rate(1.0, true, Some("语速偏快，自然流畅")) - 1.15).abs()
                < 1e-6
        );
        assert!((effective_pause_scale_rate(1.0, true, Some("brisk pace")) - 1.15).abs() < 1e-6);

        // Negation, slow cues, and non-word substrings (`breakfast`/`steadfast`) keep 1.0x pauses.
        for no_boost in [
            "语速不快，自然清晰",
            "不要快，慢慢讲",
            "不要加快",
            "别加快语速",
            "别太快",
            "不太快，平稳读",
            "不急不躁",
            "语速慢一些",
            "温柔舒缓，娓娓道来",
            "not fast, steady",
            "not too fast",
            "don't speak fast",
            "never rush",
            "no fast pace",
            "without fast reading",
            "slow and warm",
            "breakfast narration",
            "steadfast voice",
        ] {
            assert!(
                (effective_pause_scale_rate(1.0, true, Some(no_boost)) - 1.0).abs() < 1e-6,
                "prompt `{no_boost}` should NOT boost pause rate"
            );
        }

        // Neutral prompts and VoxCPM 1.5 keep 1.0x unscaled pauses.
        assert!((effective_pause_scale_rate(1.0, true, None) - 1.0).abs() < 1e-6);
        assert!(
            (effective_pause_scale_rate(1.0, false, Some("语速很快，紧凑利落")) - 1.0).abs()
                < 1e-6
        );

        // End-to-end pause scaling with fast-pace control tightens 180 ms below 140 ms.
        let fast_rate = effective_pause_scale_rate(1.0, true, Some("语速很快，紧凑利落"));
        let fast_pause = scale_pause_ms(180, fast_rate);
        assert!((100..140).contains(&fast_pause), "fast_pause={fast_pause}");
    }

    #[test]
    fn batch4_voice_snapshot_supports_custom_voices_concurrent_delete_and_same_id_reload() {
        let shared = tiny_shared_cache();
        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "Default".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
        }];
        let custom_id = "custom_fedcba9876543210";
        let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
            origin: Default::default(),
            voice_id: custom_id.into(),
            display_name: "Batch Custom".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
            created_at_ms: 1,
        }]);

        // 1. Registered custom voice with enrolled prompt succeeds under B=4 snapshot helper
        //    and ignores control prompt for its cache key (never uses style-scoped key).
        let prompt_v1 = VoxCpmVoicePrompt {
            origin: Default::default(),
            prompt_text: String::new(),
            prompt_patches: vec![vec![0.42f32; 8]],
            cached_feat_embeds: None,
            encoder_normalized: false,
        };
        shared.set_prompt(custom_id, prompt_v1.clone());
        let (key_b4, snap_b4) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            custom_id,
            VoiceAnchorMode::LockedVoice,
            Some("语速很快，紧凑利落"),
        )
        .expect("enrolled custom voice must resolve for batch4");
        assert_eq!(key_b4, custom_id);
        let (ver1, pr1) = snap_b4.expect("enrolled custom voice must have Some prompt");
        assert_eq!(pr1.prompt_patches, prompt_v1.prompt_patches);

        // 2. Same-ID reload bumps version so stale lazy LocEnc writeback from B=4 worker is rejected.
        let prompt_v2 = VoxCpmVoicePrompt {
            origin: Default::default(),
            prompt_text: String::new(),
            prompt_patches: vec![vec![0.84f32; 8]],
            cached_feat_embeds: None,
            encoder_normalized: false,
        };
        shared.set_prompt(custom_id, prompt_v2.clone());
        assert!(!shared.set_prompt_embeds_if_present(&key_b4, ver1, vec![1.0f32; 4]));
        assert!(shared.get_prompt(custom_id).unwrap().cached_feat_embeds.is_none());

        // 3. Concurrent delete removes custom voice -> subsequent B=4 snapshot returns UnknownVoice
        //    and cold-start publish_prompt refuses resurrection.
        custom_voices.write().unwrap().clear();
        shared.remove_prompt(custom_id);
        assert!(matches!(
            snapshot_voice_prompt(
                &builtin,
                &custom_voices,
                &shared,
                custom_id,
                VoiceAnchorMode::LockedVoice,
                Some("语速很快"),
            ),
            Err(TtsError::UnknownVoice(ref id)) if id == custom_id
        ));
        assert!(shared.publish_prompt(custom_id, prompt_v2).is_none());

        // 4. Built-in voice under normal B=4 LockedVoice ALWAYS keys by `"voxcpm_default"` even
        //    when modulated by a delivery style control prompt.
        let (b4_builtin_key, b4_builtin_snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            VoiceAnchorMode::LockedVoice,
            Some("沉稳中年男声"),
        )
        .expect("styled built-in voice resolves");
        assert_eq!(b4_builtin_key, "voxcpm_default");
        assert!(b4_builtin_snap.is_none());
        shared
            .publish_prompt(&b4_builtin_key, prompt_v1)
            .expect("base key publish");
        assert!(shared.get_prompt("voxcpm_default").is_some());
    }

    #[test]
    fn load_builtin_anchors_populates_shared_cache_without_polluting_custom_voices() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_pipeline_anchor_test_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "VoxCPM2 默认音色 (48kHz)".into(),
            language_tag: "zh-CN".into(),
            preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
        }];
        let mut patches: Vec<Vec<f32>> = (0..10)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.005).sin()).collect())
            .collect();
        canonicalize_patches_f16(&mut patches);

        let anchor_record = StoredVoiceRecord {
            meta: StoredVoiceMeta {
                origin: Default::default(),
                voice_id: "voxcpm_default".into(),
                display_name: "VoxCPM2 默认音色 (48kHz)".into(),
                language_tag: "zh-CN".into(),
                preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
                created_at_ms: 1_700_000_000_123,
            },
            arch_tag: VOICE_ARCH_VOXCPM2,
            patch_size: 4,
            feat_dim: 64,
            prompt_patches: patches.clone(),
        };
        save_builtin_anchor_atomic(&dir, &anchor_record).expect("persist built-in anchor");

        let custom_id = "custom_test_voice_01";
        let custom_record = StoredVoiceRecord {
            meta: StoredVoiceMeta {
                origin: Default::default(),
                voice_id: custom_id.into(),
                display_name: "测试克隆".into(),
                language_tag: "zh-CN".into(),
                preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
                created_at_ms: 1_700_000_000_456,
            },
            arch_tag: VOICE_ARCH_VOXCPM2,
            patch_size: 4,
            feat_dim: 64,
            prompt_patches: vec![patches[0].clone()],
        };
        save_bbvoice_atomic(&dir, &custom_record).expect("persist custom voice");

        let shared = tiny_shared_cache();
        let loaded = load_builtin_anchors_into_cache(
            &dir,
            &builtin,
            &shared,
            VOICE_ARCH_VOXCPM2,
            4,
            64,
            true,
        );
        assert_eq!(loaded, 1);

        let custom_voices = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
        let (key1, snap_opt1) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            VoiceAnchorMode::LockedVoice,
            None,
        )
        .expect("built-in snapshot must succeed");
        assert_eq!(key1, "voxcpm_default");
        let (ver1, snap1) = snap_opt1.expect("persisted built-in anchor must be loaded at 0ms");
        assert!(snap1.prompt_text.is_empty());
        assert_eq!(snap1.prompt_patches, patches);

        // Cache pre-encoded embeds and verify idempotent reload preserves them without bumping version.
        assert!(shared.set_prompt_embeds_if_present("voxcpm_default", ver1, vec![3.5f32; 8]));
        let reloaded = load_builtin_anchors_into_cache(
            &dir,
            &builtin,
            &shared,
            VOICE_ARCH_VOXCPM2,
            4,
            64,
            true,
        );
        assert_eq!(reloaded, 1);
        let (_, snap_opt2) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            VoiceAnchorMode::LockedVoice,
            None,
        )
        .expect("idempotent reload ok");
        let (ver2, snap2) = snap_opt2.expect("anchor still present");
        assert_eq!(ver1, ver2);
        assert_eq!(snap2.cached_feat_embeds, Some(vec![3.5f32; 8]));

        // Normal synthesis with a built-in delivery preset MUST hit the persisted neutral anchor.
        let (preset_key, preset_snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            VoiceAnchorMode::LockedVoice,
            Some("沉稳克制，语调低沉舒缓"),
        )
        .expect("preset snapshot ok");
        assert_eq!(preset_key, "voxcpm_default");
        assert!(preset_snap.is_some());

        // Explicit Voice Design preview on a built-in voice MUST remain isolated from
        // the persisted neutral anchor.
        let (style_key, style_snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            VoiceAnchorMode::VoiceDesignPreview,
            Some("年轻甜美少女，嗓音清脆软萌"),
        )
        .expect("style snapshot ok");
        assert!(super::is_style_prompt_cache_key(&style_key));
        assert!(style_snap.is_none());

        // Custom voice enumeration remains strictly isolated from anchors/.
        let customs_disk = load_all_bbvoices(&dir, VOICE_ARCH_VOXCPM2, 4, 64);
        assert_eq!(customs_disk.len(), 1);
        assert_eq!(customs_disk[0].meta.voice_id, custom_id);

        // VoxCPM 1.5 restores prompt_text from meta.preview_text.
        let mut v15_anchor = anchor_record;
        v15_anchor.arch_tag = VOICE_ARCH_VOXCPM15;
        let dir_v15 = dir.join("v15");
        save_builtin_anchor_atomic(&dir_v15, &v15_anchor).expect("save v1.5 anchor");
        let shared_v15 = tiny_shared_cache();
        assert_eq!(
            load_builtin_anchors_into_cache(
                &dir_v15,
                &builtin,
                &shared_v15,
                VOICE_ARCH_VOXCPM15,
                4,
                64,
                false,
            ),
            1
        );
        let p_v15 = shared_v15
            .get_prompt("voxcpm_default")
            .expect("v1.5 prompt loaded");
        assert_eq!(p_v15.prompt_text, CANONICAL_BUILTIN_ANCHOR_TEXT);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn canonical_anchor_text_prefers_valid_preview_and_falls_back_cleanly() {
        let rich = VoiceInfo {
            voice_id: "en_default".into(),
            display_name: "English".into(),
            language_tag: "en-US".into(),
            preview_text: "The evening breeze drifted gently across the street.".into(),
        };
        assert_eq!(canonical_anchor_text(&rich), rich.preview_text);

        let short = VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "Default".into(),
            language_tag: "zh-CN".into(),
            preview_text: "你好".into(),
        };
        assert_eq!(canonical_anchor_text(&short), CANONICAL_BUILTIN_ANCHOR_TEXT);
    }

    #[test]
    fn publish_prompt_inserted_first_writer_wins_and_preserves_version() {
        let shared = tiny_shared_cache();
        let first = VoxCpmVoicePrompt {
            origin: Default::default(),
            prompt_text: String::new(),
            prompt_patches: vec![vec![1.0f32; 4]],
            cached_feat_embeds: Some(vec![10.0f32; 4]),
            encoder_normalized: false,
        };
        let second = VoxCpmVoicePrompt {
            origin: Default::default(),
            prompt_text: String::new(),
            prompt_patches: vec![vec![2.0f32; 4]],
            cached_feat_embeds: Some(vec![20.0f32; 4]),
            encoder_normalized: false,
        };

        let (v1, p1, inserted1) = shared
            .publish_prompt_inserted("voxcpm_default", first.clone())
            .expect("first publish must succeed");
        assert!(inserted1);
        assert_eq!(p1.prompt_patches, first.prompt_patches);

        let (v2, p2, inserted2) = shared
            .publish_prompt_inserted("voxcpm_default", second)
            .expect("second publish must return winning prompt");
        assert!(!inserted2);
        assert_eq!(v2, v1);
        assert_eq!(p2.prompt_patches, first.prompt_patches);
        assert_eq!(p2.cached_feat_embeds, first.cached_feat_embeds);
    }

    #[test]
    fn load_builtin_anchors_truncates_oversized_v2_and_skips_empty_v15_preview() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_pipeline_anchor_edge_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "Default".into(),
            language_tag: "zh-CN".into(),
            preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
        }];

        // VoxCPM2 anchor with 40 patches must be truncated to VOXCPM2_REF_PREFIX_MAX_PATCHES (30).
        let mut patches40: Vec<Vec<f32>> = (0..40)
            .map(|p| vec![(p as f32) * 0.01; 256])
            .collect();
        canonicalize_patches_f16(&mut patches40);
        let rec_v2 = StoredVoiceRecord {
            meta: StoredVoiceMeta {
                origin: Default::default(),
                voice_id: "voxcpm_default".into(),
                display_name: "Default".into(),
                language_tag: "zh-CN".into(),
                preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
                created_at_ms: 1_700_000_000_000,
            },
            arch_tag: VOICE_ARCH_VOXCPM2,
            patch_size: 4,
            feat_dim: 64,
            prompt_patches: patches40,
        };
        save_builtin_anchor_atomic(&dir, &rec_v2).expect("save 40-patch v2 anchor");

        let shared_v2 = tiny_shared_cache();
        assert_eq!(
            load_builtin_anchors_into_cache(
                &dir,
                &builtin,
                &shared_v2,
                VOICE_ARCH_VOXCPM2,
                4,
                64,
                true,
            ),
            1
        );
        let loaded_v2 = shared_v2
            .get_prompt("voxcpm_default")
            .expect("truncated v2 prompt loaded");
        assert_eq!(
            loaded_v2.prompt_patches.len(),
            super::VOXCPM2_REF_PREFIX_MAX_PATCHES
        );

        // VoxCPM 1.5 anchor with blank preview_text must be skipped instead of caching empty text.
        let dir_v15 = dir.join("v15_blank");
        let rec_v15 = StoredVoiceRecord {
            meta: StoredVoiceMeta {
                origin: Default::default(),
                voice_id: "voxcpm_default".into(),
                display_name: "Default".into(),
                language_tag: "zh-CN".into(),
                preview_text: "   ".into(),
                created_at_ms: 1_700_000_000_000,
            },
            arch_tag: VOICE_ARCH_VOXCPM15,
            patch_size: 4,
            feat_dim: 64,
            prompt_patches: vec![vec![0.1f32; 256]; 8],
        };
        save_builtin_anchor_atomic(&dir_v15, &rec_v15).expect("save v1.5 blank-preview anchor");
        let shared_v15 = tiny_shared_cache();
        assert_eq!(
            load_builtin_anchors_into_cache(
                &dir_v15,
                &builtin,
                &shared_v15,
                VOICE_ARCH_VOXCPM15,
                4,
                64,
                false,
            ),
            0
        );
        assert!(shared_v15.get_prompt("voxcpm_default").is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn builtin_anchor_gate_cancels_waiting_caller_promptly() {
        let gate = Arc::new(BuiltinAnchorGate::new());
        let _held = gate.lock_blocking();

        let cancel = CancelToken::new();
        let cancel_trigger = cancel.clone();
        let gate_waiter = Arc::clone(&gate);
        let waiter = std::thread::spawn(move || gate_waiter.lock_cancellable(&cancel).err());

        std::thread::sleep(std::time::Duration::from_millis(15));
        let t0 = Instant::now();
        cancel_trigger.cancel();
        let err = waiter.join().expect("waiter thread must not panic");
        assert!(matches!(err, Some(TtsError::Cancelled)));
        assert!(
            t0.elapsed() < std::time::Duration::from_millis(200),
            "cancellable gate took too long to unblock: {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn builtin_anchor_gate_does_not_lose_wakeup_when_cancelled_waiter_races_blocking_waiter() {
        for _ in 0..16 {
            let gate = Arc::new(BuiltinAnchorGate::new());
            let held = gate.lock_blocking();

            let cancel = CancelToken::new();
            let cancel_for_waiter = cancel.clone();
            let gate_cancellable = Arc::clone(&gate);
            let cancellable_waiter = std::thread::spawn(move || {
                gate_cancellable.lock_cancellable(&cancel_for_waiter).err()
            });

            let gate_blocking = Arc::clone(&gate);
            let (done_tx, done_rx) = mpsc::channel();
            let blocking_waiter = std::thread::spawn(move || {
                let _guard = gate_blocking.lock_blocking();
                let _ = done_tx.send(());
            });

            std::thread::sleep(std::time::Duration::from_millis(5));
            // Cancel the cancellable waiter right as the holder releases the gate.
            cancel.cancel();
            drop(held);

            assert!(matches!(
                cancellable_waiter.join().expect("cancellable waiter must not panic"),
                Some(TtsError::Cancelled)
            ));
            assert!(
                done_rx
                    .recv_timeout(std::time::Duration::from_millis(500))
                    .is_ok(),
                "lock_blocking waiter deadlocked due to lost condvar wakeup"
            );
            blocking_waiter
                .join()
                .expect("blocking waiter must not panic");
        }
    }

    #[test]
    fn voice_design_anchor_wysiwyg_cache_hit_persists_canonical_f16_and_survives_reload() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_voice_design_wysiwyg_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp voices dir");

        let shared = tiny_shared_cache();
        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "VoxCPM2 默认音色 (48kHz)".into(),
            language_tag: "zh-CN".into(),
            preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
        }];
        let voices_dir = std::sync::RwLock::new(Some(dir.clone()));
        let custom_voices = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
        let custom_voice_lock = std::sync::Mutex::new(());

        // Seed 36 patches (> VOXCPM2_REF_PREFIX_MAX_PATCHES = 30) with non-f16-exact floats and
        // stale pre-f16 cached_feat_embeds into shared.prompts[style_key] (simulating preview).
        let raw_control = " (年轻甜美少女，嗓音清脆软萌) ";
        let clean_control = crate::style::sanitize_control_prompt(raw_control).unwrap();
        let style_key = prompt_cache_key("voxcpm_default", false, Some(&clean_control));
        let raw_patches: Vec<Vec<f32>> = (0..36)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.00173).sin()).collect())
            .collect();
        shared
            .publish_prompt(
                &style_key,
                VoxCpmVoicePrompt {
                    origin: Default::default(),
                    prompt_text: String::new(),
                    prompt_patches: raw_patches.clone(),
                    cached_feat_embeds: Some(vec![9.9f32; 8]),
                    encoder_normalized: false,
                },
            )
            .expect("seed preview style cache");

        let mut cold_called = false;
        let cancel = CancelToken::new();
        let meta = create_voice_from_style_with_synth(
            true,
            4,
            64,
            &builtin,
            &shared,
            &voices_dir,
            &custom_voices,
            &custom_voice_lock,
            "甜美少女",
            raw_control,
            Some("zh-CN"),
            &cancel,
            |_, _, _| {
                cold_called = true;
                unreachable!("WYSIWYG cache hit must not invoke cold synthesis")
            },
        )
        .expect("WYSIWYG freeze must succeed");

        assert!(!cold_called);
        assert!(is_valid_custom_voice_id(&meta.voice_id));
        assert_eq!(meta.display_name, "甜美少女");
        assert_eq!(meta.language_tag, "zh-CN");

        // Expected canonical f16 patches truncated to VOXCPM2_REF_PREFIX_MAX_PATCHES.
        let mut expected_patches = raw_patches[..super::VOXCPM2_REF_PREFIX_MAX_PATCHES].to_vec();
        canonicalize_patches_f16(&mut expected_patches);

        // Registered in custom_voices and shared.prompts with cached_feat_embeds cleared.
        let customs = custom_voices.read().unwrap();
        assert_eq!(customs.len(), 1);
        assert_eq!(customs[0].voice_id, meta.voice_id);
        let in_mem = shared
            .get_prompt(&meta.voice_id)
            .expect("designed voice prompt must be registered in shared cache");
        assert!(in_mem.prompt_text.is_empty());
        assert_eq!(in_mem.prompt_patches, expected_patches);
        assert!(in_mem.cached_feat_embeds.is_none());

        // Persisted on disk as <voices_dir>/custom_*.bbvoice and survives reload identically.
        let file_path = dir.join(format!("{}.bbvoice", meta.voice_id));
        assert!(file_path.is_file());
        let loaded = load_all_bbvoices(&dir, VOICE_ARCH_VOXCPM2, 4, 64);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].meta.voice_id, meta.voice_id);
        assert_eq!(loaded[0].meta.display_name, "甜美少女");
        assert_eq!(loaded[0].prompt_patches, expected_patches);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn voice_design_anchor_validation_cancel_missing_dir_and_capacity_fail_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_voice_design_errors_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp voices dir");

        let shared = tiny_shared_cache();
        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "Default".into(),
            language_tag: "zh-CN".into(),
            preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
        }];
        let voices_dir = std::sync::RwLock::new(Some(dir.clone()));
        let custom_voices = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
        let custom_voice_lock = std::sync::Mutex::new(());
        let cancel = CancelToken::new();

        let dummy_synth = |_: &VoiceInfo, _: &str, _: &CancelToken| {
            let mut patches = vec![vec![0.25f32; 256]; MIN_BUILTIN_ANCHOR_PATCHES];
            canonicalize_patches_f16(&mut patches);
            Ok((patches, Some(vec![1.0f32; 8])))
        };

        // 1. VoxCPM 1.5 rejected with InvalidModel.
        assert!(matches!(
            create_voice_from_style_with_synth(
                false,
                4,
                64,
                &builtin,
                &shared,
                &voices_dir,
                &custom_voices,
                &custom_voice_lock,
                "角色",
                "沉稳男声",
                None,
                &cancel,
                dummy_synth,
            ),
            Err(TtsError::InvalidModel(_))
        ));

        // 2. Invalid/empty control_prompt rejected cleanly.
        for bad_prompt in ["", "   ", "()<>| \n\t"] {
            assert!(matches!(
                create_voice_from_style_with_synth(
                    true,
                    4,
                    64,
                    &builtin,
                    &shared,
                    &voices_dir,
                    &custom_voices,
                    &custom_voice_lock,
                    "角色",
                    bad_prompt,
                    None,
                    &cancel,
                    dummy_synth,
                ),
                Err(TtsError::InvalidArgument(_))
            ));
        }

        // 3. Invalid/empty display_name rejected cleanly.
        for bad_name in ["", "   \n\t"] {
            assert!(matches!(
                create_voice_from_style_with_synth(
                    true,
                    4,
                    64,
                    &builtin,
                    &shared,
                    &voices_dir,
                    &custom_voices,
                    &custom_voice_lock,
                    bad_name,
                    "沉稳男声",
                    None,
                    &cancel,
                    dummy_synth,
                ),
                Err(TtsError::InvalidArgument(_))
            ));
        }

        // 4. Missing voices_dir rejected cleanly.
        let missing_dir = std::sync::RwLock::new(None);
        assert!(matches!(
            create_voice_from_style_with_synth(
                true,
                4,
                64,
                &builtin,
                &shared,
                &missing_dir,
                &custom_voices,
                &custom_voice_lock,
                "角色",
                "沉稳男声",
                None,
                &cancel,
                dummy_synth,
            ),
            Err(TtsError::InvalidArgument(_))
        ));

        // 5. Cancelled token (both up-front and mid-synthesis) returns Cancelled with zero partial files.
        let pre_cancelled = CancelToken::new();
        pre_cancelled.cancel();
        assert_eq!(
            create_voice_from_style_with_synth(
                true,
                4,
                64,
                &builtin,
                &shared,
                &voices_dir,
                &custom_voices,
                &custom_voice_lock,
                "角色",
                "沉稳男声",
                None,
                &pre_cancelled,
                dummy_synth,
            )
            .unwrap_err(),
            TtsError::Cancelled
        );

        let mid_cancel = CancelToken::new();
        assert_eq!(
            create_voice_from_style_with_synth(
                true,
                4,
                64,
                &builtin,
                &shared,
                &voices_dir,
                &custom_voices,
                &custom_voice_lock,
                "角色",
                "沉稳男声",
                None,
                &mid_cancel,
                |_, _, tok| {
                    tok.cancel();
                    let patches = vec![vec![0.25f32; 256]; MIN_BUILTIN_ANCHOR_PATCHES];
                    Ok((patches, None))
                },
            )
            .unwrap_err(),
            TtsError::Cancelled
        );

        // 6. MAX_CUSTOM_VOICES capacity cap fails cleanly without writing any files.
        {
            let mut customs = custom_voices.write().unwrap();
            for i in 0..MAX_CUSTOM_VOICES {
                customs.push(StoredVoiceMeta {
                    origin: Default::default(),
                    voice_id: format!("custom_cap_{i:02}"),
                    display_name: format!("Cap {i}"),
                    language_tag: "zh-CN".into(),
                    preview_text: "test".into(),
                    created_at_ms: i as u64,
                });
            }
        }
        assert!(matches!(
            create_voice_from_style_with_synth(
                true,
                4,
                64,
                &builtin,
                &shared,
                &voices_dir,
                &custom_voices,
                &custom_voice_lock,
                "溢出角色",
                "沉稳男声",
                None,
                &cancel,
                dummy_synth,
            ),
            Err(TtsError::InvalidArgument(_))
        ));

        // Ensure ZERO files were written into voices_dir across all failure paths.
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            0,
            "failed anchor creations must leave no partial files on disk"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn create_voice_from_style_cold_path_persists_embeds_and_rejects_invalid_patches() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_style_cold_test_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp voices dir");

        let shared = tiny_shared_cache();
        // Put another built-in voice first to verify explicit `voxcpm_default` selection too.
        let builtin = vec![
            VoiceInfo {
                voice_id: "other_builtin".into(),
                display_name: "Other".into(),
                language_tag: "zh-CN".into(),
                preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
            },
            VoiceInfo {
                voice_id: "voxcpm_default".into(),
                display_name: "Default".into(),
                language_tag: "zh-CN".into(),
                preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
            },
        ];
        let voices_dir = std::sync::RwLock::new(Some(dir.clone()));
        let custom_voices = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
        let custom_voice_lock = std::sync::Mutex::new(());
        let cancel = CancelToken::new();

        // 1. Invalid cold patches (NaN / too few) must fail with Internal and write 0 files.
        assert!(matches!(
            create_voice_from_style_with_synth(
                true,
                4,
                64,
                &builtin,
                &shared,
                &voices_dir,
                &custom_voices,
                &custom_voice_lock,
                "坏样本",
                "低沉磁性男声",
                None,
                &cancel,
                |base, _, _| {
                    assert_eq!(base.voice_id, "voxcpm_default");
                    let mut patches = vec![vec![0.1f32; 256]; MIN_BUILTIN_ANCHOR_PATCHES];
                    patches[0][0] = f32::NAN;
                    Ok((patches, None))
                },
            ),
            Err(TtsError::Internal(_))
        ));
        assert!(matches!(
            create_voice_from_style_with_synth(
                true,
                4,
                64,
                &builtin,
                &shared,
                &voices_dir,
                &custom_voices,
                &custom_voice_lock,
                "太短样本",
                "低沉磁性男声",
                None,
                &cancel,
                |_, _, _| Ok((vec![vec![0.1f32; 256]; MIN_BUILTIN_ANCHOR_PATCHES - 1], None)),
            ),
            Err(TtsError::Internal(_))
        ));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);

        // 2. Valid cold-path synthesis persists .bbvoice and preserves pre-encoded LocEnc embeds.
        let mut expected_patches: Vec<Vec<f32>> = (0..10)
            .map(|p| (0..256).map(|j| ((p * 17 + j) as f32 * 0.01).cos()).collect())
            .collect();
        canonicalize_patches_f16(&mut expected_patches);
        let expected_embeds = vec![0.42f32; 16];

        let meta = create_voice_from_style_with_synth(
            true,
            4,
            64,
            &builtin,
            &shared,
            &voices_dir,
            &custom_voices,
            &custom_voice_lock,
            "冷启动角色",
            "沉稳磁性中年男声",
            Some("zh-CN"),
            &cancel,
            |base, clean_ctrl, _| {
                assert_eq!(base.voice_id, "voxcpm_default");
                assert_eq!(clean_ctrl, "沉稳磁性中年男声");
                Ok((expected_patches.clone(), Some(expected_embeds.clone())))
            },
        )
        .expect("cold-path voice design must succeed");

        assert!(is_valid_custom_voice_id(&meta.voice_id));
        let cached = shared
            .get_prompt(&meta.voice_id)
            .expect("designed voice registered in shared cache");
        assert_eq!(cached.prompt_patches, expected_patches);
        assert_eq!(cached.cached_feat_embeds, Some(expected_embeds));

        let on_disk = load_all_bbvoices(&dir, VOICE_ARCH_VOXCPM2, 4, 64);
        assert_eq!(on_disk.len(), 1);
        assert_eq!(on_disk[0].meta.voice_id, meta.voice_id);
        assert_eq!(on_disk[0].prompt_patches, expected_patches);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn create_voice_from_style_skips_normalize_when_preview_already_encoder_normalized() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_voice_design_skip_norm_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp voices dir");

        let shared = tiny_shared_cache();
        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "VoxCPM2 默认音色 (48kHz)".into(),
            language_tag: "zh-CN".into(),
            preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
        }];
        let voices_dir = std::sync::RwLock::new(Some(dir.clone()));
        let custom_voices = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
        let custom_voice_lock = std::sync::Mutex::new(());
        let cancel = CancelToken::new();

        // Case 1: Preview already ran `AudioVaeEncoder` (`encoder_normalized == true`).
        // Saving MUST invoke `normalize_cached` 0 times and persist the exact preview patches.
        let ctrl_norm = "清亮温柔女声，语速轻快";
        let style_key_norm = prompt_cache_key("voxcpm_default", false, Some(ctrl_norm));
        let mut preview_norm_patches: Vec<Vec<f32>> = (0..12)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.0021).sin()).collect())
            .collect();
        canonicalize_patches_f16(&mut preview_norm_patches);
        shared
            .publish_prompt(
                &style_key_norm,
                VoxCpmVoicePrompt {
                    origin: Default::default(),
                    prompt_text: String::new(),
                    prompt_patches: preview_norm_patches.clone(),
                    cached_feat_embeds: Some(vec![1.0f32; 8]),
                    encoder_normalized: true,
                },
            )
            .expect("seed already-normalized preview");

        let mut norm_calls_case1 = 0usize;
        let meta1 = create_voice_from_style_impl(
            true,
            4,
            64,
            &builtin,
            &shared,
            &voices_dir,
            &custom_voices,
            &custom_voice_lock,
            "已规整角色",
            ctrl_norm,
            Some("zh-CN"),
            &cancel,
            |patches, _| {
                norm_calls_case1 += 1;
                Ok((patches, true))
            },
            |_, _, _| unreachable!("cache hit must not invoke cold synthesis"),
        )
        .expect("normalized preview cache hit must succeed");
        assert_eq!(
            norm_calls_case1, 0,
            "already encoder-normalized preview must skip redundant normalize_cached"
        );
        let in_mem1 = shared
            .get_prompt(&meta1.voice_id)
            .expect("saved voice 1 in shared cache");
        assert!(in_mem1.encoder_normalized);
        assert_eq!(in_mem1.prompt_patches, preview_norm_patches);
        let on_disk1 = load_all_bbvoices(&dir, VOICE_ARCH_VOXCPM2, 4, 64);
        assert_eq!(on_disk1.len(), 1);
        assert_eq!(on_disk1[0].prompt_patches, preview_norm_patches);

        // Case 2: Preview holds raw un-normalized LocDiT patches (`encoder_normalized == false`).
        // Saving MUST STILL invoke `normalize_cached` exactly 1 time and persist its output.
        let ctrl_raw = "低沉克制播音男声";
        let style_key_raw = prompt_cache_key("voxcpm_default", false, Some(ctrl_raw));
        let raw_preview_patches: Vec<Vec<f32>> = (0..12)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.0033).cos()).collect())
            .collect();
        let mut expected_reencoded: Vec<Vec<f32>> = (0..10)
            .map(|p| (0..256).map(|j| -0.25 + ((p + j) as f32) * 0.0005).collect())
            .collect();
        canonicalize_patches_f16(&mut expected_reencoded);
        shared
            .publish_prompt(
                &style_key_raw,
                VoxCpmVoicePrompt {
                    origin: Default::default(),
                    prompt_text: String::new(),
                    prompt_patches: raw_preview_patches,
                    cached_feat_embeds: None,
                    encoder_normalized: false,
                },
            )
            .expect("seed raw preview");

        let mut norm_calls_case2 = 0usize;
        let meta2 = create_voice_from_style_impl(
            true,
            4,
            64,
            &builtin,
            &shared,
            &voices_dir,
            &custom_voices,
            &custom_voice_lock,
            "未规整角色",
            ctrl_raw,
            Some("zh-CN"),
            &cancel,
            |_patches, _| {
                norm_calls_case2 += 1;
                Ok((expected_reencoded.clone(), true))
            },
            |_, _, _| unreachable!("cache hit must not invoke cold synthesis"),
        )
        .expect("un-normalized preview cache hit must invoke normalize_cached");
        assert_eq!(
            norm_calls_case2, 1,
            "un-normalized preview must still invoke normalize_cached once"
        );
        let in_mem2 = shared
            .get_prompt(&meta2.voice_id)
            .expect("saved voice 2 in shared cache");
        assert!(in_mem2.encoder_normalized);
        assert_eq!(in_mem2.prompt_patches, expected_reencoded);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bbvoice_disk_roundtrip_reloads_builtin_and_custom_with_unknown_provenance() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_bbvoice_disk_provenance_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp voices dir");

        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "VoxCPM2 默认音色 (48kHz)".into(),
            language_tag: "zh-CN".into(),
            preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
        }];

        // 1. Built-in anchor `.bbvoice` disk round-trip must reload with `encoder_normalized == false`.
        let mut builtin_patches: Vec<Vec<f32>> = (0..12)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.0019).sin()).collect())
            .collect();
        canonicalize_patches_f16(&mut builtin_patches);
        let builtin_rec = StoredVoiceRecord {
            meta: StoredVoiceMeta {
                origin: Default::default(),
                voice_id: "voxcpm_default".into(),
                display_name: "VoxCPM2 默认音色 (48kHz)".into(),
                language_tag: "zh-CN".into(),
                preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
                created_at_ms: now_epoch_ms(),
            },
            arch_tag: VOICE_ARCH_VOXCPM2,
            patch_size: 4,
            feat_dim: 64,
            prompt_patches: builtin_patches.clone(),
        };
        save_builtin_anchor_atomic(&dir, &builtin_rec).expect("save builtin anchor");

        let fresh_builtin_shared = tiny_shared_cache();
        let loaded_builtins = load_builtin_anchors_into_cache(
            &dir,
            &builtin,
            &fresh_builtin_shared,
            VOICE_ARCH_VOXCPM2,
            4,
            64,
            true,
        );
        assert_eq!(loaded_builtins, 1);
        let reloaded_builtin = fresh_builtin_shared
            .get_prompt("voxcpm_default")
            .expect("reloaded builtin anchor in fresh cache");
        assert!(
            !reloaded_builtin.encoder_normalized,
            "disk-reloaded built-in .bbvoice must honestly report encoder_normalized == false"
        );
        assert_eq!(reloaded_builtin.prompt_patches, builtin_patches);

        // 2. Custom `.bbvoice` created in-memory with `encoder_normalized == true` must reload
        //    from disk into a fresh process cache with `encoder_normalized == false`.
        let origin_shared = tiny_shared_cache();
        let voices_dir = std::sync::RwLock::new(Some(dir.clone()));
        let origin_customs = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
        let custom_voice_lock = std::sync::Mutex::new(());
        let cancel = CancelToken::new();

        let mut custom_patches: Vec<Vec<f32>> = (0..12)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.0027).cos()).collect())
            .collect();
        canonicalize_patches_f16(&mut custom_patches);
        let meta = create_voice_from_style_impl(
            true,
            4,
            64,
            &builtin,
            &origin_shared,
            &voices_dir,
            &origin_customs,
            &custom_voice_lock,
            "磁盘复载测试角色",
            "温和舒缓，自然清晰",
            Some("zh-CN"),
            &cancel,
            |patches, _| Ok((patches, true)),
            |_, _, _| Ok((custom_patches.clone(), None, true)),
        )
        .expect("save custom voice");
        assert!(
            origin_shared
                .get_prompt(&meta.voice_id)
                .expect("origin prompt")
                .encoder_normalized,
            "in-memory prompt created from verified encoder output starts encoder_normalized == true"
        );

        let fresh_custom_shared = tiny_shared_cache();
        let fresh_customs = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
        let loaded_customs = load_custom_voices_into_cache(
            &dir,
            &builtin,
            &fresh_custom_shared,
            &fresh_customs,
            4,
            64,
        );
        assert_eq!(loaded_customs, 1);
        let reloaded_custom = fresh_custom_shared
            .get_prompt(&meta.voice_id)
            .expect("reloaded custom voice in fresh cache");
        assert!(
            !reloaded_custom.encoder_normalized,
            "disk-reloaded custom .bbvoice must honestly report encoder_normalized == false"
        );
        assert_eq!(reloaded_custom.prompt_patches, custom_patches);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn style_anchor_permit_wait_cache_hit_paths_respect_encoder_normalized() {
        let pd = 256usize;
        let cancel = CancelToken::new();
        let make_patches = |seed: f32| -> Vec<Vec<f32>> {
            let mut p: Vec<Vec<f32>> = (0..12)
                .map(|row| {
                    (0..pd)
                        .map(|col| ((row * pd + col) as f32 * 0.0017 + seed).sin())
                        .collect()
                })
                .collect();
            canonicalize_patches_f16(&mut p);
            p
        };

        // Cover BOTH permit-wait cache-hit sites (inside retry loop & post-permit double-check)
        // for BOTH `encoder_normalized == true` and `encoder_normalized == false`.
        for publish_on_post_permit in [false, true] {
            for already_normalized in [true, false] {
                let shared = tiny_shared_cache();
                let style_key = prompt_cache_key(
                    "voxcpm_default",
                    false,
                    Some(if already_normalized {
                        "清亮柔和"
                    } else {
                        "沉稳低沉"
                    }),
                );
                let preview_patches = make_patches(if already_normalized { 0.3 } else { 1.1 });
                let reencoded_patches = make_patches(2.7);

                let mut acquire_calls = 0usize;
                let mut normalize_calls = 0usize;
                let outcome = acquire_style_anchor_permit_or_cached(
                    &shared,
                    &style_key,
                    pd,
                    &cancel,
                    Instant::now() + std::time::Duration::from_secs(1),
                    std::time::Duration::from_millis(1),
                    || {
                        acquire_calls += 1;
                        shared
                            .publish_prompt(
                                &style_key,
                                VoxCpmVoicePrompt {
                                    origin: Default::default(),
                                    prompt_text: String::new(),
                                    prompt_patches: preview_patches.clone(),
                                    cached_feat_embeds: None,
                                    encoder_normalized: already_normalized,
                                },
                            )
                            .expect("publish style preview during permit wait");
                        if publish_on_post_permit {
                            // Stopping preview published just before releasing permit -> post-permit hit.
                            Ok(42usize)
                        } else {
                            // Still unwinding -> retry-loop iteration 2 hits cache before permit.
                            Err(TtsError::Internal("preview unwinding".into()))
                        }
                    },
                    |_patches, _| {
                        normalize_calls += 1;
                        Ok((reencoded_patches.clone(), true))
                    },
                )
                .expect("permit-wait cache hit must succeed");

                assert_eq!(acquire_calls, 1);
                let expected_norm_calls = usize::from(!already_normalized);
                assert_eq!(
                    normalize_calls, expected_norm_calls,
                    "post_permit={publish_on_post_permit} already_normalized={already_normalized}"
                );
                match outcome {
                    PermitOrCachedStyle::Cached((patches, norm_flag)) => {
                        assert!(norm_flag);
                        let expected = if already_normalized {
                            &preview_patches
                        } else {
                            &reencoded_patches
                        };
                        assert_eq!(
                            &patches, expected,
                            "post_permit={publish_on_post_permit} already_normalized={already_normalized}"
                        );
                    }
                    PermitOrCachedStyle::Permit(_) => {
                        panic!("expected cache hit for post_permit={publish_on_post_permit}")
                    }
                }
            }
        }

        // Cache miss returns acquired permit without touching normalize_cached.
        let shared = tiny_shared_cache();
        let style_key = prompt_cache_key("voxcpm_default", false, Some("无缓存风格"));
        let mut norm_calls = 0usize;
        let outcome = acquire_style_anchor_permit_or_cached(
            &shared,
            &style_key,
            pd,
            &cancel,
            Instant::now() + std::time::Duration::from_secs(1),
            std::time::Duration::from_millis(1),
            || Ok(7usize),
            |p, _| {
                norm_calls += 1;
                Ok((p, true))
            },
        )
        .expect("permit miss ok");
        assert_eq!(norm_calls, 0);
        assert!(matches!(outcome, PermitOrCachedStyle::Permit(7)));
    }
}
