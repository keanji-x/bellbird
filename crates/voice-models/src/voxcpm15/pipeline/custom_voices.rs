//! Custom voice anchor enrollment, WAV import/export, Voice Design persistence, and cache loading.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Instant;

use voice_contract::{CancelToken, ThermalLevel, TtsError, VoiceInfo};
use voice_hal::{ClusterRole, ClusterThreadPool};

use super::anchor::{
    canonical_anchor_text, prepare_design_anchor, CANONICAL_BUILTIN_ANCHOR_TEXT,
    MIN_BUILTIN_ANCHOR_PATCHES,
};
use super::resident::{
    acquire_style_anchor_permit, ensure_prompt_embeds_cached, recover_prepared_resident,
    BuiltinAnchorGate, STYLE_ANCHOR_PERMIT_POLL_MS, STYLE_ANCHOR_PERMIT_WAIT_MS,
};
use super::super::audio_vae_encoder::AudioVaeEncoder;
use super::super::voice_cache::{canonicalize_patches_f16, load_vcache, save_vcache};
use super::super::{
    prompt_cache_key, VoxCpm15Dims, VoxCpm15Engine, VoxCpmSharedCache, VoxCpmVoicePrompt,
    VOXCPM2_REF_PREFIX_MAX_PATCHES,
};
use super::VoxCpm15Pipeline;
use voice_runtime::accel::PerfHint;
use voice_runtime::diagnostics;
use voice_runtime::package::QttsContainer;
use voice_runtime::stream::WorkerPermit;
use voice_runtime::thermal;
use crate::ref_audio::preprocess_reference_pcm16;
use crate::voice_store::{
    decode_external_anchor_wav, default_preview_text_for_lang, delete_anchor_wav,
    encode_shareable_anchor_wav, generate_custom_voice_id, is_supported_anchor_sample_rate,
    is_valid_builtin_anchor_id, is_valid_custom_voice_id, load_all_custom_anchor_metas,
    load_builtin_anchor_wav, load_custom_anchor_wav, now_epoch_ms, sanitize_voice_display_name,
    save_anchor_wav_atomic, AnchorOrigin, AnchorTranscript, StoredVoiceMeta, VoiceAnchor,
    ANCHOR_SCHEMA_VERSION, ANCHOR_WAV_EXTENSION, MAX_ANCHOR_DURATION_SECS, MAX_ANCHOR_WAV_BYTES,
    MAX_CUSTOM_VOICES,
};

/// Compile a canonical anchor WAV into VoxCPM2 `f16` prompt patches via L2 `.vcache` -> `AudioVaeEncoder`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compile_anchor_wav_to_v2_patches(
    cache_dir: &Path,
    container: &QttsContainer,
    dims: &VoxCpm15Dims,
    pool: &ClusterThreadPool,
    encode_gate: &BuiltinAnchorGate,
    anchor: &VoiceAnchor,
    cancel: &CancelToken,
) -> Result<Vec<Vec<f32>>, TtsError> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    let digest = anchor.content_digest();
    if let Some(cached) = load_vcache(
        cache_dir,
        &container.model_fingerprint,
        &digest,
        dims.patch_size,
        dims.feat_dim,
    ) {
        return Ok(cached);
    }
    let _enc_guard = encode_gate.lock_cancellable(cancel)?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if let Some(cached) = load_vcache(
        cache_dir,
        &container.model_fingerprint,
        &digest,
        dims.patch_size,
        dims.feat_dim,
    ) {
        return Ok(cached);
    }
    let patch_samples = dims.patch_size * dims.encoder_hop_length;
    let (clean_pcm, _) = preprocess_reference_pcm16(
        &anchor.pcm_i16,
        anchor.sample_rate,
        dims.encode_sample_rate,
        patch_samples,
        VOXCPM2_REF_PREFIX_MAX_PATCHES,
    )?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    let encoder = AudioVaeEncoder::load(container, dims)?;
    let mut patches = encoder.encode_patches(pool, &clean_pcm, dims.patch_size, cancel)?;
    drop(encoder);
    if patches.len() < crate::ref_audio::MIN_REF_PATCHES {
        return Err(TtsError::InvalidArgument(
            "encoded reference audio produced too few acoustic patches".into(),
        ));
    }
    canonicalize_patches_f16(&mut patches);
    save_vcache(
        cache_dir,
        &container.model_fingerprint,
        &digest,
        dims.patch_size,
        dims.feat_dim,
        &patches,
    );
    Ok(patches)
}

/// Lazily resolve a known custom voice prompt from L1 -> L2 `.vcache` -> anchor WAV (shared by B=1 & B=4).
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_custom_voice_prompt(
    voice_id: &str,
    cache_dir: &Path,
    container: &QttsContainer,
    has_audio_encoder: bool,
    eng: &VoxCpm15Engine,
    ar_pool: &ClusterThreadPool,
    shared: &VoxCpmSharedCache,
    voices_dir: &std::sync::RwLock<Option<PathBuf>>,
    custom_digests: &std::sync::RwLock<HashMap<String, [u8; 16]>>,
    encode_gate: &BuiltinAnchorGate,
    perf_hint: PerfHint,
    cancel: &CancelToken,
) -> Result<(u64, VoxCpmVoicePrompt), TtsError> {
    if let Some((ver, mut prompt)) = shared.get_prompt_snapshot(voice_id) {
        ensure_prompt_embeds_cached(voice_id, ver, &mut prompt, eng, ar_pool, shared, perf_hint, cancel)?;
        return Ok((ver, prompt));
    }
    if !eng.dims.is_v2 || !has_audio_encoder {
        return Err(TtsError::InvalidModel(
            "active VoxCPM model does not support external voice anchors".into(),
        ));
    }
    let expected_digest = custom_digests
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(voice_id)
        .copied()
        .ok_or_else(|| TtsError::UnknownVoice(voice_id.to_owned()))?;
    let dir = voices_dir
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .ok_or_else(|| TtsError::UnknownVoice(voice_id.to_owned()))?;

    let anchor = load_custom_anchor_wav(&dir, voice_id)?;
    if anchor.content_digest() != expected_digest {
        return Err(TtsError::InvalidModel(format!(
            "anchor WAV changed on disk for {voice_id}"
        )));
    }
    let patches = compile_anchor_wav_to_v2_patches(
        cache_dir,
        container,
        &eng.dims,
        ar_pool,
        encode_gate,
        &anchor,
        cancel,
    )?;
    let embeds = eng.preencode_prompt_patches(ar_pool, &patches, perf_hint, cancel)?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    let vp = VoxCpmVoicePrompt {
        origin: anchor.meta.origin,
        prompt_text: String::new(),
        prompt_patches: patches,
        cached_feat_embeds: Some(embeds),
        encoder_normalized: true,
    };
    // Hold `custom_digests` read lock across cancel/digest check + L1 publish so concurrent
    // `delete_custom_voice` or `set_voices_dir` (which holds `custom_digests` write lock while
    // updating `shared`) can never have a stale compile resurrect a deleted/replaced voice.
    let digests = custom_digests.read().unwrap_or_else(|e| e.into_inner());
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if digests.get(voice_id).copied() == Some(expected_digest) {
        shared.set_prompt(voice_id, vp.clone());
        if let Some(snap) = shared.get_prompt_snapshot(voice_id) {
            return Ok(snap);
        }
    }
    Ok((0, vp))
}

/// Core implementation of text-designed Voice Design anchor creation (fail-fast, encoder-rebuildable).
/// Resolves a verified 48 kHz waveform from `control_prompt`, persists it as a canonical
/// `.wav` anchor, caches its L2 `.vcache`, and publishes L1.
#[allow(clippy::too_many_arguments)]
pub(super) fn create_voice_from_style_impl<F>(
    is_v2: bool,
    has_audio_encoder: bool,
    sample_rate: u32,
    patch_size: usize,
    feat_dim: usize,
    cache_dir: &Path,
    model_fp: &[u8; 16],
    builtin_voices: &[VoiceInfo],
    shared: &VoxCpmSharedCache,
    voices_dir: &std::sync::RwLock<Option<PathBuf>>,
    custom_voices: &std::sync::RwLock<Vec<StoredVoiceMeta>>,
    custom_digests: &std::sync::RwLock<HashMap<String, [u8; 16]>>,
    custom_voice_lock: &std::sync::Mutex<()>,
    display_name: &str,
    control_prompt: &str,
    language_tag: Option<&str>,
    cancel: &CancelToken,
    synthesize_cold: F,
) -> Result<StoredVoiceMeta, TtsError>
where
    F: FnOnce(
        &VoiceInfo,
        &str,
        &CancelToken,
    ) -> Result<(Vec<Vec<f32>>, Vec<i16>, Option<Vec<f32>>, bool), TtsError>,
{
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if !is_v2 || !has_audio_encoder {
        return Err(TtsError::InvalidModel(
            "voice design anchor creation requires VoxCPM2 with AudioVAE encoder weights".into(),
        ));
    }
    let clean_name = sanitize_voice_display_name(display_name)
        .ok_or_else(|| TtsError::InvalidArgument("display_name must not be empty".into()))?;
    let clean_control = crate::style::sanitize_control_prompt(control_prompt)
        .ok_or_else(|| TtsError::InvalidArgument("control_prompt must not be empty".into()))?;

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
    let pd = patch_size
        .checked_mul(feat_dim)
        .filter(|&n| n > 0)
        .ok_or_else(|| TtsError::InvalidArgument("invalid patch dimensions".into()))?;

    let (patches, pcm_i16, cached_feat_embeds, stopped) =
        synthesize_cold(base_voice, &clean_control, cancel)?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if patches.len() < MIN_BUILTIN_ANCHOR_PATCHES
        || patches.len() > VOXCPM2_REF_PREFIX_MAX_PATCHES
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
    let transcript = stopped.then(|| AnchorTranscript {
        text: canonical_anchor_text(base_voice),
        language_tag: lang.clone(),
        confirmed: true,
    });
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
        || dir.join(format!("{voice_id}.{ANCHOR_WAV_EXTENSION}")).exists()
    {
        voice_id = generate_custom_voice_id();
    }
    let meta = StoredVoiceMeta {
        schema_version: ANCHOR_SCHEMA_VERSION,
        origin: AnchorOrigin::Designed,
        voice_id: voice_id.clone(),
        display_name: clean_name,
        language_tag: lang,
        preview_text,
        created_at_ms: now_epoch_ms(),
        transcript,
    };
    let anchor = VoiceAnchor {
        meta: meta.clone(),
        sample_rate,
        pcm_i16,
    };
    let digest = anchor.content_digest();
    save_anchor_wav_atomic(dir, &anchor)?;
    drop(voices_dir_guard);

    save_vcache(cache_dir, model_fp, &digest, patch_size, feat_dim, &patches);
    shared.set_prompt(
        &voice_id,
        VoxCpmVoicePrompt {
            origin: AnchorOrigin::Designed,
            prompt_text: String::new(),
            prompt_patches: patches,
            cached_feat_embeds,
            encoder_normalized: true,
        },
    );
    custom_digests
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(voice_id, digest);
    customs.push(meta.clone());

    diagnostics::log(|| {
        format!(
            "stage=voice_design_anchor voice={} patches={patch_count}",
            meta.voice_id
        )
    });
    Ok(meta)
}

/// Warm L1 from L2 `.vcache` for any persisted built-in anchor WAVs (`<dir>/anchors/<voice_id>.wav`).
/// Cache misses stay empty and compile lazily on first use in `ensure_builtin_prompt_locked`.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_builtin_anchors_into_cache(
    dir: &Path,
    cache_dir: &Path,
    model_fp: &[u8; 16],
    builtin_voices: &[VoiceInfo],
    shared: &VoxCpmSharedCache,
    patch_size: usize,
    feat_dim: usize,
    is_v2: bool,
) -> usize {
    if !is_v2 {
        return 0;
    }
    let mut loaded_count = 0usize;
    for voice in builtin_voices {
        if !is_valid_builtin_anchor_id(&voice.voice_id) {
            continue;
        }
        let Ok(Some(anchor)) = load_builtin_anchor_wav(dir, &voice.voice_id) else {
            // Built-in anchor was removed or replaced by an invalid file: drop stale L1 entry.
            shared.remove_prompt(&voice.voice_id);
            continue;
        };
        let digest = anchor.content_digest();
        let Some(patches) = load_vcache(cache_dir, model_fp, &digest, patch_size, feat_dim) else {
            // Anchor changed or L2 cache missed: evict any stale L1 so next synthesis rebuilds cleanly.
            shared.remove_prompt(&voice.voice_id);
            continue;
        };
        let patch_count = patches.len();
        let already_same = shared
            .get_prompt_snapshot(&voice.voice_id)
            .is_some_and(|(_, cur)| cur.prompt_patches == patches && cur.prompt_text.is_empty());
        if !already_same {
            shared.set_prompt(
                &voice.voice_id,
                VoxCpmVoicePrompt {
                    origin: match anchor.meta.origin {
                        AnchorOrigin::Unknown => AnchorOrigin::Bundled,
                        known => known,
                    },
                    prompt_text: String::new(),
                    prompt_patches: patches,
                    cached_feat_embeds: None,
                    encoder_normalized: true,
                },
            );
        }
        loaded_count += 1;
        diagnostics::log(|| {
            format!(
                "stage=builtin_anchor_loaded voice={} patches={patch_count} reused={already_same}",
                voice.voice_id
            )
        });
    }
    loaded_count
}

/// Index persisted custom anchor WAVs (`<dir>/custom_*.wav`) into `custom_voices`/`custom_digests`
/// and warm L1 from any existing L2 `.vcache` hits (L2 misses compile lazily on first synthesis).
#[allow(clippy::too_many_arguments)]
pub(super) fn load_custom_voices_into_cache(
    dir: &Path,
    cache_dir: &Path,
    model_fp: &[u8; 16],
    builtin_voices: &[VoiceInfo],
    shared: &VoxCpmSharedCache,
    custom_voices: &std::sync::RwLock<Vec<StoredVoiceMeta>>,
    custom_digests: &std::sync::RwLock<HashMap<String, [u8; 16]>>,
    patch_size: usize,
    feat_dim: usize,
) -> usize {
    let loaded = load_all_custom_anchor_metas(dir);
    let mut customs = custom_voices.write().unwrap_or_else(|e| e.into_inner());
    let mut digests = custom_digests.write().unwrap_or_else(|e| e.into_inner());
    for old in customs.iter() {
        shared.remove_prompt(&old.voice_id);
    }
    customs.clear();
    digests.clear();
    for (meta, digest) in loaded {
        if builtin_voices.iter().any(|v| v.voice_id == meta.voice_id) {
            continue;
        }
        if customs.len() >= MAX_CUSTOM_VOICES {
            break;
        }
        if let Some(patches) = load_vcache(cache_dir, model_fp, &digest, patch_size, feat_dim) {
            shared.set_prompt(
                &meta.voice_id,
                VoxCpmVoicePrompt {
                    origin: meta.origin,
                    prompt_text: String::new(),
                    prompt_patches: patches,
                    cached_feat_embeds: None,
                    encoder_normalized: true,
                },
            );
        }
        digests.insert(meta.voice_id.clone(), digest);
        customs.push(meta);
    }
    customs.len()
}

impl VoxCpm15Pipeline {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enroll_pcm_anchor(
        &self,
        display_name: &str,
        pcm_i16: &[i16],
        sample_rate: u32,
        language_tag: Option<&str>,
        origin: AnchorOrigin,
        transcript: Option<AnchorTranscript>,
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
        if !is_supported_anchor_sample_rate(sample_rate) {
            return Err(TtsError::InvalidArgument(format!(
                "unsupported anchor sample rate: {sample_rate} Hz (expected 16000/24000/44100/48000)"
            )));
        }
        let max_anchor_samples = (sample_rate as usize).saturating_mul(MAX_ANCHOR_DURATION_SECS);
        let anchor_pcm_slice = &pcm_i16[..pcm_i16.len().min(max_anchor_samples)];
        let patch_samples = dims.patch_size * dims.encoder_hop_length;
        let (clean_pcm, ref_stats) = preprocess_reference_pcm16(
            anchor_pcm_slice,
            sample_rate,
            dims.encode_sample_rate,
            patch_samples,
            VOXCPM2_REF_PREFIX_MAX_PATCHES,
        )?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        let container = {
            let cur = self.prepared.read().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&cur.borrow_owner().0)
        };
        let t_enc = Instant::now();
        let _enc_guard = self.encode_gate.lock_cancellable(cancel)?;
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
        drop(_enc_guard);
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
        if patches.len() < crate::ref_audio::MIN_REF_PATCHES {
            return Err(TtsError::InvalidArgument(
                "encoded reference audio produced too few acoustic patches".into(),
            ));
        }
        canonicalize_patches_f16(&mut patches);
        diagnostics::log(|| {
            format!(
                "stage=voice_enroll origin={origin:?} patches={} in={:.2}s trimmed={:.2}s out={:.2}s gain={:.2} enc_ms={:.1}",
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
        let mut voice_id = generate_custom_voice_id();
        while customs.iter().any(|v| v.voice_id == voice_id)
            || self.voices.iter().any(|v| v.voice_id == voice_id)
            || voices_dir_guard
                .as_ref()
                .is_some_and(|dir| dir.join(format!("{voice_id}.{ANCHOR_WAV_EXTENSION}")).exists())
        {
            voice_id = generate_custom_voice_id();
        }
        let meta = StoredVoiceMeta {
            schema_version: ANCHOR_SCHEMA_VERSION,
            origin,
            voice_id: voice_id.clone(),
            display_name: clean_name,
            language_tag: lang,
            preview_text,
            created_at_ms: now_epoch_ms(),
            transcript,
        };
        let anchor = VoiceAnchor {
            meta: meta.clone(),
            sample_rate,
            pcm_i16: anchor_pcm_slice.to_vec(),
        };
        let digest = anchor.content_digest();
        if let Some(dir) = voices_dir_guard.as_ref() {
            save_anchor_wav_atomic(dir, &anchor)?;
        }
        drop(voices_dir_guard);
        save_vcache(
            &self.cache_dir,
            &container.model_fingerprint,
            &digest,
            dims.patch_size,
            dims.feat_dim,
            &patches,
        );
        // Lock order: custom_digests -> shared.prompts.
        let mut digests = self
            .custom_digests
            .write()
            .unwrap_or_else(|e| e.into_inner());
        digests.insert(voice_id.clone(), digest);
        self.shared.set_prompt(
            &voice_id,
            VoxCpmVoicePrompt {
                origin,
                prompt_text: String::new(),
                prompt_patches: patches,
                cached_feat_embeds: None,
                encoder_normalized: true,
            },
        );
        customs.push(meta.clone());
        Ok(meta)
    }

    pub(super) fn set_voices_dir_impl(&self, dir: &Path) -> Result<(), TtsError> {
        let _guard = self
            .custom_voice_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _anchor_guard = self.builtin_anchor_lock.lock_blocking();
        std::fs::create_dir_all(dir)
            .map_err(|e| TtsError::Internal(format!("create voices dir failed: {e}")))?;
        *self.voices_dir.write().unwrap_or_else(|e| e.into_inner()) = Some(dir.to_path_buf());

        let model_fp = {
            let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
            guard.borrow_owner().0.model_fingerprint
        };
        load_builtin_anchors_into_cache(
            dir,
            &self.cache_dir,
            &model_fp,
            &self.voices,
            &self.shared,
            self.load_stats.dims.patch_size,
            self.load_stats.dims.feat_dim,
            self.load_stats.dims.is_v2,
        );

        if !self.load_stats.dims.is_v2 || !self.has_audio_encoder {
            let mut customs = self.custom_voices.write().unwrap_or_else(|e| e.into_inner());
            let mut digests = self.custom_digests.write().unwrap_or_else(|e| e.into_inner());
            for old in customs.iter() {
                self.shared.remove_prompt(&old.voice_id);
            }
            customs.clear();
            digests.clear();
            return Ok(());
        }
        load_custom_voices_into_cache(
            dir,
            &self.cache_dir,
            &model_fp,
            &self.voices,
            &self.shared,
            &self.custom_voices,
            &self.custom_digests,
            self.load_stats.dims.patch_size,
            self.load_stats.dims.feat_dim,
        );
        Ok(())
    }

    pub(super) fn import_anchor_wav_impl(
        &self,
        wav_bytes: &[u8],
        display_name_override: Option<&str>,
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
        if wav_bytes.is_empty() || wav_bytes.len() > MAX_ANCHOR_WAV_BYTES {
            return Err(TtsError::InvalidArgument(format!(
                "anchor WAV size must be 1..={MAX_ANCHOR_WAV_BYTES} bytes"
            )));
        }
        let (sample_rate, pcm_i16, opt_meta) = decode_external_anchor_wav(wav_bytes)?;
        let display_name = display_name_override
            .and_then(sanitize_voice_display_name)
            .or_else(|| {
                opt_meta
                    .as_ref()
                    .and_then(|m| sanitize_voice_display_name(&m.display_name))
            })
            .unwrap_or_else(|| "导入音色".to_owned());
        let language_tag = opt_meta.as_ref().map(|m| m.language_tag.clone());
        let transcript = opt_meta.and_then(|m| m.transcript);
        self.enroll_pcm_anchor(
            &display_name,
            &pcm_i16,
            sample_rate,
            language_tag.as_deref(),
            AnchorOrigin::Imported,
            transcript,
            cancel,
        )
    }

    pub(super) fn export_anchor_wav_impl(
        &self,
        voice_id: &str,
        include_transcript: bool,
    ) -> Result<Vec<u8>, TtsError> {
        if !is_valid_custom_voice_id(voice_id) {
            return Err(TtsError::InvalidArgument(format!(
                "cannot export non-custom voice_id: {voice_id}"
            )));
        }
        let dir = self
            .voices_dir
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| TtsError::UnknownVoice(voice_id.to_owned()))?;
        let anchor = load_custom_anchor_wav(&dir, voice_id)?;
        encode_shareable_anchor_wav(&anchor, include_transcript)
    }

    pub(super) fn create_voice_from_style_entry(
        &self,
        display_name: &str,
        control_prompt: &str,
        language_tag: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<StoredVoiceMeta, TtsError> {
        let dims = &self.load_stats.dims;
        let model_fp = {
            let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
            guard.borrow_owner().0.model_fingerprint
        };
        let mut reused_cache_entry: Option<(String, u64)> = None;
        let meta = create_voice_from_style_impl(
            dims.is_v2,
            self.has_audio_encoder,
            dims.sample_rate,
            dims.patch_size,
            dims.feat_dim,
            &self.cache_dir,
            &model_fp,
            &self.voices,
            &self.shared,
            &self.voices_dir,
            &self.custom_voices,
            &self.custom_digests,
            &self.custom_voice_lock,
            display_name,
            control_prompt,
            language_tag,
            cancel,
            |base_voice, clean_control, cancel| {
                let key = prompt_cache_key(&base_voice.voice_id, false, Some(clean_control));
                if let Some((version, prompt, pcm, stopped)) = self.shared.cached_design(&key) {
                    reused_cache_entry = Some((key, version));
                    return Ok((prompt.prompt_patches, pcm, prompt.cached_feat_embeds, stopped));
                }
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                let status = self
                    .thermal_status
                    .clone()
                    .unwrap_or_else(|| Arc::new(AtomicU8::new(ThermalLevel::None as u8)));
                let permit_deadline = Instant::now()
                    + std::time::Duration::from_millis(STYLE_ANCHOR_PERMIT_WAIT_MS);
                let _permit = acquire_style_anchor_permit(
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
                )?;
                let _anchor_guard = self.builtin_anchor_lock.lock_cancellable(cancel)?;
                if let Some((version, prompt, pcm, stopped)) = self.shared.cached_design(&key) {
                    reused_cache_entry = Some((key, version));
                    return Ok((prompt.prompt_patches, pcm, prompt.cached_feat_embeds, stopped));
                }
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
                    thermal::select_ar_threads_for_batch(&self.profile, lvl, 2)
                } else {
                    thermal::select_thermal_threads(&self.profile, lvl).0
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
                let (prompt, audio) = prepare_design_anchor(
                    base_voice,
                    clean_control,
                    container,
                    self.has_audio_encoder,
                    eng,
                    &ar_pool,
                    &self.encode_gate,
                    perf_hint,
                    &status,
                    cancel,
                )?;
                let (pcm, stopped) = audio.ok_or_else(|| {
                    TtsError::Internal("voice design requires verified audio".into())
                })?;
                Ok((prompt.prompt_patches, pcm, prompt.cached_feat_embeds, stopped))
            },
        )?;
        if let Some((key, version)) = reused_cache_entry {
            self.shared.remove_design_if_version(&key, version);
        }
        Ok(meta)
    }

    pub(super) fn delete_custom_voice_impl(&self, voice_id: &str) -> Result<bool, TtsError> {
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
        let removed_disk = if let Some(dir) = self
            .voices_dir
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            delete_anchor_wav(dir, voice_id)?
        } else {
            false
        };
        let before = customs.len();
        customs.retain(|v| v.voice_id != voice_id);
        let removed_mem = customs.len() != before;
        let mut digests = self
            .custom_digests
            .write()
            .unwrap_or_else(|e| e.into_inner());
        digests.remove(voice_id);
        self.shared.remove_prompt(voice_id);
        Ok(removed_mem || removed_disk)
    }

    pub(super) fn rename_custom_voice_impl(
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
            let mut anchor = load_custom_anchor_wav(dir, voice_id)?;
            anchor.meta.display_name = updated_meta.display_name.clone();
            save_anchor_wav_atomic(dir, &anchor)?;
        }
        *entry = updated_meta.clone();
        Ok(updated_meta)
    }
}
