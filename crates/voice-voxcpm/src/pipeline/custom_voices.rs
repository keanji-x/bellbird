//! Custom voice anchor enrollment, WAV import/export, Voice Design persistence, and cache loading.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Instant;

use voice_contract::{CancelToken, ThermalLevel, TtsError, VoiceInfo};
use voice_hal::{ClusterRole, ClusterThreadPool};

use super::anchor::{
    canonical_anchor_text, prepare_design_anchor, ColdAnchorEnv, CANONICAL_BUILTIN_ANCHOR_TEXT,
    MIN_BUILTIN_ANCHOR_PATCHES,
};
use super::resident::{
    acquire_style_anchor_permit, ensure_prompt_embeds_cached, recover_prepared_resident,
    BuiltinAnchorGate, EmbedCacheCtx, ResidentRecoveryCtx, STYLE_ANCHOR_PERMIT_POLL_MS,
    STYLE_ANCHOR_PERMIT_WAIT_MS,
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
use voice_runtime::stream::{worker_permit_signal, WorkerPermit};
use voice_runtime::thermal;
use voice_models::ref_audio::{
    preprocess_reference_pcm16_with_options, RefAudioOptions, MAX_INPUT_SAMPLE_RATE,
    MIN_INPUT_SAMPLE_RATE,
};
use voice_models::voice_store::{
    decode_external_anchor_wav, default_preview_text_for_lang, delete_anchor_wav,
    encode_shareable_anchor_wav, generate_custom_voice_id, is_supported_anchor_sample_rate,
    is_valid_builtin_anchor_id, is_valid_custom_voice_id, load_all_custom_anchor_metas,
    load_builtin_anchor_wav, load_custom_anchor_wav, now_epoch_ms, sanitize_voice_display_name,
    save_anchor_wav_atomic, AnchorOrigin, AnchorTranscript, StoredVoiceMeta, VoiceAnchor,
    ANCHOR_SCHEMA_VERSION, ANCHOR_WAV_EXTENSION, MAX_ANCHOR_DURATION_SECS, MAX_ANCHOR_WAV_BYTES,
    MAX_CUSTOM_VOICES,
};

const CANONICAL_ANCHOR_SAMPLE_RATE: u32 = 48_000;

/// Only apply RNNoise denoising to external user-provided anchors (`Cloned` / `Imported`).
/// Built-in, cold-generated, and text-designed anchors stay clean with zero cold-start overhead.
pub(super) fn should_denoise_anchor_origin(origin: AnchorOrigin) -> bool {
    matches!(origin, AnchorOrigin::Cloned | AnchorOrigin::Imported)
}

/// Canonicalize incoming anchor PCM16 to a durable anchor sample rate (`16/24/44.1/48 kHz`).
/// Supported rates pass through losslessly with zero transcode. Non-standard rates within
/// `8_000..=192_000 Hz` (e.g. `22_050` or `32_000 Hz` video tracks) are capped to
/// `MAX_ANCHOR_DURATION_SECS` before and after resampling to `48_000 Hz` so filter tails never
/// exceed durable WAV duration bounds.
pub(super) fn canonicalize_anchor_pcm_for_storage(
    pcm_i16: &[i16],
    sample_rate: u32,
) -> Result<(u32, Vec<i16>), TtsError> {
    if is_supported_anchor_sample_rate(sample_rate) {
        let max_samples = (sample_rate as usize).saturating_mul(MAX_ANCHOR_DURATION_SECS);
        return Ok((
            sample_rate,
            pcm_i16[..pcm_i16.len().min(max_samples)].to_vec(),
        ));
    }
    if !(MIN_INPUT_SAMPLE_RATE..=MAX_INPUT_SAMPLE_RATE).contains(&sample_rate) {
        return Err(TtsError::InvalidArgument(format!(
            "unsupported anchor sample rate: {sample_rate} Hz (expected {MIN_INPUT_SAMPLE_RATE}..={MAX_INPUT_SAMPLE_RATE})"
        )));
    }
    let max_in_samples = (sample_rate as usize).saturating_mul(MAX_ANCHOR_DURATION_SECS);
    let capped_in = &pcm_i16[..pcm_i16.len().min(max_in_samples)];
    let mono: Vec<f32> = capped_in
        .iter()
        .map(|&s| f32::from(s) / 32768.0)
        .collect();
    let mut rs = voice_dsp::StreamingResampler::new(sample_rate, CANONICAL_ANCHOR_SAMPLE_RATE);
    let mut out_f32 = rs.push(&mono, false);
    out_f32.extend_from_slice(&rs.push(&[], true));
    let max_out_samples =
        (CANONICAL_ANCHOR_SAMPLE_RATE as usize).saturating_mul(MAX_ANCHOR_DURATION_SECS);
    out_f32.truncate(max_out_samples);
    let out_i16 = out_f32
        .into_iter()
        .map(|v| {
            let c = if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            (c * 32767.0).round().clamp(-32768.0, 32767.0) as i16
        })
        .collect();
    Ok((CANONICAL_ANCHOR_SAMPLE_RATE, out_i16))
}

/// Borrowed execution context for [`compile_anchor_wav_to_v2_patches`].
pub(super) struct AnchorEncodeCtx<'a> {
    pub(super) cache_dir: &'a Path,
    pub(super) container: &'a QttsContainer,
    pub(super) dims: &'a VoxCpm15Dims,
    pub(super) pool: &'a ClusterThreadPool,
    pub(super) encode_gate: &'a BuiltinAnchorGate,
}

/// Compile a canonical anchor WAV into VoxCPM2 `f16` prompt patches via L2 `.vcache` -> `AudioVaeEncoder`.
pub(super) fn compile_anchor_wav_to_v2_patches(
    ctx: &AnchorEncodeCtx<'_>,
    anchor: &VoiceAnchor,
    cancel: &CancelToken,
) -> Result<Vec<Vec<f32>>, TtsError> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    let digest = anchor.content_digest();
    let denoise = should_denoise_anchor_origin(anchor.meta.origin);
    if let Some(cached) = load_vcache(
        ctx.cache_dir,
        &ctx.container.model_fingerprint,
        &digest,
        ctx.dims.patch_size,
        ctx.dims.feat_dim,
        denoise,
    ) {
        return Ok(cached);
    }
    let _enc_guard = ctx.encode_gate.lock_cancellable(cancel)?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if let Some(cached) = load_vcache(
        ctx.cache_dir,
        &ctx.container.model_fingerprint,
        &digest,
        ctx.dims.patch_size,
        ctx.dims.feat_dim,
        denoise,
    ) {
        return Ok(cached);
    }
    let patch_samples = ctx.dims.patch_size * ctx.dims.encoder_hop_length;
    let (clean_pcm, _) = preprocess_reference_pcm16_with_options(
        &anchor.pcm_i16,
        anchor.sample_rate,
        ctx.dims.encode_sample_rate,
        patch_samples,
        VOXCPM2_REF_PREFIX_MAX_PATCHES,
        RefAudioOptions { denoise },
    )?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    let encoder = AudioVaeEncoder::load(ctx.container, ctx.dims)?;
    let mut patches = encoder.encode_patches(ctx.pool, &clean_pcm, ctx.dims.patch_size, cancel)?;
    drop(encoder);
    if patches.len() < voice_models::ref_audio::MIN_REF_PATCHES {
        return Err(TtsError::InvalidArgument(
            "encoded reference audio produced too few acoustic patches".into(),
        ));
    }
    canonicalize_patches_f16(&mut patches);
    save_vcache(
        ctx.cache_dir,
        &ctx.container.model_fingerprint,
        &digest,
        ctx.dims.patch_size,
        ctx.dims.feat_dim,
        denoise,
        &patches,
    );
    Ok(patches)
}

/// Borrowed execution context for [`resolve_custom_voice_prompt`].
pub(super) struct CustomVoiceResolveCtx<'a, 'b> {
    pub(super) cache_dir: &'a Path,
    pub(super) container: &'a QttsContainer,
    pub(super) has_audio_encoder: bool,
    pub(super) eng: &'a VoxCpm15Engine<'b>,
    pub(super) ar_pool: &'a ClusterThreadPool,
    pub(super) shared: &'a VoxCpmSharedCache,
    pub(super) voices_dir: &'a std::sync::RwLock<Option<PathBuf>>,
    pub(super) custom_digests: &'a std::sync::RwLock<HashMap<String, [u8; 16]>>,
    pub(super) encode_gate: &'a BuiltinAnchorGate,
    pub(super) perf_hint: PerfHint,
}

/// Lazily resolve a known custom voice prompt from L1 -> L2 `.vcache` -> anchor WAV (shared by B=1 & B=4).
pub(super) fn resolve_custom_voice_prompt(
    voice_id: &str,
    ctx: &CustomVoiceResolveCtx<'_, '_>,
    cancel: &CancelToken,
) -> Result<(u64, VoxCpmVoicePrompt), TtsError> {
    if let Some((ver, mut prompt)) = ctx.shared.get_prompt_snapshot(voice_id) {
        ensure_prompt_embeds_cached(
            voice_id,
            ver,
            &mut prompt,
            &EmbedCacheCtx {
                eng: ctx.eng,
                ar_pool: ctx.ar_pool,
                shared: ctx.shared,
                perf_hint: ctx.perf_hint,
            },
            cancel,
        )?;
        return Ok((ver, prompt));
    }
    if !ctx.has_audio_encoder {
        return Err(TtsError::InvalidModel(
            "active VoxCPM model does not support external voice anchors".into(),
        ));
    }
    let expected_digest = ctx
        .custom_digests
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(voice_id)
        .copied()
        .ok_or_else(|| TtsError::UnknownVoice(voice_id.to_owned()))?;
    let dir = ctx
        .voices_dir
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
        &AnchorEncodeCtx {
            cache_dir: ctx.cache_dir,
            container: ctx.container,
            dims: &ctx.eng.dims,
            pool: ctx.ar_pool,
            encode_gate: ctx.encode_gate,
        },
        &anchor,
        cancel,
    )?;
    let embeds = ctx
        .eng
        .preencode_prompt_patches(ctx.ar_pool, &patches, ctx.perf_hint, cancel)?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    let vp = VoxCpmVoicePrompt {
        origin: anchor.meta.origin,
        prompt_text: String::new(),
        prompt_patches: patches,
        cached_feat_embeds: Some(embeds),
    };
    // Hold `custom_digests` read lock across cancel/digest check + L1 publish so concurrent
    // `delete_custom_voice` or `set_voices_dir` (which holds `custom_digests` write lock while
    // updating `shared`) can never have a stale compile resurrect a deleted/replaced voice.
    let digests = ctx
        .custom_digests
        .read()
        .unwrap_or_else(|e| e.into_inner());
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if digests.get(voice_id).copied() == Some(expected_digest) {
        ctx.shared.set_prompt(voice_id, vp.clone());
        if let Some(snap) = ctx.shared.get_prompt_snapshot(voice_id) {
            return Ok(snap);
        }
    }
    Ok((0, vp))
}

/// Shared voice-store state for creating designed voice anchors.
pub(super) struct VoiceStoreEnv<'a> {
    pub(super) has_audio_encoder: bool,
    pub(super) sample_rate: u32,
    pub(super) patch_size: usize,
    pub(super) feat_dim: usize,
    pub(super) cache_dir: &'a Path,
    pub(super) model_fp: &'a [u8; 16],
    pub(super) builtin_voices: &'a [VoiceInfo],
    pub(super) shared: &'a VoxCpmSharedCache,
    pub(super) voices_dir: &'a std::sync::RwLock<Option<PathBuf>>,
    pub(super) custom_voices: &'a std::sync::RwLock<Vec<StoredVoiceMeta>>,
    pub(super) custom_digests: &'a std::sync::RwLock<HashMap<String, [u8; 16]>>,
    pub(super) custom_voice_lock: &'a std::sync::Mutex<()>,
}

/// User request fields for [`create_voice_from_style_impl`].
pub(super) struct DesignedVoiceReq<'a> {
    pub(super) display_name: &'a str,
    pub(super) control_prompt: &'a str,
    pub(super) language_tag: Option<&'a str>,
}

/// Core implementation of text-designed Voice Design anchor creation (fail-fast, encoder-rebuildable).
/// Resolves a verified 48 kHz waveform from `control_prompt`, persists it as a canonical
/// `.wav` anchor, caches its L2 `.vcache`, and publishes L1.
pub(super) fn create_voice_from_style_impl<F>(
    env: &VoiceStoreEnv<'_>,
    req: &DesignedVoiceReq<'_>,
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
    let VoiceStoreEnv {
        has_audio_encoder,
        sample_rate,
        patch_size,
        feat_dim,
        cache_dir,
        model_fp,
        builtin_voices,
        shared,
        voices_dir,
        custom_voices,
        custom_digests,
        custom_voice_lock,
    } = *env;
    let DesignedVoiceReq {
        display_name,
        control_prompt,
        language_tag,
    } = *req;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if !has_audio_encoder {
        return Err(TtsError::InvalidModel(
            "voice design anchor creation requires VoxCPM2 with AudioVAE encoder weights".into(),
        ));
    }
    let clean_name = sanitize_voice_display_name(display_name)
        .ok_or_else(|| TtsError::InvalidArgument("display_name must not be empty".into()))?;
    let clean_control = voice_models::style::sanitize_control_prompt(control_prompt)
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

    save_vcache(
        cache_dir,
        model_fp,
        &digest,
        patch_size,
        feat_dim,
        should_denoise_anchor_origin(meta.origin),
        &patches,
    );
    shared.set_prompt(
        &voice_id,
        VoxCpmVoicePrompt {
            origin: AnchorOrigin::Designed,
            prompt_text: String::new(),
            prompt_patches: patches,
            cached_feat_embeds,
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

/// Shared anchor L2 cache environment for built-in and custom voice directory reloads.
pub(super) struct AnchorCacheEnv<'a> {
    pub(super) cache_dir: &'a Path,
    pub(super) model_fp: &'a [u8; 16],
    pub(super) builtin_voices: &'a [VoiceInfo],
    pub(super) shared: &'a VoxCpmSharedCache,
    pub(super) patch_size: usize,
    pub(super) feat_dim: usize,
}

/// Warm L1 from L2 `.vcache` for any persisted built-in anchor WAVs (`<dir>/anchors/<voice_id>.wav`).
/// Cache misses stay empty and compile lazily on first use in `ensure_builtin_prompt_locked`.
pub(super) fn load_builtin_anchors_into_cache(dir: &Path, env: &AnchorCacheEnv<'_>) -> usize {
    let mut loaded_count = 0usize;
    for voice in env.builtin_voices {
        if !is_valid_builtin_anchor_id(&voice.voice_id) {
            continue;
        }
        let Ok(Some(anchor)) = load_builtin_anchor_wav(dir, &voice.voice_id) else {
            // Built-in anchor was removed or replaced by an invalid file: drop stale L1 entry.
            env.shared.remove_prompt(&voice.voice_id);
            continue;
        };
        let digest = anchor.content_digest();
        let origin = match anchor.meta.origin {
            AnchorOrigin::Unknown => AnchorOrigin::Bundled,
            known => known,
        };
        let Some(patches) = load_vcache(
            env.cache_dir,
            env.model_fp,
            &digest,
            env.patch_size,
            env.feat_dim,
            should_denoise_anchor_origin(origin),
        ) else {
            // Anchor changed or L2 cache missed: evict any stale L1 so next synthesis rebuilds cleanly.
            env.shared.remove_prompt(&voice.voice_id);
            continue;
        };
        let patch_count = patches.len();
        let already_same = env
            .shared
            .get_prompt_snapshot(&voice.voice_id)
            .is_some_and(|(_, cur)| cur.prompt_patches == patches && cur.prompt_text.is_empty());
        if !already_same {
            env.shared.set_prompt(
                &voice.voice_id,
                VoxCpmVoicePrompt {
                    origin,
                    prompt_text: String::new(),
                    prompt_patches: patches,
                    cached_feat_embeds: None,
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
pub(super) fn load_custom_voices_into_cache(
    dir: &Path,
    env: &AnchorCacheEnv<'_>,
    custom_voices: &std::sync::RwLock<Vec<StoredVoiceMeta>>,
    custom_digests: &std::sync::RwLock<HashMap<String, [u8; 16]>>,
) -> usize {
    let loaded = load_all_custom_anchor_metas(dir);
    let mut customs = custom_voices.write().unwrap_or_else(|e| e.into_inner());
    let mut digests = custom_digests.write().unwrap_or_else(|e| e.into_inner());
    for old in customs.iter() {
        env.shared.remove_prompt(&old.voice_id);
    }
    customs.clear();
    digests.clear();
    for (meta, digest) in loaded {
        if env.builtin_voices.iter().any(|v| v.voice_id == meta.voice_id) {
            continue;
        }
        if customs.len() >= MAX_CUSTOM_VOICES {
            break;
        }
        if let Some(patches) = load_vcache(
            env.cache_dir,
            env.model_fp,
            &digest,
            env.patch_size,
            env.feat_dim,
            should_denoise_anchor_origin(meta.origin),
        ) {
            env.shared.set_prompt(
                &meta.voice_id,
                VoxCpmVoicePrompt {
                    origin: meta.origin,
                    prompt_text: String::new(),
                    prompt_patches: patches,
                    cached_feat_embeds: None,
                },
            );
        }
        digests.insert(meta.voice_id.clone(), digest);
        customs.push(meta);
    }
    customs.len()
}

/// Input parameters for [`VoxCpm15Pipeline::enroll_pcm_anchor`].
pub(super) struct EnrollPcmRequest<'a> {
    pub(super) display_name: &'a str,
    pub(super) pcm_i16: &'a [i16],
    pub(super) sample_rate: u32,
    pub(super) language_tag: Option<&'a str>,
    pub(super) origin: AnchorOrigin,
    pub(super) transcript: Option<AnchorTranscript>,
}

impl VoxCpm15Pipeline {
    pub(super) fn enroll_pcm_anchor(
        &self,
        req: EnrollPcmRequest<'_>,
        cancel: &CancelToken,
    ) -> Result<StoredVoiceMeta, TtsError> {
        let EnrollPcmRequest {
            display_name,
            pcm_i16,
            sample_rate,
            language_tag,
            origin,
            transcript,
        } = req;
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
        let (store_sample_rate, store_pcm_i16) =
            canonicalize_anchor_pcm_for_storage(pcm_i16, sample_rate)?;
        let patch_samples = dims.patch_size * dims.encoder_hop_length;
        let denoise = should_denoise_anchor_origin(origin);
        let (clean_pcm, ref_stats) = preprocess_reference_pcm16_with_options(
            &store_pcm_i16,
            store_sample_rate,
            dims.encode_sample_rate,
            patch_samples,
            VOXCPM2_REF_PREFIX_MAX_PATCHES,
            RefAudioOptions { denoise },
        )?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        let container = Arc::clone(&self.container);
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
        if patches.len() < voice_models::ref_audio::MIN_REF_PATCHES {
            return Err(TtsError::InvalidArgument(
                "encoded reference audio produced too few acoustic patches".into(),
            ));
        }
        canonicalize_patches_f16(&mut patches);
        diagnostics::log(|| {
            let snr_str = ref_stats
                .estimated_snr_db
                .map_or_else(|| "none".to_owned(), |v| format!("{v:.1}"));
            format!(
                "stage=voice_enroll origin={origin:?} patches={} in={:.2}s trimmed={:.2}s out={:.2}s gain={:.2} denoised={} snr_db={snr_str} enc_ms={:.1}",
                patches.len(),
                ref_stats.input_secs,
                ref_stats.trimmed_secs,
                ref_stats.output_secs,
                ref_stats.gain_applied,
                ref_stats.denoised,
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
            sample_rate: store_sample_rate,
            pcm_i16: store_pcm_i16,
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
            denoise,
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

        let model_fp = self.container.model_fingerprint;
        let cache_env = AnchorCacheEnv {
            cache_dir: &self.cache_dir,
            model_fp: &model_fp,
            builtin_voices: &self.voices,
            shared: &self.shared,
            patch_size: self.load_stats.dims.patch_size,
            feat_dim: self.load_stats.dims.feat_dim,
        };
        load_builtin_anchors_into_cache(dir, &cache_env);

        if !self.has_audio_encoder {
            let mut customs = self.custom_voices.write().unwrap_or_else(|e| e.into_inner());
            let mut digests = self.custom_digests.write().unwrap_or_else(|e| e.into_inner());
            for old in customs.iter() {
                self.shared.remove_prompt(&old.voice_id);
            }
            customs.clear();
            digests.clear();
            return Ok(());
        }
        load_custom_voices_into_cache(dir, &cache_env, &self.custom_voices, &self.custom_digests);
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
            EnrollPcmRequest {
                display_name: &display_name,
                pcm_i16: &pcm_i16,
                sample_rate,
                language_tag: language_tag.as_deref(),
                origin: AnchorOrigin::Imported,
                transcript,
            },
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
        let _ = self.current_prepared()?;
        let model_fp = self.container.model_fingerprint;
        let mut reused_cache_entry: Option<(String, u64)> = None;
        let meta = create_voice_from_style_impl(
            &VoiceStoreEnv {
                has_audio_encoder: self.has_audio_encoder,
                sample_rate: dims.sample_rate,
                patch_size: dims.patch_size,
                feat_dim: dims.feat_dim,
                cache_dir: &self.cache_dir,
                model_fp: &model_fp,
                builtin_voices: &self.voices,
                shared: &self.shared,
                voices_dir: &self.voices_dir,
                custom_voices: &self.custom_voices,
                custom_digests: &self.custom_digests,
                custom_voice_lock: &self.custom_voice_lock,
            },
            &DesignedVoiceReq {
                display_name,
                control_prompt,
                language_tag,
            },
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
                    worker_permit_signal(),
                    || {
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
                        WorkerPermit::acquire_with_cap(&status, max_concurrent)
                    },
                )?;
                let _anchor_guard = self.builtin_anchor_lock.lock_cancellable(cancel)?;
                if let Some((version, prompt, pcm, stopped)) = self.shared.cached_design(&key) {
                    reused_cache_entry = Some((key, version));
                    return Ok((prompt.prompt_patches, pcm, prompt.cached_feat_embeds, stopped));
                }
                let (resident, _reused) = recover_prepared_resident(&ResidentRecoveryCtx {
                    prepared: &self.prepared,
                    residency_lock: &self.residency_lock,
                    npu_only: self.npu_only,
                    cache_dir: &self.cache_dir,
                    accel_cfg: &self.accel_cfg,
                    staged_backends: self.staged_backends.as_deref(),
                    npu_reinit_attempts: &self.npu_reinit_attempts,
                    profile: &self.profile,
                    shared: &self.shared,
                    vocoder_precision: self.vocoder_precision,
                })?;
                let container = &resident.borrow_owner().0;
                let eng = resident.borrow_dependent();
                let exec_profile = eng.execution_profile();
                let htp_offloaded = exec_profile.uses_accel();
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
                let perf_hint = if htp_offloaded {
                    self.htp_perf_hint
                } else {
                    PerfHint::from_thermal(lvl)
                };
                let (prompt, audio) = prepare_design_anchor(
                    base_voice,
                    clean_control,
                    &ColdAnchorEnv {
                        container,
                        has_audio_encoder: self.has_audio_encoder,
                        eng,
                        ar_pool: &ar_pool,
                        encode_gate: &self.encode_gate,
                        perf_hint,
                        thermal_status: Some(&status),
                        thermal_governor: Some(&self.thermal_governor),
                    },
                    cancel,
                )
                .map_err(|e| e.err)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denoise_routing_matches_anchor_origin_policy() {
        assert!(should_denoise_anchor_origin(AnchorOrigin::Cloned));
        assert!(should_denoise_anchor_origin(AnchorOrigin::Imported));
        assert!(!should_denoise_anchor_origin(AnchorOrigin::Bundled));
        assert!(!should_denoise_anchor_origin(AnchorOrigin::ColdGen));
        assert!(!should_denoise_anchor_origin(AnchorOrigin::Designed));
        assert!(!should_denoise_anchor_origin(AnchorOrigin::Unknown));
        assert!(!should_denoise_anchor_origin(AnchorOrigin::None));
    }

    #[test]
    fn canonicalize_anchor_pcm_passes_through_supported_rates_losslessly() {
        for sr in [16_000u32, 24_000, 44_100, 48_000] {
            let pcm: Vec<i16> = (0..1024).map(|i| ((i * 37) % 1000) as i16).collect();
            let (out_sr, out_pcm) =
                canonicalize_anchor_pcm_for_storage(&pcm, sr).expect("supported rate ok");
            assert_eq!(out_sr, sr);
            assert_eq!(out_pcm, pcm);
        }
    }

    #[test]
    fn canonicalize_anchor_pcm_resamples_non_standard_rates_and_caps_duration() {
        for sr in [22_050u32, 32_000u32] {
            // 12 s input (> MAX_ANCHOR_DURATION_SECS = 10 s) must cap both before and after resample.
            let len = sr as usize * 12;
            let pcm: Vec<i16> = (0..len)
                .map(|i| {
                    let s = (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin() * 0.4;
                    (s * 32767.0).round() as i16
                })
                .collect();
            let (out_sr, out_pcm) =
                canonicalize_anchor_pcm_for_storage(&pcm, sr).expect("non-standard rate ok");
            assert_eq!(out_sr, CANONICAL_ANCHOR_SAMPLE_RATE);
            assert_eq!(
                out_pcm.len(),
                CANONICAL_ANCHOR_SAMPLE_RATE as usize * MAX_ANCHOR_DURATION_SECS
            );
            let peak = out_pcm.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            assert!(peak > 5_000, "expected preserved signal energy at {sr} Hz, peak={peak}");
        }

        // Unsupported out-of-range rates still fail fast.
        assert!(matches!(
            canonicalize_anchor_pcm_for_storage(&[0i16; 100], 4_000),
            Err(TtsError::InvalidArgument(_))
        ));
        assert!(matches!(
            canonicalize_anchor_pcm_for_storage(&[0i16; 100], 256_000),
            Err(TtsError::InvalidArgument(_))
        ));
    }

    #[test]
    fn custom_voice_reload_isolates_same_pcm_across_designed_and_imported_origins() {
        let base = std::env::temp_dir().join(format!(
            "bellbird_origin_vcache_iso_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let voices_dir = base.join("voices");
        let cache_dir = base.join("cache");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&voices_dir).unwrap();

        let model_fp = [0x42u8; 16];
        let pcm_48k: Vec<i16> = (0..48_000)
            .map(|i| ((i as f32 * 0.025).sin() * 12_000.0) as i16)
            .collect();

        let designed_id = "custom_designed_same_pcm";
        let imported_id = "custom_imported_same_pcm";
        let designed_anchor = VoiceAnchor {
            meta: StoredVoiceMeta {
                schema_version: ANCHOR_SCHEMA_VERSION,
                origin: AnchorOrigin::Designed,
                voice_id: designed_id.into(),
                display_name: "设计音色".into(),
                language_tag: "zh-CN".into(),
                preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
                created_at_ms: 1_700_000_001_000,
                transcript: None,
            },
            sample_rate: 48_000,
            pcm_i16: pcm_48k.clone(),
        };
        let imported_anchor = VoiceAnchor {
            meta: StoredVoiceMeta {
                schema_version: ANCHOR_SCHEMA_VERSION,
                origin: AnchorOrigin::Imported,
                voice_id: imported_id.into(),
                display_name: "导入音色".into(),
                language_tag: "zh-CN".into(),
                preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
                created_at_ms: 1_700_000_002_000,
                transcript: None,
            },
            sample_rate: 48_000,
            pcm_i16: pcm_48k,
        };

        // Same PCM + same transcript (None) => identical content digest.
        let digest = designed_anchor.content_digest();
        assert_eq!(digest, imported_anchor.content_digest());

        save_anchor_wav_atomic(&voices_dir, &designed_anchor).unwrap();
        save_anchor_wav_atomic(&voices_dir, &imported_anchor).unwrap();

        let mut designed_patches: Vec<Vec<f32>> = (0..8)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.004).sin()).collect())
            .collect();
        let mut imported_patches: Vec<Vec<f32>> = (0..8)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.006).cos()).collect())
            .collect();
        canonicalize_patches_f16(&mut designed_patches);
        canonicalize_patches_f16(&mut imported_patches);
        assert_ne!(designed_patches, imported_patches);

        save_vcache(
            &cache_dir,
            &model_fp,
            &digest,
            4,
            64,
            should_denoise_anchor_origin(AnchorOrigin::Designed),
            &designed_patches,
        );
        save_vcache(
            &cache_dir,
            &model_fp,
            &digest,
            4,
            64,
            should_denoise_anchor_origin(AnchorOrigin::Imported),
            &imported_patches,
        );

        let tok_json = r#"{
            "added_tokens": [{"id": 0, "content": "<unk>", "special": true}],
            "model": {"type": "BPE", "unk_token": "<unk>", "vocab": {"<unk>": 0, "a": 1}, "merges": []}
        }"#;
        let tok = crate::VoxCpmTokenizer::from_json_bytes(tok_json.as_bytes()).unwrap();
        let shared = VoxCpmSharedCache::with_tokenizer(tok);
        let custom_voices = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
        let custom_digests = std::sync::RwLock::new(HashMap::<String, [u8; 16]>::new());
        let env = AnchorCacheEnv {
            cache_dir: &cache_dir,
            model_fp: &model_fp,
            builtin_voices: &[],
            shared: &shared,
            patch_size: 4,
            feat_dim: 64,
        };

        assert_eq!(
            load_custom_voices_into_cache(&voices_dir, &env, &custom_voices, &custom_digests),
            2
        );
        assert_eq!(
            shared.get_prompt(designed_id).unwrap().prompt_patches,
            designed_patches
        );
        assert_eq!(
            shared.get_prompt(imported_id).unwrap().prompt_patches,
            imported_patches
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
