//! Cold-start voice anchor synthesis, waveform acoustic health gating, and encoder normalization.

use std::sync::atomic::AtomicU8;
use std::sync::Mutex;

use voice_contract::{CancelToken, TtsError, VoiceInfo};
use voice_hal::ClusterThreadPool;

use super::resident::BuiltinAnchorGate;
use super::super::audio_vae_encoder::AudioVaeEncoder;
use super::super::voice_cache::canonicalize_patches_f16;
use super::super::{
    VoxCpm15Dims, VoxCpm15Engine, VoxCpmGenerateConfig, VoxCpmVoicePrompt,
    VOXCPM2_REF_PREFIX_MAX_PATCHES,
};
use voice_runtime::accel::PerfHint;
use voice_runtime::diagnostics;
use voice_runtime::observation;
use voice_runtime::package::QttsContainer;
use voice_runtime::thermal::ThermalGovernor;
use voice_models::ref_audio::preprocess_reference_pcm16;
use voice_models::voice_store::AnchorOrigin;

pub(super) const CANONICAL_BUILTIN_ANCHOR_TEXT: &str =
    "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。";
pub(super) const CANONICAL_BUILTIN_ANCHOR_SEED: u64 = 42;
pub(super) const MIN_BUILTIN_ANCHOR_PATCHES: usize = 6;
const ANCHOR_MIN_RMS: f32 = 0.025;
const ANCHOR_CLIP_THRESHOLD: f32 = 0.995;
const ANCHOR_MAX_CLIP_RATIO: f32 = 0.001;
const ANCHOR_HIGH_JUMP_THRESHOLD: f32 = 0.35;
const ANCHOR_MAX_HIGH_JUMP_RATIO: f32 = 0.015;
pub(super) const COLD_ANCHOR_SEED_OFFSETS: [u64; 3] = [0, 101, 202];

/// Distinguishes normal locked-voice synthesis from explicit unsaved Voice Design previews.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VoiceAnchorMode {
    /// Normal synthesis: built-in voices ALWAYS lock and reuse their base anchor (`voice_id`),
    /// and enrolled custom voice anchors use their enrolled anchor.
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
    pub(super) fn summary(self) -> (f64, u64, bool) {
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


pub(super) fn canonical_anchor_text(voice: &VoiceInfo) -> String {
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
pub(super) fn try_reencode_anchor_waveform(
    pcm_native: &[f32],
    container: &QttsContainer,
    dims: &VoxCpm15Dims,
    pool: &ClusterThreadPool,
    encode_gate: &BuiltinAnchorGate,
    cancel: &CancelToken,
) -> Result<Option<Vec<Vec<f32>>>, TtsError> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if pcm_native.is_empty() || !pcm_native.iter().all(|v| v.is_finite()) {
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
        VOXCPM2_REF_PREFIX_MAX_PATCHES,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            diagnostics::log(|| {
                format!("stage=anchor_reencode_skip reason=preprocess err={err}")
            });
            return Ok(None);
        }
    };
    let _enc_guard = encode_gate.lock_cancellable(cancel)?;
    let encoder = match AudioVaeEncoder::load(container, dims) {
        Ok(enc) => enc,
        Err(err) => {
            diagnostics::log(|| {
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
            diagnostics::log(|| {
                format!("stage=anchor_reencode_skip reason=encode err={err}")
            });
            return Ok(None);
        }
    };
    let pd = dims.patch_size * dims.feat_dim;
    if encoded.len() < MIN_BUILTIN_ANCHOR_PATCHES
        || encoded.len() > VOXCPM2_REF_PREFIX_MAX_PATCHES
        || !encoded
            .iter()
            .all(|p| p.len() == pd && p.iter().all(|v| v.is_finite()))
    {
        return Ok(None);
    }
    Ok(Some(encoded))
}

pub(super) type DesignAudio = (Vec<i16>, bool);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ColdAnchorPolicy {
    /// Built-in neutral anchor: prefer healthy waveform, fail open to best finite candidate.
    FailOpen,
    /// User-authored Voice Design anchor: require a decoded healthy waveform across seed retries.
    RequireHealthy,
}

/// Shared execution environment for cold-start anchor synthesis and normalization.
pub(super) struct ColdAnchorEnv<'a, 'b> {
    pub(super) container: &'a QttsContainer,
    pub(super) has_audio_encoder: bool,
    pub(super) eng: &'a VoxCpm15Engine<'b>,
    pub(super) ar_pool: &'a ClusterThreadPool,
    pub(super) encode_gate: &'a BuiltinAnchorGate,
    pub(super) perf_hint: PerfHint,
    pub(super) thermal_status: Option<&'a AtomicU8>,
    pub(super) thermal_governor: Option<&'a Mutex<ThermalGovernor>>,
}

/// Request parameters for [`synthesize_and_normalize_cold_anchor`].
pub(super) struct ColdAnchorRequest<'a> {
    pub(super) ref_text: &'a str,
    pub(super) style_control: Option<&'a str>,
    pub(super) policy: ColdAnchorPolicy,
    pub(super) base_seed: u64,
    pub(super) max_lock_patches: usize,
}

#[derive(Debug)]
pub(super) struct ColdAnchorError {
    pub(super) err: TtsError,
    pub(super) is_npu_fault: bool,
}

impl ColdAnchorError {
    pub(super) fn npu(err: TtsError) -> Self {
        let is_npu_fault = !matches!(err, TtsError::Cancelled);
        Self { err, is_npu_fault }
    }

    pub(super) fn non_npu(err: TtsError) -> Self {
        Self {
            err,
            is_npu_fault: false,
        }
    }
}

fn patches_have_nonzero_signal(patches: &[Vec<f32>]) -> bool {
    patches
        .iter()
        .flat_map(|p| p.iter())
        .any(|&v| v.abs() >= 1e-6)
}

pub(super) fn prepare_design_anchor(
    voice: &VoiceInfo,
    control: &str,
    env: &ColdAnchorEnv<'_, '_>,
    cancel: &CancelToken,
) -> Result<(VoxCpmVoicePrompt, Option<DesignAudio>), ColdAnchorError> {
    let text = canonical_anchor_text(voice);
    let anchor = synthesize_and_normalize_cold_anchor(
        &ColdAnchorRequest {
            ref_text: &text,
            style_control: Some(control),
            policy: ColdAnchorPolicy::RequireHealthy,
            base_seed: CANONICAL_BUILTIN_ANCHOR_SEED,
            max_lock_patches: VOXCPM2_REF_PREFIX_MAX_PATCHES,
        },
        env,
        cancel,
    )?;
    if env.has_audio_encoder && (!anchor.encoder_normalized || anchor.pcm_i16.is_none()) {
        return Err(ColdAnchorError::non_npu(TtsError::Internal(
            "voice design anchor failed encoder verification".into(),
        )));
    }
    let embed_hint = voice_runtime::thermal::sample_perf_hint_shared(
        env.thermal_governor,
        env.thermal_status,
        env.perf_hint,
    );
    let embeds = env
        .eng
        .preencode_prompt_patches(env.ar_pool, &anchor.patches, embed_hint, cancel)
        .map_err(ColdAnchorError::npu)?;
    if cancel.is_cancelled() {
        return Err(ColdAnchorError::non_npu(TtsError::Cancelled));
    }
    let prompt = VoxCpmVoicePrompt {
        origin: AnchorOrigin::Designed,
        prompt_text: String::new(),
        prompt_patches: anchor.patches,
        cached_feat_embeds: Some(embeds),
    };
    Ok((prompt, anchor.pcm_i16.map(|pcm| (pcm, anchor.stopped))))
}

pub(super) struct ColdAnchorCandidate {
    pub(super) patches: Vec<Vec<f32>>,
    pub(super) pcm: Option<Vec<f32>>,
    pub(super) health: AnchorHealth,
    pub(super) stopped: bool,
    pub(super) encoder_normalized: bool,
}

/// Configuration for [`select_cold_anchor_candidate_with`].
pub(super) struct ColdAnchorSelection {
    pub(super) pd: usize,
    pub(super) base_seed: u64,
    pub(super) policy: ColdAnchorPolicy,
    pub(super) use_encoder: bool,
}

#[cfg(test)]
pub(super) fn select_cold_anchor_candidate_with<FGen, FDec, FEnc>(
    spec: &ColdAnchorSelection,
    cancel: &CancelToken,
    generate_fn: FGen,
    decode_fn: FDec,
    reencode_fn: FEnc,
) -> Result<ColdAnchorCandidate, TtsError>
where
    FGen: FnMut(u64) -> Result<(Vec<Vec<f32>>, usize, bool), TtsError>,
    FDec: FnMut(&[Vec<f32>]) -> Result<Vec<f32>, TtsError>,
    FEnc: FnMut(&[f32]) -> Result<Option<Vec<Vec<f32>>>, TtsError>,
{
    select_cold_anchor_candidate_attributed(spec, cancel, generate_fn, decode_fn, reencode_fn)
        .map_err(|e| e.err)
}

pub(super) fn select_cold_anchor_candidate_attributed<FGen, FDec, FEnc>(
    spec: &ColdAnchorSelection,
    cancel: &CancelToken,
    mut generate_fn: FGen,
    mut decode_fn: FDec,
    mut reencode_fn: FEnc,
) -> Result<ColdAnchorCandidate, ColdAnchorError>
where
    FGen: FnMut(u64) -> Result<(Vec<Vec<f32>>, usize, bool), TtsError>,
    FDec: FnMut(&[Vec<f32>]) -> Result<Vec<f32>, TtsError>,
    FEnc: FnMut(&[f32]) -> Result<Option<Vec<Vec<f32>>>, TtsError>,
{
    let ColdAnchorSelection {
        pd,
        base_seed,
        policy,
        use_encoder,
    } = *spec;
    let mut best_candidate: Option<ColdAnchorCandidate> = None;
    let mut last_invalid_detail = String::new();
    let mut saw_invalid_latent = false;
    let mut saw_non_npu_failure = false;

    for (attempt, &offset) in COLD_ANCHOR_SEED_OFFSETS.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(ColdAnchorError::non_npu(TtsError::Cancelled));
        }
        let seed = base_seed.wrapping_add(offset);
        let (ref_patches, emitted_patches, stopped) =
            generate_fn(seed).map_err(ColdAnchorError::npu)?;
        if cancel.is_cancelled() {
            return Err(ColdAnchorError::non_npu(TtsError::Cancelled));
        }

        if ref_patches.len() < MIN_BUILTIN_ANCHOR_PATCHES
            || !ref_patches
                .iter()
                .all(|p| p.len() == pd && p.iter().all(|v| v.is_finite()))
        {
            saw_invalid_latent = true;
            last_invalid_detail = format!(
                "attempt={attempt} seed={seed} patches={} emitted={emitted_patches} stopped={stopped}",
                ref_patches.len()
            );
            continue;
        }

        let pcm_opt = match decode_fn(&ref_patches) {
            Ok(pcm) => Some(pcm),
            Err(TtsError::Cancelled) => return Err(ColdAnchorError::non_npu(TtsError::Cancelled)),
            Err(err) => {
                saw_non_npu_failure = true;
                diagnostics::log(|| {
                    format!("stage=cold_anchor_decode_skip attempt={attempt} seed={seed} err={err}")
                });
                last_invalid_detail = format!("attempt={attempt} seed={seed} decode_err={err}");
                None
            }
        };

        if let Some(pcm) = pcm_opt {
            let health = assess_anchor_waveform_health(&pcm);
            diagnostics::log(|| {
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
                if use_encoder {
                    match reencode_fn(&pcm).map_err(ColdAnchorError::non_npu)? {
                        Some(reencoded) => {
                            diagnostics::log(|| {
                                format!(
                                    "stage=cold_anchor_reencoded raw_patches={} enc_patches={}",
                                    ref_patches.len(),
                                    reencoded.len()
                                )
                            });
                            best_candidate = Some(ColdAnchorCandidate {
                                patches: reencoded,
                                pcm: Some(pcm),
                                health,
                                stopped,
                                encoder_normalized: true,
                            });
                            break;
                        }
                        None => {
                            saw_non_npu_failure = true;
                            last_invalid_detail = format!(
                                "attempt={attempt} seed={seed} reason=encoder_verification_rejected"
                            );
                            if policy == ColdAnchorPolicy::RequireHealthy {
                                continue;
                            }
                            best_candidate = Some(ColdAnchorCandidate {
                                patches: ref_patches,
                                pcm: Some(pcm),
                                health,
                                stopped,
                                encoder_normalized: false,
                            });
                            break;
                        }
                    }
                }
                best_candidate = Some(ColdAnchorCandidate {
                    patches: ref_patches,
                    pcm: Some(pcm),
                    health,
                    stopped,
                    encoder_normalized: false,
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
                        encoder_normalized: false,
                    });
                }
            } else {
                saw_non_npu_failure = true;
            }
        } else if policy == ColdAnchorPolicy::FailOpen && best_candidate.is_none() {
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
                encoder_normalized: false,
            });
            break;
        }
    }

    let Some(chosen) = best_candidate else {
        return Err(ColdAnchorError {
            err: TtsError::Internal(format!(
                "cold anchor synthesis produced invalid patches across {} attempts ({last_invalid_detail})",
                COLD_ANCHOR_SEED_OFFSETS.len()
            )),
            is_npu_fault: saw_invalid_latent && !saw_non_npu_failure,
        });
    };

    if policy == ColdAnchorPolicy::RequireHealthy
        && (!chosen.health.is_healthy
            || chosen.pcm.is_none()
            || (use_encoder && !chosen.encoder_normalized))
    {
        let is_npu_fault = !chosen.health.is_healthy
            && chosen.pcm.is_some()
            && !patches_have_nonzero_signal(&chosen.patches);
        return Err(ColdAnchorError {
            err: TtsError::Internal("no healthy voice design anchor".into()),
            is_npu_fault,
        });
    }

    Ok(chosen)
}

pub(super) struct ColdAnchorOutput {
    pub(super) patches: Vec<Vec<f32>>,
    pub(super) pcm_i16: Option<Vec<i16>>,
    pub(super) stopped: bool,
    pub(super) encoder_normalized: bool,
}

/// Synthesize a cold-start acoustic anchor with up to 3 deterministic seed attempts, checking
/// decoded waveform acoustic health (`assess_anchor_waveform_health`) and aligning VoxCPM2
/// anchors into `-20 dBFS` `AudioVaeEncoder` latent space when encoder weights are bundled.
pub(super) fn synthesize_and_normalize_cold_anchor(
    req: &ColdAnchorRequest<'_>,
    env: &ColdAnchorEnv<'_, '_>,
    cancel: &CancelToken,
) -> Result<ColdAnchorOutput, ColdAnchorError> {
    let pd = env.eng.dims.patch_size * env.eng.dims.feat_dim;
    // Cap VoxCPM2 AR generation directly at `max_lock_patches` (30) so cold-start anchoring
    // never wastes AR steps on tail patches that would be truncated anyway.
    let lock_max_len = req.max_lock_patches;

    let ColdAnchorCandidate {
        patches: mut chosen_patches,
        pcm: chosen_pcm,
        health,
        stopped,
        encoder_normalized,
    } = select_cold_anchor_candidate_attributed(
        &ColdAnchorSelection {
            pd,
            base_seed: req.base_seed,
            policy: req.policy,
            use_encoder: env.has_audio_encoder,
        },
        cancel,
        |seed| {
            let lock_cfg = VoxCpmGenerateConfig {
                text: req.ref_text.to_owned(),
                max_len: lock_max_len,
                retry_badcase: false,
                seed,
                prompt: None,
                perf_hint: env.perf_hint,
                style_control: req.style_control.map(str::to_owned),
                ..Default::default()
            };
            let mut ref_patches: Vec<Vec<f32>> = Vec::with_capacity(req.max_lock_patches);
            let mut emitted_patches = 0usize;
            let (_latents, stopped, _tok_n, _pre_ms, _ar_ms) = env
                .eng
                .generate_latents_with_thermal(
                    env.ar_pool,
                    &lock_cfg,
                    cancel,
                    env.thermal_status,
                    env.thermal_governor,
                    |_idx, patch| {
                        if cancel.is_cancelled() {
                            return Err(TtsError::Cancelled);
                        }
                        emitted_patches += 1;
                        if ref_patches.len() < req.max_lock_patches {
                            ref_patches.push(patch.to_vec());
                        }
                        Ok(())
                    },
                )?;
            Ok((ref_patches, emitted_patches, stopped))
        },
        |ref_patches| {
            let mut flat = Vec::with_capacity(ref_patches.len() * pd);
            for p in ref_patches {
                flat.extend_from_slice(p);
            }
            let t_frames = ref_patches.len() * env.eng.dims.patch_size;
            env.eng
                .audio_vae
                .decode_full(env.ar_pool, &flat, t_frames, cancel)
        },
        |pcm_native| {
            try_reencode_anchor_waveform(
                pcm_native,
                env.container,
                &env.eng.dims,
                env.ar_pool,
                env.encode_gate,
                cancel,
            )
        },
    )?;

    if chosen_pcm.is_some() {
        observation::record(|s| s.anchor_health = Some(health.summary()));
    }
    // Only healthy encoder-normalized candidates expose persistable 48 kHz PCM anchors.
    let pcm_i16_out = if encoder_normalized {
        chosen_pcm.as_ref().map(|pcm_native| {
            pcm_native
                .iter()
                .map(|&x| (x.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                .collect()
        })
    } else {
        None
    };

    canonicalize_patches_f16(&mut chosen_patches);
    Ok(ColdAnchorOutput {
        patches: chosen_patches,
        pcm_i16: pcm_i16_out,
        stopped,
        encoder_normalized,
    })
}
