//! Pure-ANE sequential CoreML [`LatentDecoder`] for ACE Music vocoders.
//!
//! Unconditionally locks `CoreMlComputeUnits::CpuAndNeuralEngine` (100% ANE, ~3.2x lower energy
//! and ~27x lower RAM than GPU) and always reports `prefers_sequential_decode() == true` so
//! `voice-ace` runs decoding synchronously between windows without ANE contention.
//!
//! Prioritizes `vocoder_256_a.mlmodelc` + `vocoder_256_b.mlmodelc` (8GB-safe pure-FP16 two-shard
//! strip decoder) or legacy monolithic `vocoder_256.mlmodelc` when present. In 16-slot bundles
//! carrying only a 256-frame vocoder, [`CoreMlLatentDecoder::decode_128`] safely runs `decode_256`
//! with tail-frame replication padding and crops each of the 4 `(side, re/im)` STFT planes to the
//! first 512 frames.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use voice_ace::audio::{
    LatentDecoder, ACE_CHANNELS, ACE_STFT_BINS, ACE_STFT_STEPS, ACE_STFT_STEPS_256,
    DECODER_CHUNK_FRAMES, DECODER_CHUNK_FRAMES_256, DECODER_SPEC_FLOATS, DECODER_SPEC_FLOATS_256,
};
use voice_ace::config::LATENT_DIM;
use voice_contract::TtsError;

use crate::bundle::{
    build_vocoder_strip_plan, resolve_vocoder_spec, Vocoder256Spec, VocoderStripPlan,
};
use crate::ffi::{CoreMlInput, CoreMlOutput};
use crate::layout::{check_f16_slice_finite, checked_f16_to_f32, checked_f32_to_f16};
use crate::residency::{
    CoreMlModelKey, CoreMlStage, CoreMlStageResidency, StageReleaseGuard, StagedCoreMlFn,
};

const STFT_PLANES: usize = ACE_CHANNELS * 2;
const VOC_FEAT_CHANNELS: usize = 512;
const VOC_FEAT_FREQ: usize = 32;
const VOC_FEAT_F16_LEN: usize = ACE_CHANNELS * VOC_FEAT_CHANNELS * ACE_STFT_STEPS_256 * VOC_FEAT_FREQ;

/// Typed configuration for [`CoreMlLatentDecoder`].
///
/// Compute units are unconditionally locked to `CpuAndNeuralEngine` (sequential pure-ANE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoreMlVocoderConfig {
    pub allow_256: bool,
}

impl Default for CoreMlVocoderConfig {
    fn default() -> Self {
        Self { allow_256: true }
    }
}

/// Decode a `[128, 128]` latent chunk via a 256-frame decoder by replicating the tail frame
/// to `[256, 128]` and cropping each of the 4 `(side, re/im)` planes from `[1024, 2048]` to
/// `[512, 2048]`.
pub fn decode_128_via_256(
    latents_128x128: &[f32],
    spectrum_out: &mut [f32],
    decode_256_fn: impl FnOnce(&[f32], &mut [f32]) -> Result<(), TtsError>,
) -> Result<(), TtsError> {
    let in_128 = DECODER_CHUNK_FRAMES * LATENT_DIM;
    if latents_128x128.len() != in_128 || spectrum_out.len() != DECODER_SPEC_FLOATS {
        return Err(TtsError::InvalidArgument(format!(
            "decode_128_via_256 shape mismatch: in={} (exp {in_128}), out={} (exp {DECODER_SPEC_FLOATS})",
            latents_128x128.len(),
            spectrum_out.len()
        )));
    }
    let mut padded = vec![0.0f32; DECODER_CHUNK_FRAMES_256 * LATENT_DIM];
    padded[..in_128].copy_from_slice(latents_128x128);
    let tail_frame = &latents_128x128[(DECODER_CHUNK_FRAMES - 1) * LATENT_DIM..in_128];
    for f in DECODER_CHUNK_FRAMES..DECODER_CHUNK_FRAMES_256 {
        padded[f * LATENT_DIM..(f + 1) * LATENT_DIM].copy_from_slice(tail_frame);
    }

    let mut spec_256 = vec![0.0f32; DECODER_SPEC_FLOATS_256];
    decode_256_fn(&padded, &mut spec_256)?;

    let plane_256 = ACE_STFT_STEPS_256 * ACE_STFT_BINS;
    let plane_128 = ACE_STFT_STEPS * ACE_STFT_BINS;
    for p in 0..STFT_PLANES {
        let src_off = p * plane_256;
        let dst_off = p * plane_128;
        spectrum_out[dst_off..dst_off + plane_128]
            .copy_from_slice(&spec_256[src_off..src_off + plane_128]);
    }
    Ok(())
}

/// Execute the overlapping strip loop for `vocoder_256_b` on pure FP16 features
/// `[2, 512, 1024, 32]`, validating tail output finiteness and converting cropped STFT strips
/// into `spectrum_out` (`[2, 2, 1024, 2048]` FP32).
pub(crate) fn run_two_shard_vocoder_strips(
    feat_f16: &[u16],
    strip_steps: usize,
    strips: &[VocoderStripPlan],
    spectrum_out: &mut [f32],
    mut run_tail: impl FnMut(&[u16], &mut [u16]) -> Result<(), TtsError>,
) -> Result<(), TtsError> {
    if feat_f16.len() != VOC_FEAT_F16_LEN
        || spectrum_out.len() != DECODER_SPEC_FLOATS_256
        || strips.is_empty()
        || strip_steps == 0
    {
        return Err(TtsError::InvalidArgument(format!(
            "run_two_shard_vocoder_strips invalid shape: feat={} (exp {VOC_FEAT_F16_LEN}), out={} (exp {DECODER_SPEC_FLOATS_256}), strip_steps={strip_steps}, strips={}",
            feat_f16.len(),
            spectrum_out.len(),
            strips.len()
        )));
    }
    let strip_in_len = VOC_FEAT_CHANNELS
        .checked_mul(strip_steps)
        .and_then(|v| v.checked_mul(VOC_FEAT_FREQ))
        .ok_or_else(|| TtsError::InvalidArgument("vocoder_256_b strip_in overflow".into()))?;
    let strip_out_len = 2usize
        .checked_mul(strip_steps)
        .and_then(|v| v.checked_mul(ACE_STFT_BINS))
        .ok_or_else(|| TtsError::InvalidArgument("vocoder_256_b strip_out overflow".into()))?;

    let mut strip_in_f16 = vec![0u16; strip_in_len];
    let mut strip_out_f16 = vec![0u16; strip_out_len];

    for ch in 0..ACE_CHANNELS {
        for s in strips {
            if s.src_end <= s.src_start
                || s.src_end - s.src_start != strip_steps
                || s.src_end > ACE_STFT_STEPS_256
                || s.crop_end <= s.crop_start
                || s.crop_end > strip_steps
            {
                return Err(TtsError::InvalidArgument(format!(
                    "run_two_shard_vocoder_strips invalid strip plan {s:?} for strip_steps={strip_steps}"
                )));
            }
            let take = s.crop_end - s.crop_start;
            if s.dst_start
                .checked_add(take)
                .is_none_or(|end| end > ACE_STFT_STEPS_256)
            {
                return Err(TtsError::InvalidArgument(format!(
                    "run_two_shard_vocoder_strips dst out of bounds: {s:?}"
                )));
            }
            for c in 0..VOC_FEAT_CHANNELS {
                let src_base = ((ch * VOC_FEAT_CHANNELS + c) * ACE_STFT_STEPS_256 + s.src_start)
                    * VOC_FEAT_FREQ;
                let src_end = ((ch * VOC_FEAT_CHANNELS + c) * ACE_STFT_STEPS_256 + s.src_end)
                    * VOC_FEAT_FREQ;
                let dst_base = (c * strip_steps) * VOC_FEAT_FREQ;
                let dst_end = ((c + 1) * strip_steps) * VOC_FEAT_FREQ;
                strip_in_f16[dst_base..dst_end].copy_from_slice(&feat_f16[src_base..src_end]);
            }

            run_tail(&strip_in_f16, &mut strip_out_f16)?;
            check_f16_slice_finite("vocoder_256_b", &strip_out_f16)?;

            for plane in 0..2 {
                let src_base = (plane * strip_steps + s.crop_start) * ACE_STFT_BINS;
                let src_end = (plane * strip_steps + s.crop_end) * ACE_STFT_BINS;
                let dst_base =
                    ((ch * 2 + plane) * ACE_STFT_STEPS_256 + s.dst_start) * ACE_STFT_BINS;
                let dst_end =
                    ((ch * 2 + plane) * ACE_STFT_STEPS_256 + s.dst_start + take) * ACE_STFT_BINS;
                checked_f16_to_f32(
                    &strip_out_f16[src_base..src_end],
                    &mut spectrum_out[dst_base..dst_end],
                )
                .map_err(TtsError::Internal)?;
            }
        }
    }
    Ok(())
}

struct TwoShardVocoder {
    front: StagedCoreMlFn,
    tail: StagedCoreMlFn,
    strip_steps: usize,
    #[allow(dead_code)]
    strip_halo: usize,
    strips: Vec<VocoderStripPlan>,
}

enum Vocoder256Backend {
    Monolithic(StagedCoreMlFn),
    TwoShard(Box<TwoShardVocoder>),
}

/// CoreML [`LatentDecoder`] wrapping `vocoder_256_a/b.mlmodelc` (8GB-safe), legacy
/// `vocoder_256.mlmodelc`, and/or `vocoder_128.mlmodelc`.
///
/// Validates bundle structure on open without loading any `CoreMlModel` handle; each stage is
/// acquired lazily through [`CoreMlStageResidency`] and immediately released to `Idle` via
/// [`StageReleaseGuard`] on both `Ok` and `Err` returns.
pub struct CoreMlLatentDecoder {
    residency: Arc<CoreMlStageResidency>,
    model_256: Option<Vocoder256Backend>,
    model_128: Option<StagedCoreMlFn>,
    owned_keys: Vec<CoreMlModelKey>,
    primary_path: PathBuf,
    cfg: CoreMlVocoderConfig,
}

impl Drop for CoreMlLatentDecoder {
    fn drop(&mut self) {
        self.residency.evict_keys(&self.owned_keys);
    }
}

impl CoreMlLatentDecoder {
    /// Open CoreML vocoder models inside `bundle_dir` using default pure-ANE settings.
    pub fn open_bundle(bundle_dir: &Path) -> Result<Self, TtsError> {
        Self::open_bundle_with_config(bundle_dir, CoreMlVocoderConfig::default())
    }

    /// Open CoreML vocoder models inside `bundle_dir` with explicit typed configuration.
    pub fn open_bundle_with_config(
        bundle_dir: &Path,
        cfg: CoreMlVocoderConfig,
    ) -> Result<Self, TtsError> {
        Self::open_bundle_with_residency(
            bundle_dir,
            cfg,
            Arc::new(CoreMlStageResidency::new()),
        )
    }

    /// Validate CoreML vocoder models inside `bundle_dir` and bind them to a shared
    /// [`CoreMlStageResidency`]. Opens ZERO `CoreMlModel` handles.
    pub(crate) fn open_bundle_with_residency(
        bundle_dir: &Path,
        cfg: CoreMlVocoderConfig,
        residency: Arc<CoreMlStageResidency>,
    ) -> Result<Self, TtsError> {
        let (v256_spec, v128_path) = resolve_vocoder_spec(bundle_dir, cfg.allow_256)?;
        let mut owned_keys = Vec::new();
        let model_256 = match v256_spec {
            Some(Vocoder256Spec::Monolithic(ref p)) => {
                let staged = StagedCoreMlFn::new_tagged(
                    Arc::clone(&residency),
                    CoreMlStage::VocoderMono,
                    p.clone(),
                    None,
                    "vocoder_256",
                    "voc",
                );
                owned_keys.push(staged.key().clone());
                Some(Vocoder256Backend::Monolithic(staged))
            }
            Some(Vocoder256Spec::TwoShard(ref ts)) => {
                let strips = build_vocoder_strip_plan(
                    ACE_STFT_STEPS_256,
                    ts.strip_steps,
                    ts.strip_halo,
                )?;
                let front = StagedCoreMlFn::new_tagged(
                    Arc::clone(&residency),
                    CoreMlStage::VocoderFront,
                    ts.front.clone(),
                    None,
                    "vocoder_256_a",
                    "voc",
                );
                let tail = StagedCoreMlFn::new_tagged(
                    Arc::clone(&residency),
                    CoreMlStage::VocoderTail,
                    ts.tail.clone(),
                    None,
                    "vocoder_256_b",
                    "voc",
                );
                owned_keys.push(front.key().clone());
                owned_keys.push(tail.key().clone());
                Some(Vocoder256Backend::TwoShard(Box::new(TwoShardVocoder {
                    front,
                    tail,
                    strip_steps: ts.strip_steps,
                    strip_halo: ts.strip_halo,
                    strips,
                })))
            }
            None => None,
        };
        let model_128 = v128_path.as_ref().map(|p| {
            let staged = StagedCoreMlFn::new_tagged(
                Arc::clone(&residency),
                CoreMlStage::Vocoder128,
                p.clone(),
                None,
                "vocoder_128",
                "voc",
            );
            owned_keys.push(staged.key().clone());
            staged
        });

        let primary_path = v256_spec
            .map(|s| s.primary_path().to_path_buf())
            .or(v128_path)
            .expect("resolve_vocoder_spec guarantees at least one path");
        Ok(Self {
            residency,
            model_256,
            model_128,
            owned_keys,
            primary_path,
            cfg,
        })
    }

    pub fn primary_path(&self) -> &Path {
        &self.primary_path
    }

    pub fn config(&self) -> CoreMlVocoderConfig {
        self.cfg
    }

    #[cfg(test)]
    pub(crate) fn residency(&self) -> &Arc<CoreMlStageResidency> {
        &self.residency
    }
}

impl LatentDecoder for CoreMlLatentDecoder {
    fn decode_128(
        &self,
        latents_128x128: &[f32],
        spectrum_out: &mut [f32],
    ) -> Result<(), TtsError> {
        let exp_in = DECODER_CHUNK_FRAMES * LATENT_DIM;
        if latents_128x128.len() != exp_in || spectrum_out.len() != DECODER_SPEC_FLOATS {
            return Err(TtsError::InvalidArgument(format!(
                "CoreMlLatentDecoder::decode_128 shape mismatch: in={} (exp {exp_in}), out={} (exp {DECODER_SPEC_FLOATS})",
                latents_128x128.len(),
                spectrum_out.len()
            )));
        }
        if let Some(ref staged) = self.model_128 {
            {
                // Declare guard before handle so `model` drops before `release_stage` frees it.
                let _guard = StageReleaseGuard::new(&self.residency, CoreMlStage::Vocoder128);
                let model = staged.acquire().map_err(|e| {
                    TtsError::Internal(format!("CoreML vocoder_128 open failed: {e}"))
                })?;
                let ins = [CoreMlInput::f32(
                    c"latents",
                    &[DECODER_CHUNK_FRAMES as u32, LATENT_DIM as u32],
                    latents_128x128,
                )
                .map_err(TtsError::InvalidArgument)?];
                let mut outs = [CoreMlOutput::f32(
                    c"spectrum",
                    &[2, 2, ACE_STFT_STEPS as u32, ACE_STFT_BINS as u32],
                    spectrum_out,
                )
                .map_err(TtsError::InvalidArgument)?];
                model
                    .predict(&ins, &mut outs)
                    .map_err(|e| TtsError::Internal(format!("CoreML vocoder_128 failed: {e}")))?;
            }
            crate::perf::emit_apple_hw_sample(None);
            return Ok(());
        }
        if self.model_256.is_some() {
            return decode_128_via_256(latents_128x128, spectrum_out, |lat256, spec256| {
                self.decode_256(lat256, spec256)
            });
        }
        Err(TtsError::InvalidModel(
            "no CoreML vocoder model loaded".into(),
        ))
    }

    fn supports_256(&self) -> bool {
        self.model_256.is_some()
    }

    fn decode_256(
        &self,
        latents_256x128: &[f32],
        spectrum_out: &mut [f32],
    ) -> Result<(), TtsError> {
        let backend = self
            .model_256
            .as_ref()
            .ok_or_else(|| TtsError::InvalidArgument("vocoder_256 not loaded".into()))?;
        let exp_in = DECODER_CHUNK_FRAMES_256 * LATENT_DIM;
        if latents_256x128.len() != exp_in || spectrum_out.len() != DECODER_SPEC_FLOATS_256 {
            return Err(TtsError::InvalidArgument(format!(
                "CoreMlLatentDecoder::decode_256 shape mismatch: in={} (exp {exp_in}), out={} (exp {DECODER_SPEC_FLOATS_256})",
                latents_256x128.len(),
                spectrum_out.len()
            )));
        }
        match backend {
            Vocoder256Backend::Monolithic(staged) => {
                {
                    let _guard = StageReleaseGuard::new(&self.residency, CoreMlStage::VocoderMono);
                    let model = staged.acquire().map_err(|e| {
                        TtsError::Internal(format!("CoreML vocoder_256 open failed: {e}"))
                    })?;
                    let ins = [CoreMlInput::f32(
                        c"latents",
                        &[DECODER_CHUNK_FRAMES_256 as u32, LATENT_DIM as u32],
                        latents_256x128,
                    )
                    .map_err(TtsError::InvalidArgument)?];
                    let mut outs = [CoreMlOutput::f32(
                        c"spectrum",
                        &[2, 2, ACE_STFT_STEPS_256 as u32, ACE_STFT_BINS as u32],
                        spectrum_out,
                    )
                    .map_err(TtsError::InvalidArgument)?];
                    model
                        .predict(&ins, &mut outs)
                        .map_err(|e| TtsError::Internal(format!("CoreML vocoder_256 failed: {e}")))?;
                }
                crate::perf::emit_apple_hw_sample(None);
                Ok(())
            }
            Vocoder256Backend::TwoShard(ts) => {
                let TwoShardVocoder {
                    front: front_fn,
                    tail: tail_fn,
                    strip_steps,
                    strip_halo: _,
                    strips,
                } = ts.as_ref();
                if !latents_256x128.iter().all(|v| v.is_finite()) {
                    return Err(TtsError::InvalidArgument(
                        "CoreMlLatentDecoder::decode_256 received non-finite latent input".into(),
                    ));
                }

                // Stage 1: acquire `vocoder_256_a`, run, and strictly drop & release to `Idle`
                // BEFORE opening `vocoder_256_b` (frees ~804 MB on 8GB M1 iPad/iPhone).
                let feat_f16 = {
                    let _front_guard =
                        StageReleaseGuard::new(&self.residency, CoreMlStage::VocoderFront);
                    let front = front_fn.acquire().map_err(|e| {
                        TtsError::Internal(format!("CoreML vocoder_256_a open failed: {e}"))
                    })?;
                    let mut lat_f16 = vec![0u16; exp_in];
                    checked_f32_to_f16(latents_256x128, &mut lat_f16)
                        .map_err(TtsError::Internal)?;
                    let mut feat_f16 = vec![0u16; VOC_FEAT_F16_LEN];
                    let f_ins = [CoreMlInput::f16(
                        c"latents",
                        &[DECODER_CHUNK_FRAMES_256 as u32, LATENT_DIM as u32],
                        &lat_f16,
                    )
                    .map_err(TtsError::InvalidArgument)?];
                    let mut f_outs = [CoreMlOutput::f16(
                        c"feat",
                        &[
                            ACE_CHANNELS as u32,
                            VOC_FEAT_CHANNELS as u32,
                            ACE_STFT_STEPS_256 as u32,
                            VOC_FEAT_FREQ as u32,
                        ],
                        &mut feat_f16,
                    )
                    .map_err(TtsError::InvalidArgument)?];
                    front.predict(&f_ins, &mut f_outs).map_err(|e| {
                        TtsError::Internal(format!("CoreML vocoder_256_a failed: {e}"))
                    })?;
                    check_f16_slice_finite("vocoder_256_a", &feat_f16)?;
                    feat_f16
                };

                // Stage 2: acquire `vocoder_256_b` ONCE for all 16 strips, then release to `Idle`
                // on both Ok and Err returns.
                {
                    let _tail_guard =
                        StageReleaseGuard::new(&self.residency, CoreMlStage::VocoderTail);
                    let tail = tail_fn.acquire().map_err(|e| {
                        TtsError::Internal(format!("CoreML vocoder_256_b open failed: {e}"))
                    })?;
                    let t_steps = *strip_steps;
                    run_two_shard_vocoder_strips(
                        &feat_f16,
                        t_steps,
                        strips,
                        spectrum_out,
                        |strip_in, strip_out| {
                            let t_ins = [CoreMlInput::f16(
                                c"feat",
                                &[
                                    1,
                                    VOC_FEAT_CHANNELS as u32,
                                    t_steps as u32,
                                    VOC_FEAT_FREQ as u32,
                                ],
                                strip_in,
                            )
                            .map_err(TtsError::InvalidArgument)?];
                            let mut t_outs = [CoreMlOutput::f16(
                                c"spec_strip",
                                &[1, 2, t_steps as u32, ACE_STFT_BINS as u32],
                                strip_out,
                            )
                            .map_err(TtsError::InvalidArgument)?];
                            tail.predict(&t_ins, &mut t_outs)
                                .map(|_| ())
                                .map_err(|e| {
                                    TtsError::Internal(format!("CoreML vocoder_256_b failed: {e}"))
                                })
                        },
                    )?;
                }
                crate::perf::emit_apple_hw_sample(None);
                Ok(())
            }
        }
    }

    fn prefers_sequential_decode(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use voice_ace::audio::{StreamingLatentDecoder, ACE_CHANNELS, ACE_SAMPLES_PER_LATENT};
    use voice_contract::CancelToken;

    struct Vocoder256OnlyMock;

    impl LatentDecoder for Vocoder256OnlyMock {
        fn decode_128(
            &self,
            latents_128x128: &[f32],
            spectrum_out: &mut [f32],
        ) -> Result<(), TtsError> {
            decode_128_via_256(latents_128x128, spectrum_out, |lat256, spec256| {
                self.decode_256(lat256, spec256)
            })
        }

        fn supports_256(&self) -> bool {
            true
        }

        fn decode_256(
            &self,
            _latents_256x128: &[f32],
            spectrum_out: &mut [f32],
        ) -> Result<(), TtsError> {
            spectrum_out.fill(0.0);
            Ok(())
        }

        fn prefers_sequential_decode(&self) -> bool {
            true
        }
    }

    #[test]
    fn default_vocoder_config_allows_256_and_open_rejects_empty_dir() {
        let cfg = CoreMlVocoderConfig::default();
        assert!(cfg.allow_256);

        let dir = std::env::temp_dir().join(format!(
            "voice_apple_coreml_voc_empty_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(CoreMlLatentDecoder::open_bundle(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_bundle_two_shard_opens_zero_coreml_handles_and_assigns_distinct_stages() {
        let dir = std::env::temp_dir().join(format!(
            "voice_apple_coreml_voc_lazy_twoshard_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        for name in ["vocoder_256_a.mlmodelc", "vocoder_256_b.mlmodelc"] {
            let p = dir.join(name);
            std::fs::create_dir_all(p.join("weights")).unwrap();
            std::fs::write(p.join("metadata.json"), br#"{"ok":true}"#).unwrap();
            std::fs::write(p.join("weights").join("weight.bin"), b"abcd").unwrap();
        }
        std::fs::write(
            dir.join("vocoder_256_b.mlmodelc").join("model.mil"),
            b"func main<ios18>(tensor<fp16, [1, 512, 160, 32]> feat) {\n}\n",
        )
        .unwrap();

        let residency = Arc::new(CoreMlStageResidency::new());
        let dec = CoreMlLatentDecoder::open_bundle_with_residency(
            &dir,
            CoreMlVocoderConfig::default(),
            Arc::clone(&residency),
        )
        .expect("open_bundle_with_residency must be lazy on non-Apple");
        assert!(dec.supports_256());
        assert_eq!(residency.current_stage(), CoreMlStage::Idle);
        assert_eq!(residency.resident_count(), 0);
        match dec.model_256.as_ref().expect("two-shard backend") {
            Vocoder256Backend::TwoShard(ts) => {
                assert_eq!(ts.front.stage(), CoreMlStage::VocoderFront);
                assert_eq!(ts.tail.stage(), CoreMlStage::VocoderTail);
            }
            _ => panic!("expected TwoShard vocoder backend"),
        }
        assert_eq!(dec.residency().resident_count(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn decode_128_via_256_pads_tail_frame_and_crops_all_four_planes() {
        let mut lat = vec![0.0f32; DECODER_CHUNK_FRAMES * LATENT_DIM];
        let tail_val = 42.5f32;
        lat[(DECODER_CHUNK_FRAMES - 1) * LATENT_DIM..].fill(tail_val);

        let mut spec = vec![-1.0f32; DECODER_SPEC_FLOATS];
        decode_128_via_256(&lat, &mut spec, |lat256, spec256| {
            // Tail frames 128..256 must replicate frame 127.
            assert_eq!(lat256[128 * LATENT_DIM], tail_val);
            assert_eq!(lat256[255 * LATENT_DIM + LATENT_DIM - 1], tail_val);
            let plane_256 = ACE_STFT_STEPS_256 * ACE_STFT_BINS;
            for p in 0..STFT_PLANES {
                // First 512 steps marked with plane index + 1; tail 512 steps marked with 999.0.
                spec256[p * plane_256..p * plane_256 + ACE_STFT_STEPS * ACE_STFT_BINS]
                    .fill((p + 1) as f32);
                spec256[p * plane_256 + ACE_STFT_STEPS * ACE_STFT_BINS..(p + 1) * plane_256]
                    .fill(999.0);
            }
            Ok(())
        })
        .unwrap();

        let plane_128 = ACE_STFT_STEPS * ACE_STFT_BINS;
        for p in 0..STFT_PLANES {
            assert_eq!(spec[p * plane_128], (p + 1) as f32);
            assert_eq!(spec[(p + 1) * plane_128 - 1], (p + 1) as f32);
        }
    }

    #[test]
    fn streaming_decoder_with_256_only_vocoder_handles_50_128_and_129_frames() {
        let dec: Arc<dyn LatentDecoder> = Arc::new(Vocoder256OnlyMock);
        assert!(dec.prefers_sequential_decode());
        let cancel = CancelToken::new();
        for frames in [50usize, 128, 129] {
            let mut streamer = StreamingLatentDecoder::new(Arc::clone(&dec));
            let latents = vec![0.0f32; frames * LATENT_DIM];
            let mut emitted = 0usize;
            streamer
                .push_finalized_latents(
                    &latents,
                    true,
                    |_idx, dst| {
                        dst.fill(0.0);
                        Ok(())
                    },
                    &cancel,
                    &mut |chunk| emitted += chunk.len(),
                )
                .unwrap_or_else(|e| panic!("frames={frames} failed: {e}"));
            let expected = frames * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS;
            assert_eq!(emitted, expected, "frames={frames} sample count mismatch");
        }
    }

    #[test]
    fn run_two_shard_vocoder_strips_stitches_seam_free_and_rejects_non_finite() {
        let strip_steps = 160;
        let strip_halo = 16;
        let strips = build_vocoder_strip_plan(ACE_STFT_STEPS_256, strip_steps, strip_halo).unwrap();

        // Encode (ch, t) uniquely at c=0, f=0 and (ch, t, f=1) checksums so any off-by-one fails.
        let mut feat_f16 = vec![0u16; VOC_FEAT_F16_LEN];
        let mut pair = [0u16; 2];
        for ch in 0..ACE_CHANNELS {
            for t in 0..ACE_STFT_STEPS_256 {
                let idx = ((ch * VOC_FEAT_CHANNELS) * ACE_STFT_STEPS_256 + t) * VOC_FEAT_FREQ;
                checked_f32_to_f16(&[(t + 1) as f32, (ch + 1) as f32], &mut pair).unwrap();
                feat_f16[idx] = pair[0];
                feat_f16[idx + 1] = pair[1];
            }
        }

        let mut spectrum_out = vec![-1.0f32; DECODER_SPEC_FLOATS_256];
        let mut calls = 0usize;
        run_two_shard_vocoder_strips(
            &feat_f16,
            strip_steps,
            &strips,
            &mut spectrum_out,
            |inp, out| {
                calls += 1;
                for ts in 0..strip_steps {
                    let t_val = inp[ts * VOC_FEAT_FREQ];
                    let ch_val = inp[ts * VOC_FEAT_FREQ + 1];
                    // Plane 0 (re) gets t_val, plane 1 (im) gets ch_val.
                    out[ts * ACE_STFT_BINS] = t_val;
                    out[(strip_steps + ts) * ACE_STFT_BINS] = ch_val;
                    // Fill tail bin with sentinel 0.
                    out[ts * ACE_STFT_BINS + ACE_STFT_BINS - 1] = 0;
                    out[(strip_steps + ts) * ACE_STFT_BINS + ACE_STFT_BINS - 1] = 0;
                }
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(calls, ACE_CHANNELS * strips.len());
        for ch in 0..ACE_CHANNELS {
            for t in 0..ACE_STFT_STEPS_256 {
                let re = spectrum_out[((ch * 2) * ACE_STFT_STEPS_256 + t) * ACE_STFT_BINS];
                let im = spectrum_out[((ch * 2 + 1) * ACE_STFT_STEPS_256 + t) * ACE_STFT_BINS];
                assert_eq!(re, (t + 1) as f32, "ch={ch} t={t} re mismatch");
                assert_eq!(im, (ch + 1) as f32, "ch={ch} t={t} im mismatch");
            }
        }

        // Non-finite FP16 output from vocoder_256_b must fail closed.
        let mut bad_out = vec![0.0f32; DECODER_SPEC_FLOATS_256];
        let err = run_two_shard_vocoder_strips(
            &feat_f16,
            strip_steps,
            &strips,
            &mut bad_out,
            |_inp, out| {
                out.fill(0);
                out[7] = 0x7E00; // FP16 NaN
                Ok(())
            },
        )
        .expect_err("non-finite FP16 tail output must fail");
        assert!(err.to_string().contains("non-finite"), "unexpected err: {err}");
    }
}
