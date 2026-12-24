//! Core `VoxCpm15Engine` definition, weight binding, backend dispatch, and stats types.

mod decode_b1;
mod decode_batch;
mod dims;
#[cfg(feature = "cli-offline")]
mod offline;
mod prefill;

use std::sync::Arc;

use voice_contract::{CancelToken, TtsError};
use voice_hal::{ClusterThreadPool, IsaTier, KleidiCpuBackend, RepackCache, StaticArena};
use voice_nn::{BiasedLinear, CpuBackend, EmbeddingTable, KvCache, LongRopeTable};
use voice_runtime::accel::{ExecutionProfile, PerfHint};
use voice_runtime::observation;
use voice_runtime::package::QttsContainer;
use voice_runtime::VocoderPrecision;

use crate::accel::{
    encode_patches_checked, solve_patches_checked, LmBackboneAccel, PatchDiffusionSolver,
    PatchEncodeInput, PatchEncoder, PatchSolveInput, VoxCpmHtpBundle,
};
use crate::audio_vae::AudioVaeDecoder;
use crate::backbone::{MiniCpmBackbone, MiniCpmScratch, MiniCpmSpec};
use crate::local_modules::{
    FsqLayer, LocDiTBuffers, LocDiTSampleInput, LocEncBuffers, StopPredictor, VoxCpmLocDiT,
    VoxCpmLocEnc,
};
use crate::shared_cache::{VoxCpmSharedCache, VoxCpmVoicePrompt};
use crate::tokenizer::VoxCpmTokenizer;

pub(crate) use decode_batch::{BatchGenRequest, BatchPatchEvent, BatchThermalOpts};
pub use dims::VoxCpm15Dims;
#[cfg(test)]
pub(crate) use prefill::{
    compute_prefill_effective_max_len, encode_cold_start_prompt_tokens, is_empty_prompt_tokens,
    resolve_ref_controlled_prompt_tokens, MIN_HTP_CONTROL_DECODE_HEADROOM,
};

// ============================================================================
// 8. End-to-End `VoxCpm15Engine` & `VoxCpm15Pipeline` (`VoicePipeline`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct VoxCpmGenerateConfig {
    pub text: String,
    pub min_len: usize,
    pub max_len: usize,
    pub inference_timesteps: usize,
    pub cfg_value: f32,
    pub temperature: f32,
    pub use_cfg_zero_star: bool,
    pub retry_badcase: bool,
    pub retry_badcase_max_times: usize,
    pub retry_badcase_ratio_threshold: f32,
    pub seed: u64,
    /// Performance hint forwarded to heterogeneous LocDiT accelerators (e.g. QNN HTP).
    pub perf_hint: PerfHint,
    /// Optional one-shot performance hint override used strictly during prefill (e.g. cold
    /// `Sustained` pulse to cut TTFA while decode stays at `perf_hint`).
    pub prefill_perf_hint: Option<PerfHint>,
    /// Optional acoustic prompt for zero-shot voice locking across sentences/utterances.
    pub prompt: Option<VoxCpmVoicePrompt>,
    /// On VoxCPM2, use native reference-only isolation `[103, ref_audio, 104, target_text, 101]`
    /// combined with in-place persistent HTP LM KV prefix caching across utterances.
    pub use_ref_audio_prefix_cache: bool,
    /// Optional semantic style/pace control instruction (e.g. `"语速很快，紧凑利落"`).
    /// On VoxCPM2:
    /// - With a locked `prompt`: sanitized and formatted as `({control})` inside the cached KV
    ///   prefix `[103, ref_audio, 104, control_tokens...]` for 0 extra warm prefill latency.
    /// - Without a `prompt` (cold-start Voice Design): formatted as `({control})text` so the
    ///   opening anchor sentence synthesizes the requested persona directly.
    ///
    /// Ignored on VoxCPM 1.5.
    pub style_control: Option<String>,
}

impl Default for VoxCpmGenerateConfig {
    fn default() -> Self {
        Self {
            text: String::new(),
            min_len: 2,
            max_len: 2000,
            inference_timesteps: 6,
            cfg_value: 2.0,
            temperature: 1.0,
            use_cfg_zero_star: true,
            retry_badcase: true,
            retry_badcase_max_times: 2,
            retry_badcase_ratio_threshold: 8.5,
            seed: 42,
            perf_hint: PerfHint::Sustained,
            prefill_perf_hint: None,
            prompt: None,
            use_ref_audio_prefix_cache: true,
            style_control: None,
        }
    }
}

/// Result of native-rate VoxCPM synthesis when callers also capture raw acoustic patches
/// (e.g. for building a voice-locking `VoxCpmVoicePrompt`).
#[derive(Debug, Clone)]
pub struct VoxCpmNativeSynthOutput {
    pub pcm: Vec<f32>,
    pub patches: Vec<Vec<f32>>,
    pub stats: VoxCpmSynthStats,
}

#[derive(Debug, Clone, Default)]
pub struct VoxCpmStageBreakdown {
    pub prefill_ms: f64,
    pub ar_dit_ms: f64,
    pub lm_ms: f64,
    pub locdit_ms: f64,
    pub locenc_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct VoxCpmSynthStats {
    pub text_tokens: usize,
    pub patches_generated: usize,
    pub stopped_by_head: bool,
    pub prefill_ms: f64,
    pub ar_dit_ms: f64,
    pub lm_ms: f64,
    pub locdit_ms: f64,
    pub locenc_ms: f64,
    pub vae_ms: f64,
    pub ttfa_ms: f64,
    pub wall_ms: f64,
    pub audio_sec: f64,
    pub rtf: f64,
    pub ar_threads: usize,
    pub vocoder_threads: usize,
    pub loc_enc_backend: String,
    pub cpu_loc_enc_loaded: bool,
}

#[derive(Debug, Clone, Default)]
pub struct VoxCpmBatchStats {
    pub sentences: usize,
    pub batch_size: usize,
    pub total_patches: usize,
    pub audio_sec: f64,
    pub prefill_ms: f64,
    pub lm_ms: f64,
    pub locdit_ms: f64,
    pub locenc_ms: f64,
    pub vae_ms: f64,
    pub ttfa_ms: f64,
    pub wall_ms: f64,
    pub rtf: f64,
    pub peak_rss_mb: f64,
    pub execution_profile: String,
    pub loc_dit_backend: String,
    pub loc_enc_backend: String,
    pub cpu_loc_dit_loaded: bool,
    pub cpu_loc_enc_loaded: bool,
    pub loc_dit_b4_active: bool,
    pub loc_enc_b4_active: bool,
    pub per_sentence_patches: Vec<usize>,
}


struct EncodePatchesCtx<'a> {
    pool: &'a ClusterThreadPool,
    arena: &'a StaticArena,
    perf_hint: PerfHint,
    enc_seq: &'a mut [f32],
    enc_cls: &'a mut [f32],
    scratch: &'a mut MiniCpmScratch,
}

struct DitWorkspace<'a> {
    dit_bufs: Option<&'a mut LocDiTBuffers>,
    scratch: &'a mut MiniCpmScratch,
}

struct PrefilledSentence {
    target_text_len: usize,
    prefill_len: usize,
    effective_max_len: usize,
    base_kv: KvCache,
    res_kv: KvCache,
    lm_hidden: Vec<f32>,
    res_hidden: Vec<f32>,
    prefix_cond: Vec<f32>,
}

/// Zero-copy `VoxCPM 1.5` / `VoxCPM2` inference engine borrowing weights from `QttsContainer` & `RepackCache`.
pub struct VoxCpm15Engine<'a> {
    execution_profile: ExecutionProfile,
    pub dims: VoxCpm15Dims,
    pub tokenizer: Arc<VoxCpmTokenizer>,
    backend: KleidiCpuBackend,
    rope: LongRopeTable,
    embed_tokens: EmbeddingTable<'a>,
    /// CPU `base_lm` weights: `None` when `external_lm` is active (single-owner residency!).
    base_lm: Option<MiniCpmBackbone<'a>>,
    /// CPU `residual_lm` weights: `None` when `external_lm` is active (single-owner residency!).
    residual_lm: Option<MiniCpmBackbone<'a>>,
    /// CPU `LocEnc` weights (`feat_encoder.*` + `enc_to_lm_proj`): `None` when `external_loc_enc_b1`
    /// is active (single-owner residency, saving ~115 MB RSS!).
    feat_encoder: Option<VoxCpmLocEnc<'a>>,
    /// CPU `LocDiT` weights: `None` when `external_loc_dit` is active (single-owner residency!).
    feat_decoder: Option<VoxCpmLocDiT<'a>>,
    pub(crate) catalog: observation::Catalog,
    /// Optional external static-KV Full-NPU LM accelerator (`base_lm` + `residual_lm`).
    external_lm: Option<Arc<dyn LmBackboneAccel>>,
    /// Optional external B=1 `PatchDiffusionSolver` (e.g. QNN HTP plugin).
    external_loc_dit: Option<Arc<dyn PatchDiffusionSolver>>,
    /// Optional external B=4 `PatchDiffusionSolver` (e.g. QNN HTP plugin).
    external_loc_dit_b4: Option<Arc<dyn PatchDiffusionSolver>>,
    /// Optional external B=1 `PatchEncoder` (e.g. QNN HTP `LocEnc` plugin).
    external_loc_enc_b1: Option<Arc<dyn PatchEncoder>>,
    /// Optional external B=4 `PatchEncoder` (e.g. QNN HTP `LocEnc` plugin).
    external_loc_enc_b4: Option<Arc<dyn PatchEncoder>>,
    fsq_layer: FsqLayer<'a>,
    lm_to_dit_proj: BiasedLinear<'a>,
    res_to_dit_proj: BiasedLinear<'a>,
    fusion_concat_proj: Option<BiasedLinear<'a>>,
    stop_predictor: StopPredictor<'a>,
    pub audio_vae: AudioVaeDecoder<'a>,
}

impl<'a> VoxCpm15Engine<'a> {
    pub fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
    ) -> Result<Self, TtsError> {
        let shared = VoxCpmSharedCache::from_qtts(container)?;
        Self::load_with_bundle(container, repack, isa, &shared, &VoxCpmHtpBundle::cpu_only())
    }

    pub fn load_with_shared(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
        shared: &VoxCpmSharedCache,
    ) -> Result<Self, TtsError> {
        Self::load_with_bundle(container, repack, isa, shared, &VoxCpmHtpBundle::cpu_only())
    }

    /// Load `VoxCpm15Engine` with a resolved `VoxCpmHtpBundle` (`LocDiT` B=1/B=4 + optional `LocEnc` B=1/B=4).
    ///
    /// Enforces single-owner weight residency:
    /// - When `bundle.loc_dit_b1.is_some()`, skips loading CPU `feat_decoder.*`.
    /// - When `bundle.loc_enc_b1.is_some()`, skips loading CPU `feat_encoder.*` & `enc_to_lm_proj`.
    pub fn load_with_bundle(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
        shared: &VoxCpmSharedCache,
        bundle: &VoxCpmHtpBundle,
    ) -> Result<Self, TtsError> {
        Self::load_with_bundle_and_precision(
            container,
            repack,
            isa,
            shared,
            bundle,
            VocoderPrecision::Auto,
        )
    }

    pub fn load_with_bundle_and_precision(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        isa: IsaTier,
        shared: &VoxCpmSharedCache,
        bundle: &VoxCpmHtpBundle,
        vocoder_precision: VocoderPrecision,
    ) -> Result<Self, TtsError> {
        let dims = VoxCpm15Dims::from_qtts(container)?;
        let tokenizer = Arc::clone(&shared.tokenizer);
        let backend = KleidiCpuBackend::new(isa);

        let rope_len = dims.max_length.clamp(512, 4096);
        let rope = LongRopeTable::new(
            dims.head_dim,
            rope_len,
            dims.rope_theta,
            dims.max_position_embeddings,
            dims.original_max_position_embeddings,
            &dims.short_factor,
        );

        let embed_tokens = container.load_embedding("base_lm.embed_tokens.weight")?;
        let is_npu_only_slim = container
            .metadata
            .model_config
            .get("npu_only")
            .and_then(|v| v.as_bool())
            == Some(true);
        if is_npu_only_slim
            && (bundle.lm_backbone.is_none()
                || bundle.loc_enc_b1.is_none()
                || bundle.loc_dit_b1.is_none())
        {
            return Err(TtsError::InvalidModel(
                "NPU-only slim VoxCPM2 bundle requires Full-NPU acceleration (CPU fallback weights omitted)".into(),
            ));
        }
        // Single-owner weight residency: skip CPU base_lm & residual_lm whenever Full-NPU LM is active!
        let base_lm = if bundle.lm_backbone.is_some() {
            None
        } else {
            Some(MiniCpmBackbone::load(
                container,
                repack,
                &MiniCpmSpec {
                    prefix: "base_lm",
                    num_layers: dims.base_lm_layers,
                    hidden_size: dims.hidden_size,
                    intermediate_size: dims.intermediate_size,
                    num_heads: dims.num_heads,
                    num_kv_heads: dims.num_kv_heads,
                    head_dim: dims.head_dim,
                    use_rope: true,
                },
                &dims,
            )?)
        };
        let residual_lm = if bundle.lm_backbone.is_some() {
            None
        } else {
            Some(MiniCpmBackbone::load(
                container,
                repack,
                &MiniCpmSpec {
                    prefix: "residual_lm",
                    num_layers: dims.residual_lm_layers,
                    hidden_size: dims.hidden_size,
                    intermediate_size: dims.intermediate_size,
                    num_heads: dims.num_heads,
                    num_kv_heads: dims.num_kv_heads,
                    head_dim: dims.head_dim,
                    use_rope: !dims.residual_lm_no_rope,
                },
                &dims,
            )?)
        };
        // Single-owner weight residency: skip CPU LocEnc whenever external LocEnc B=1 is active!
        let feat_encoder = if bundle.loc_enc_b1.is_some() {
            None
        } else {
            Some(VoxCpmLocEnc::load(container, repack, &dims)?)
        };
        // Single-owner weight residency: skip CPU LocDiT binding whenever external solver is active!
        let feat_decoder = if bundle.loc_dit_b1.is_some() {
            None
        } else {
            Some(VoxCpmLocDiT::load(container, repack, &dims, &backend)?)
        };
        let fsq_layer = FsqLayer::load(container, repack, dims.fsq_scale)?;
        let lm_to_dit_proj = container.load_biased_linear(repack, "lm_to_dit_proj")?;
        let res_to_dit_proj = container.load_biased_linear(repack, "res_to_dit_proj")?;
        let fusion_concat_proj = if dims.is_v2 {
            Some(container.load_biased_linear(repack, "fusion_concat_proj")?)
        } else {
            None
        };
        let stop_predictor = StopPredictor::load(container, repack)?;
        let h = dims.hidden_size;
        let enc_h = dims.enc_hidden_size;
        let dit_h = dims.dit_hidden_size;
        if let Some(enc) = feat_encoder.as_ref() {
            if !enc.in_proj.weight.matches(enc_h, dims.feat_dim)
                || !enc.enc_to_lm_proj.weight.matches(h, enc_h)
            {
                return Err(TtsError::InvalidModel(
                    "inconsistent VoxCPM feat_encoder projection".into(),
                ));
            }
        }
        if !fsq_layer.in_proj.weight.matches(dims.fsq_latent_dim, h)
            || !fsq_layer.out_proj.weight.matches(h, dims.fsq_latent_dim)
            || !lm_to_dit_proj.weight.matches(dit_h, h)
            || !res_to_dit_proj.weight.matches(dit_h, h)
            || fusion_concat_proj
                .as_ref()
                .is_some_and(|p| !p.weight.matches(h, 2 * h))
            || !stop_predictor.stop_proj.weight.matches(h, h)
            || !stop_predictor.stop_head.matches(2, h)
        {
            return Err(TtsError::InvalidModel(
                "inconsistent VoxCPM feature, FSQ or stop projection".into(),
            ));
        }
        let audio_vae = AudioVaeDecoder::load_with_precision(container, &dims, vocoder_precision)?;

        Ok(Self {
            execution_profile: bundle.profile,
            dims,
            tokenizer,
            backend,
            rope,
            embed_tokens,
            base_lm,
            residual_lm,
            feat_encoder,
            feat_decoder,
            catalog: {
                use observation::Op;
                let mut catalog = bundle.catalog;
                if bundle.lm_backbone.is_none() { catalog.cpu(&[Op::P0, Op::P1, Op::Res]); }
                if bundle.loc_dit_b1.is_none() { catalog.cpu(&[Op::Dit]); }
                if bundle.loc_enc_b1.is_none() { catalog.cpu(&[Op::Enc]); }
                catalog.publish();
                catalog
            },
            external_lm: bundle.lm_backbone.clone(),
            external_loc_dit: bundle.loc_dit_b1.clone(),
            external_loc_dit_b4: bundle.loc_dit_b4.clone(),
            external_loc_enc_b1: bundle.loc_enc_b1.clone(),
            external_loc_enc_b4: bundle.loc_enc_b4.clone(),
            fsq_layer,
            lm_to_dit_proj,
            res_to_dit_proj,
            fusion_concat_proj,
            stop_predictor,
            audio_vae,
        })
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    #[inline]
    fn cpu_backend<'b>(&'b self, pool: &'b ClusterThreadPool, arena: &'b StaticArena) -> CpuBackend<'b> {
        CpuBackend::new(&self.backend, pool, arena)
    }

    pub fn execution_profile(&self) -> ExecutionProfile {
        self.execution_profile
    }

    /// Name of the active `LocDiT` diffusion backend (`"cpu"` or plugin backend name e.g. `"qnn-htp-v69"`).
    pub fn loc_dit_backend_name(&self) -> &str {
        self.external_loc_dit
            .as_ref()
            .map(|s| s.backend_name())
            .unwrap_or("cpu")
    }

    /// Name of the active `LocEnc` backend (`"cpu"` or plugin backend name e.g. `"qnn-htp-v69"`).
    pub fn loc_enc_backend_name(&self) -> &str {
        self.external_loc_enc_b1
            .as_ref()
            .map(|e| e.backend_name())
            .unwrap_or("cpu")
    }

    /// Returns true if CPU `feat_decoder` weights are bound (`false` under single-owner NPU offload).
    pub fn has_cpu_loc_dit(&self) -> bool {
        self.feat_decoder.is_some()
    }

    /// Returns true if CPU `feat_encoder` weights are bound (`false` under single-owner NPU offload).
    pub fn has_cpu_loc_enc(&self) -> bool {
        self.feat_encoder.is_some()
    }

    pub fn has_loc_dit_b4(&self) -> bool {
        self.external_loc_dit_b4.is_some()
    }

    pub fn has_loc_enc_b4(&self) -> bool {
        self.external_loc_enc_b4.is_some()
    }

    /// Static KV sequence length limit of the active external (HTP) LM backbone, if offloaded.
    pub fn external_lm_max_seq(&self) -> Option<usize> {
        self.external_lm.as_ref().map(|lm| lm.max_seq())
    }

    fn encode_patches(
        &self,
        ctx: &mut EncodePatchesCtx<'_>,
        batch_size: usize,
        patches: &[f32],
        out_embeds: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let p = self.dims.patch_size;
        let d = self.dims.feat_dim;
        let pd = p * d;
        let h = self.dims.hidden_size;
        if batch_size > 1 {
            if let Some(enc_b4) = self.external_loc_enc_b4.as_ref() {
                let enc_in = PatchEncodeInput {
                    batch_size,
                    patch_size: p,
                    feat_dim: d,
                    patch_feat: patches,
                    perf_hint: ctx.perf_hint,
                };
                return encode_patches_checked(enc_b4.as_ref(), &enc_in, out_embeds, cancel);
            }
        }
        if let Some(ext_enc) = self.external_loc_enc_b1.as_ref() {
            for j in 0..batch_size {
                let enc_in = PatchEncodeInput {
                    batch_size: 1,
                    patch_size: p,
                    feat_dim: d,
                    patch_feat: &patches[j * pd..(j + 1) * pd],
                    perf_hint: ctx.perf_hint,
                };
                encode_patches_checked(
                    ext_enc.as_ref(),
                    &enc_in,
                    &mut out_embeds[j * h..(j + 1) * h],
                    cancel,
                )?;
            }
            Ok(())
        } else if let Some(cpu_enc) = self.feat_encoder.as_ref() {
            let probe = observation::Probe::start(observation::Op::Enc);
            let cpu = self.cpu_backend(ctx.pool, ctx.arena);
            let mut bufs = LocEncBuffers {
                seq_buf: ctx.enc_seq,
                cls_buf: ctx.enc_cls,
                scratch: ctx.scratch,
            };
            cpu_enc
                .encode_patches_batch(&cpu, &self.rope, patches, &mut bufs, out_embeds, cancel)
                .inspect_err(|err| probe.record_error(err))?;
            probe.finish(out_embeds);
            Ok(())
        } else {
            Err(TtsError::Internal(
                "VoxCPM engine has neither CPU nor external LocEnc encoder".into(),
            ))
        }
    }

    fn encode_single_patch(
        &self,
        ctx: &mut EncodePatchesCtx<'_>,
        patch: &[f32],
        out_embed: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        self.encode_patches(ctx, 1, patch, out_embed, cancel)
    }

    fn solve_loc_dit_patches(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        input: &PatchSolveInput<'_>,
        ws: &mut DitWorkspace<'_>,
        out_patches: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let n_act = input.batch_size;
        let pd = input.patch_size * input.feat_dim;
        let mu_dim = if self.dims.is_v2 {
            2 * self.dims.dit_hidden_size
        } else {
            self.dims.dit_hidden_size
        };
        if n_act > 1 {
            if let Some(solver_b4) = self.external_loc_dit_b4.as_ref() {
                return solve_patches_checked(solver_b4.as_ref(), input, out_patches, pool, cancel);
            }
        }
        if let Some(solver_b1) = self.external_loc_dit.as_ref() {
            for a in 0..n_act {
                let single = PatchSolveInput {
                    batch_size: 1,
                    mu: &input.mu[a * mu_dim..(a + 1) * mu_dim],
                    prefix_cond: &input.prefix_cond[a * pd..(a + 1) * pd],
                    init_noise: &input.init_noise[a * pd..(a + 1) * pd],
                    ..*input
                };
                solve_patches_checked(
                    solver_b1.as_ref(),
                    &single,
                    &mut out_patches[a * pd..(a + 1) * pd],
                    pool,
                    cancel,
                )?;
            }
            Ok(())
        } else if let (Some(cpu_dit), Some(bufs)) = (self.feat_decoder.as_ref(), ws.dit_bufs.as_deref_mut()) {
            let cpu = self.cpu_backend(pool, arena);
            let mut dit_state = (bufs, &mut *ws.scratch);
            for a in 0..n_act {
                cpu_dit.sample_patch_with_noise(
                    &cpu,
                    &self.rope,
                    &LocDiTSampleInput {
                        mu: &input.mu[a * mu_dim..(a + 1) * mu_dim],
                        prefix_cond: &input.prefix_cond[a * pd..(a + 1) * pd],
                        init_noise: &input.init_noise[a * pd..(a + 1) * pd],
                        n_timesteps: input.steps,
                        cfg_value: input.cfg_scale,
                        use_cfg_zero_star: input.use_cfg_zero_star,
                    },
                    &mut dit_state,
                    &mut out_patches[a * pd..(a + 1) * pd],
                    cancel,
                )?;
            }
            Ok(())
        } else {
            Err(TtsError::Internal(
                "VoxCPM engine has neither CPU nor external LocDiT solver".into(),
            ))
        }
    }

    /// Resolve the active voice prompt for the given generation config.
    fn resolve_active_prompt<'c>(&self, cfg: &'c VoxCpmGenerateConfig) -> Option<&'c VoxCpmVoicePrompt> {
        let ref_only_ok = self.dims.is_v2 && cfg.use_ref_audio_prefix_cache;
        cfg.prompt.as_ref().filter(|pr| {
            !pr.prompt_patches.is_empty() && (ref_only_ok || !pr.prompt_text.trim().is_empty())
        })
    }

    /// Solve a single deterministic `PatchSolveInput` through the active LocDiT backend
    /// (CPU `VoxCpmLocDiT` or external `PatchDiffusionSolver`), for isolated stage benchmarking.
    pub fn solve_loc_dit_patch(
        &self,
        pool: &ClusterThreadPool,
        input: &PatchSolveInput<'_>,
        out_patch: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if let Some(solver) = self.external_loc_dit.as_ref() {
            return solve_patches_checked(solver.as_ref(), input, out_patch, pool, cancel);
        }
        let Some(cpu_dit) = self.feat_decoder.as_ref() else {
            return Err(TtsError::Internal(
                "VoxCPM engine has neither CPU nor external LocDiT solver".into(),
            ));
        };
        if input.batch_size != 1 {
            return Err(TtsError::InvalidArgument(format!(
                "CPU LocDiT solver currently supports batch_size=1, got {}",
                input.batch_size
            )));
        }
        let arena = StaticArena::new(4 * 1024 * 1024);
        let mut scratch = MiniCpmScratch::default();
        let mut dit_bufs = LocDiTBuffers::new(
            self.dims.dit_hidden_size,
            self.dims.patch_size,
            self.dims.feat_dim,
            self.dims.is_v2,
        );
        let cpu = self.cpu_backend(pool, &arena);
        cpu_dit.sample_patch_with_noise(
            &cpu,
            &self.rope,
            &LocDiTSampleInput {
                mu: input.mu,
                prefix_cond: input.prefix_cond,
                init_noise: input.init_noise,
                n_timesteps: input.steps,
                cfg_value: input.cfg_scale,
                use_cfg_zero_star: input.use_cfg_zero_star,
            },
            &mut (&mut dit_bufs, &mut scratch),
            out_patch,
            cancel,
        )?;
        if !out_patch.iter().all(|v| v.is_finite()) {
            return Err(TtsError::Internal(
                "CPU LocDiT produced non-finite output".into(),
            ));
        }
        Ok(())
    }

    /// Pre-encode acoustic prompt patches via `feat_encoder` (`LocEnc` -> `enc_to_lm_proj`) ONCE
    /// so every subsequent voice-locked sentence skips `LocEnc` prefill work completely!
    pub fn preencode_prompt_patches(
        &self,
        pool: &ClusterThreadPool,
        patches: &[Vec<f32>],
        perf_hint: PerfHint,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        let h = self.dims.hidden_size;
        let enc_h = self.dims.enc_hidden_size;
        let p = self.dims.patch_size;
        let pd = p * self.dims.feat_dim;
        let arena = StaticArena::new(4 * 1024 * 1024);
        let mut scratch = MiniCpmScratch::default();
        let mut enc_seq = vec![0.0f32; (1 + p) * enc_h];
        let mut out = vec![0.0f32; patches.len() * h];
        for (a, patch) in patches.iter().enumerate() {
            if patch.len() != pd {
                return Err(TtsError::InvalidArgument(format!(
                    "VoxCPM prompt patch dim mismatch: got {}, expected {pd}",
                    patch.len()
                )));
            }
            let mut enc_ctx = EncodePatchesCtx {
                pool,
                arena: &arena,
                perf_hint,
                enc_seq: &mut enc_seq,
                enc_cls: &mut [],
                scratch: &mut scratch,
            };
            self.encode_single_patch(
                &mut enc_ctx,
                patch,
                &mut out[a * h..(a + 1) * h],
                cancel,
            )?;
        }
        Ok(out)
    }

}

/// Cold-start onset precision boost (`2b`): patches 0 and 1 start from zero `prefix_cond` and
/// carry sentence-initial voiceless fricatives / plosives. When running standard Euler CFM
/// (`!dit_mean_mode`) at fast steady-state step counts (e.g. `base_steps = 6`), elevate the first
/// 2 patches to the official 10-step diffusion precision; steady patches (`step >= 2`) keep
/// `base_steps`.
#[inline]
pub(crate) fn effective_patch_diffusion_steps(
    step: usize,
    base_steps: usize,
    dit_mean_mode: bool,
) -> usize {
    if !dit_mean_mode && step < 2 && base_steps >= 4 {
        base_steps.max(10)
    } else {
        base_steps
    }
}


#[cfg(test)]
mod onset_step_tests {
    use super::effective_patch_diffusion_steps;

    #[test]
    fn boosts_first_two_patches_in_standard_euler_mode() {
        assert_eq!(effective_patch_diffusion_steps(0, 6, false), 10);
        assert_eq!(effective_patch_diffusion_steps(1, 6, false), 10);
        assert_eq!(effective_patch_diffusion_steps(2, 6, false), 6);
        assert_eq!(effective_patch_diffusion_steps(10, 6, false), 6);
        assert_eq!(effective_patch_diffusion_steps(0, 12, false), 12);
    }

    #[test]
    fn does_not_boost_mean_mode_or_tiny_step_counts() {
        assert_eq!(effective_patch_diffusion_steps(0, 6, true), 6);
        assert_eq!(effective_patch_diffusion_steps(1, 6, true), 6);
        assert_eq!(effective_patch_diffusion_steps(0, 2, false), 2);
        assert_eq!(effective_patch_diffusion_steps(0, 3, false), 3);
    }
}

