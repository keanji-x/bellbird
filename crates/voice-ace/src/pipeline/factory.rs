//! `EngineRuntime` factory and lifecycle adapter for ACE Music Flash (`model_arch == "ace_music"`).

use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use voice_contract::{CancelToken, TtsError};
use voice_runtime::package::QttsContainer;
use voice_runtime::{
    AccelBackend, LoadedModel, MemoryFootprint, ModelFactory, ModelLoadRequest, NpuPolicy,
    PluginAccelBackend, ResidencyState,
};

use crate::assets::{AceAssets, ACE_ARCH};
use crate::config::{resolve_decoder_backend, AceConfig, DecoderBackendChoice};
use crate::pipeline::{AceMusicPipeline, GeneratedSongInfo, MusicProgress, MusicRequest};
use crate::vk_decoder::{VkAceDecoder, VK_ACE_MODE_FP32};

/// Lightweight streaming execution trait implemented by [`AceMusicPipeline`] and test mocks.
pub trait AceMusicRunner: Send + Sync {
    fn generate_streaming(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<GeneratedSongInfo, TtsError>;

    fn generate_streaming_with_hooks(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
        _on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<GeneratedSongInfo, TtsError> {
        self.generate_streaming(req, cancel, on_progress, on_pcm_chunk)
    }

    fn generate_streaming_with_deferred_ref(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        resolve_reference: &mut dyn FnMut() -> Option<Vec<f32>>,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<GeneratedSongInfo, TtsError> {
        let mut req_copy;
        let effective_req = match resolve_reference() {
            Some(r) => {
                req_copy = req.clone();
                req_copy.initial_reference_latents = Some(r);
                &req_copy
            }
            None => req,
        };
        self.generate_streaming_with_hooks(
            effective_req,
            cancel,
            on_progress,
            on_pcm_chunk,
            on_npu_released,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_streaming_with_mode(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        resolve_reference: &mut dyn FnMut() -> Option<Vec<f32>>,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
        _on_decoder_mode_256: &mut dyn FnMut(bool),
    ) -> Result<GeneratedSongInfo, TtsError> {
        self.generate_streaming_with_deferred_ref(
            req,
            cancel,
            resolve_reference,
            on_progress,
            on_pcm_chunk,
            on_npu_released,
        )
    }

    fn is_healthy(&self) -> bool {
        true
    }

    fn warmup(&self, _req: &MusicRequest, cancel: &CancelToken) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        Ok(())
    }

    fn model_id(&self) -> &str {
        "ace-flash"
    }

    fn window_frames(&self) -> Option<usize> {
        None
    }

    fn decoder_supports_256(&self) -> bool {
        false
    }
}

impl AceMusicRunner for AceMusicPipeline {
    fn generate_streaming(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<GeneratedSongInfo, TtsError> {
        AceMusicPipeline::generate_streaming(self, req, cancel, on_progress, on_pcm_chunk)
    }

    fn generate_streaming_with_hooks(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<GeneratedSongInfo, TtsError> {
        AceMusicPipeline::generate_streaming_with_hooks(
            self, req, cancel, on_progress, on_pcm_chunk, on_npu_released,
        )
    }

    fn generate_streaming_with_deferred_ref(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        resolve_reference: &mut dyn FnMut() -> Option<Vec<f32>>,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<GeneratedSongInfo, TtsError> {
        AceMusicPipeline::generate_streaming_with_deferred_ref(
            self, req, cancel, resolve_reference, on_progress, on_pcm_chunk, on_npu_released,
        )
    }

    fn generate_streaming_with_mode(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        resolve_reference: &mut dyn FnMut() -> Option<Vec<f32>>,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
        on_decoder_mode_256: &mut dyn FnMut(bool),
    ) -> Result<GeneratedSongInfo, TtsError> {
        AceMusicPipeline::generate_streaming_with_mode(
            self,
            req,
            cancel,
            resolve_reference,
            on_progress,
            on_pcm_chunk,
            on_npu_released,
            on_decoder_mode_256,
        )
    }

    fn is_healthy(&self) -> bool {
        AceMusicPipeline::is_healthy(self)
    }

    fn warmup(&self, req: &MusicRequest, cancel: &CancelToken) -> Result<(), TtsError> {
        AceMusicPipeline::warmup(self, req, cancel)
    }

    fn window_frames(&self) -> Option<usize> {
        Some(self.config().frames)
    }

    fn decoder_supports_256(&self) -> bool {
        AceMusicPipeline::decoder_supports_256(self)
    }
}

/// Runtime-managed ACE Music model holding a staged [`AceMusicPipeline`] and health state.
pub struct AceLoadedModel {
    pipeline: Arc<AceMusicPipeline>,
    model_id: String,
    healthy: Arc<AtomicBool>,
    active: AtomicBool,
}

impl AceLoadedModel {
    pub fn new(pipeline: Arc<AceMusicPipeline>, model_id: impl Into<String>) -> Self {
        let model_id = model_id.into();
        let initial_health = pipeline.is_healthy();
        Self {
            pipeline,
            model_id: if model_id.is_empty() {
                "ace-flash".to_string()
            } else {
                model_id
            },
            healthy: Arc::new(AtomicBool::new(initial_health)),
            active: AtomicBool::new(true),
        }
    }

    pub fn pipeline(&self) -> &Arc<AceMusicPipeline> {
        &self.pipeline
    }

    pub fn mark_unhealthy(&self) {
        self.healthy.store(false, Ordering::Release);
    }
}

impl LoadedModel for AceLoadedModel {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn arch(&self) -> &str {
        ACE_ARCH
    }

    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::ExclusiveNpu
    }

    fn residency(&self) -> ResidencyState {
        if self.active.load(Ordering::Acquire) {
            ResidencyState::Active
        } else {
            ResidencyState::Parked
        }
    }

    fn memory_footprint(&self) -> MemoryFootprint {
        MemoryFootprint::default()
    }

    fn park_npu(&self) -> Result<(), TtsError> {
        self.pipeline.park_resident_npu()?;
        self.active.store(false, Ordering::Release);
        Ok(())
    }

    fn activate_npu(&self) -> Result<(), TtsError> {
        self.active.store(true, Ordering::Release);
        Ok(())
    }

    fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire) && self.pipeline.is_healthy()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

/// [`ModelFactory`] loading `ace_music` `.qtts` packages with an ABI v3 QNN plugin and lazy Vulkan decoder.
#[derive(Debug, Default, Clone, Copy)]
pub struct AceModelFactory;

impl ModelFactory for AceModelFactory {
    fn supports_arch(&self, arch: &str) -> bool {
        arch == ACE_ARCH
    }

    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::ExclusiveNpu
    }

    fn load(&self, req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
        let pkg = match &req.package {
            Some(existing) => Arc::clone(existing),
            None => Arc::new(QttsContainer::open(req.source)?),
        };
        let (backend, bundle_dir) =
            PluginAccelBackend::required(&req.device.npu, &req.config.accel, req.cache_dir, "qnn")?;
        let cfg = AceConfig::from_bundle_dir(&bundle_dir)?;
        let model_id = pkg.metadata.model_id.clone();
        let assets = Arc::new(AceAssets::from_container(pkg)?);
        cfg.verify_against_assets(&assets)?;
        let backend_arc: Arc<dyn AccelBackend> = Arc::new(backend);
        let pipeline = match resolve_decoder_backend(&cfg, &bundle_dir)? {
            DecoderBackendChoice::Npu => {
                let meta = cfg
                    .npu_decoder
                    .clone()
                    .ok_or_else(|| crate::invalid("npu_decoder metadata missing"))?;
                Arc::new(
                    AceMusicPipeline::with_backend_and_npu_decoder(
                        assets,
                        bundle_dir,
                        cfg,
                        backend_arc,
                        meta,
                    )
                    .with_thermal(Arc::clone(&req.thermal)),
                )
            }
            DecoderBackendChoice::Vulkan => {
                let decoder = Arc::new(VkAceDecoder::open_auto(
                    req.config.accel.plugin_dir.as_deref(),
                    assets.vk_decoder_blob()?,
                    VK_ACE_MODE_FP32,
                )?);
                let _ = assets.reclaim_vk_decoder_blob_pages();
                Arc::new(
                    AceMusicPipeline::with_backend_and_decoder(
                        assets,
                        bundle_dir,
                        cfg,
                        backend_arc,
                        decoder,
                    )
                    .with_thermal(Arc::clone(&req.thermal)),
                )
            }
        };
        Ok(Arc::new(AceLoadedModel::new(pipeline, model_id)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factory_declares_ace_music_exclusive_npu() {
        let factory = AceModelFactory;
        assert!(factory.supports_arch(ACE_ARCH));
        assert!(!factory.supports_arch("voxcpm2"));
        assert!(!factory.supports_arch("ming_dense"));
        assert_eq!(factory.npu_policy(), NpuPolicy::ExclusiveNpu);
    }
}
