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
use crate::config::AceConfig;
use crate::pipeline::{
    AceMusicCapabilities, AceMusicPipeline, GeneratedSongInfo, MusicProgress, MusicRequest,
};
use crate::vk_decoder::VK_ACE_MODE_FP32;

pub type DeferredRefFn<'a> = &'a mut dyn FnMut() -> Option<Vec<f32>>;
pub type LatentsCallback<'a> = &'a mut dyn FnMut(&[f32]);

/// Streaming callbacks passed to [`AceMusicRunner::generate_streaming`] and
/// [`AceMusicPipeline::generate_streaming`].
pub struct AceStreamHooks<'a> {
    pub on_progress: &'a mut dyn FnMut(MusicProgress),
    pub on_pcm_chunk: LatentsCallback<'a>,
    pub resolve_reference: Option<DeferredRefFn<'a>>,
    pub on_npu_released: Option<LatentsCallback<'a>>,
    pub on_decoder_mode_256: Option<&'a mut dyn FnMut(bool)>,
    pub on_lyric_alignment: Option<&'a mut dyn FnMut(&voice_align::lyric_align::LyricAlignmentTimeline)>,
}

impl<'a> AceStreamHooks<'a> {
    pub fn new(
        on_progress: &'a mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &'a mut dyn FnMut(&[f32]),
    ) -> Self {
        Self {
            on_progress,
            on_pcm_chunk,
            resolve_reference: None,
            on_npu_released: None,
            on_decoder_mode_256: None,
            on_lyric_alignment: None,
        }
    }

    pub fn with_deferred_ref(
        mut self,
        resolve_reference: &'a mut dyn FnMut() -> Option<Vec<f32>>,
    ) -> Self {
        self.resolve_reference = Some(resolve_reference);
        self
    }

    pub fn with_npu_released(mut self, on_npu_released: &'a mut dyn FnMut(&[f32])) -> Self {
        self.on_npu_released = Some(on_npu_released);
        self
    }

    pub fn with_decoder_mode_256(mut self, on_decoder_mode_256: &'a mut dyn FnMut(bool)) -> Self {
        self.on_decoder_mode_256 = Some(on_decoder_mode_256);
        self
    }

    pub fn with_lyric_alignment(
        mut self,
        on_lyric_alignment: &'a mut dyn FnMut(&voice_align::lyric_align::LyricAlignmentTimeline),
    ) -> Self {
        self.on_lyric_alignment = Some(on_lyric_alignment);
        self
    }
}

/// Lightweight streaming execution trait implemented by [`AceMusicPipeline`] and test mocks.
pub trait AceMusicRunner: Send + Sync {
    fn generate_streaming(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        hooks: &mut AceStreamHooks<'_>,
    ) -> Result<GeneratedSongInfo, TtsError>;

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

    fn recommended_segment_duration_ms(&self) -> u32 {
        0
    }

    fn resolve_segment_duration_ms(&self, _prompt: &crate::frontend::SongPrompt) -> u32 {
        0
    }

    fn capabilities(&self) -> Option<AceMusicCapabilities> {
        None
    }
}

impl AceMusicRunner for AceMusicPipeline {
    fn generate_streaming(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        hooks: &mut AceStreamHooks<'_>,
    ) -> Result<GeneratedSongInfo, TtsError> {
        AceMusicPipeline::generate_streaming(self, req, cancel, hooks)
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

    fn recommended_segment_duration_ms(&self) -> u32 {
        AceMusicPipeline::recommended_segment_duration_ms(self)
    }

    fn resolve_segment_duration_ms(&self, prompt: &crate::frontend::SongPrompt) -> u32 {
        AceMusicPipeline::resolve_segment_duration_ms(self, prompt)
    }

    fn capabilities(&self) -> Option<AceMusicCapabilities> {
        Some(AceMusicPipeline::capabilities(self))
    }
}

/// Runtime-managed ACE Music model holding a staged [`AceMusicPipeline`] and health state.
pub struct AceLoadedModel {
    pipeline: Arc<AceMusicPipeline>,
    model_id: String,
    healthy: Arc<AtomicBool>,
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
        }
    }

    pub fn pipeline(&self) -> &Arc<AceMusicPipeline> {
        &self.pipeline
    }

    pub fn recommended_segment_duration_ms(&self) -> u32 {
        self.pipeline.recommended_segment_duration_ms()
    }

    pub fn resolve_segment_duration_ms(&self, prompt: &crate::frontend::SongPrompt) -> u32 {
        self.pipeline.resolve_segment_duration_ms(prompt)
    }

    pub fn capabilities(&self) -> AceMusicCapabilities {
        self.pipeline.capabilities()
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
        self.pipeline.residency_state()
    }

    fn memory_footprint(&self) -> MemoryFootprint {
        self.pipeline.memory_footprint()
    }

    fn park_npu(&self) -> Result<(), TtsError> {
        self.pipeline.park_resident_npu()
    }

    fn activate_npu(&self) -> Result<(), TtsError> {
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
        cfg.verify_against_backend(&backend)?;
        let model_id = pkg.metadata.model_id.clone();
        let assets = Arc::new(AceAssets::from_container(pkg)?);
        cfg.verify_against_assets(&assets)?;
        let backend_arc: Arc<dyn AccelBackend> = Arc::new(backend);
        let pipeline = Arc::new(
            AceMusicPipeline::open_with_backend(
                assets,
                req.config.accel.plugin_dir.as_deref(),
                bundle_dir,
                cfg,
                VK_ACE_MODE_FP32,
                Some(backend_arc),
            )?
            .with_thermal(Arc::clone(&req.thermal))
            .with_npu(req.device.npu),
        );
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
