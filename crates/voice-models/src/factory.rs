//! TTS-specific type recovery belongs above the modality-neutral runtime.
use crate::VoicePipeline;
use std::sync::Arc;
use voice_contract::TtsError;
use voice_runtime::{LoadedModel, ModelFactory};

/// Bind each TTS factory to its concrete pipeline once, at registration.
pub trait TtsFactory: ModelFactory + 'static {
    type Pipeline: LoadedModel + VoicePipeline;
}

type Recover = fn(Arc<dyn LoadedModel>) -> Result<Arc<dyn VoicePipeline>, TtsError>;

pub struct TtsRegistration {
    factory: Arc<dyn ModelFactory>,
    recover: Recover,
}

impl TtsRegistration {
    pub fn new<F: TtsFactory>(factory: F) -> Self {
        Self {
            factory: Arc::new(factory),
            recover: |model| {
                model
                    .into_any_arc()
                    .downcast::<F::Pipeline>()
                    .map(|p| p as Arc<dyn VoicePipeline>)
                    .map_err(|_| {
                        TtsError::InvalidModel(format!(
                            "TTS factory {} returned an incompatible model",
                            std::any::type_name::<F>()
                        ))
                    })
            },
        }
    }

    pub fn factory(&self) -> &Arc<dyn ModelFactory> {
        &self.factory
    }

    /// Run in the runtime prepare callback, before publishing the protected slot.
    pub fn pipeline(
        &self,
        model: &Arc<dyn LoadedModel>,
    ) -> Result<Arc<dyn VoicePipeline>, TtsError> {
        (self.recover)(Arc::clone(model))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    Contract,
    Native,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{MockModelFactory, MockPipeline};
    use voice_runtime::{MemoryFootprint, ModelLoadRequest, NpuPolicy, ResidencyState};

    struct DummyModel;
    impl LoadedModel for DummyModel {
        fn model_id(&self) -> &str {
            "dummy"
        }
        fn arch(&self) -> &str {
            "dummy"
        }
        fn npu_policy(&self) -> NpuPolicy {
            NpuPolicy::CoResident
        }
        fn residency(&self) -> ResidencyState {
            ResidencyState::Active
        }
        fn memory_footprint(&self) -> MemoryFootprint {
            MemoryFootprint::default()
        }
        fn park_npu(&self) -> Result<(), TtsError> {
            Ok(())
        }
        fn activate_npu(&self) -> Result<(), TtsError> {
            Ok(())
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn into_any_arc(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync> {
            self
        }
    }

    struct OtherFactory;
    impl ModelFactory for OtherFactory {
        fn supports_arch(&self, arch: &str) -> bool {
            arch == "other"
        }
        fn npu_policy(&self) -> NpuPolicy {
            NpuPolicy::ExclusiveNpu
        }
        fn load(&self, _req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
            unreachable!()
        }
    }
    impl TtsFactory for OtherFactory {
        type Pipeline = MockPipeline;
    }

    #[test]
    fn registration_preserves_identity_and_rejects_wrong_pipeline() {
        let model: Arc<dyn LoadedModel> = Arc::new(MockPipeline::new());
        let mock = TtsRegistration::new(MockModelFactory);
        let voice = mock.pipeline(&model).unwrap();
        assert!(std::ptr::addr_eq(Arc::as_ptr(&voice), Arc::as_ptr(&model)));

        let dummy: Arc<dyn LoadedModel> = Arc::new(DummyModel);
        let other = TtsRegistration::new(OtherFactory);
        assert!(matches!(
            other.pipeline(&dummy),
            Err(TtsError::InvalidModel(_))
        ));
        assert!(other.factory().supports_arch("other"));
        assert!(!other.factory().supports_arch("mock"));
    }
}
