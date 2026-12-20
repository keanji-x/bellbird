//! TTS-specific type recovery belongs above the modality-neutral runtime.
use crate::{voxcpm15::VoxCpmModelFactory, VoicePipeline};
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

/// Single list for both runtime discovery and native/contract initialization.
/// Mock is deliberately excluded from package dispatch, even in all-feature builds.
pub fn packaged_tts(output: OutputMode) -> impl Iterator<Item = TtsRegistration> {
    [
        TtsRegistration::new(crate::ming::MingFactory(output)),
        TtsRegistration::new(match output {
            OutputMode::Contract => VoxCpmModelFactory::contract(),
            OutputMode::Native => VoxCpmModelFactory::native(),
        }),
    ]
    .into_iter()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{MockModelFactory, MockPipeline};

    #[test]
    fn output_modes_share_the_same_package_dispatch() {
        for mode in [OutputMode::Native, OutputMode::Contract] {
            for arch in [
                "ming_dense",
                "voxcpm2",
                "voxcpm15",
                "mock",
                "prosody_lm",
                "unknown",
            ] {
                let count = packaged_tts(mode)
                    .filter(|e| e.factory().supports_arch(arch))
                    .count();
                assert_eq!(
                    count,
                    usize::from(matches!(arch, "ming_dense" | "voxcpm2" | "voxcpm15"))
                );
            }
        }
    }

    #[test]
    fn registration_preserves_identity_and_rejects_wrong_pipeline() {
        let model: Arc<dyn LoadedModel> = Arc::new(MockPipeline::new());
        let mock = TtsRegistration::new(MockModelFactory);
        let voice = mock.pipeline(&model).unwrap();
        assert!(std::ptr::addr_eq(Arc::as_ptr(&voice), Arc::as_ptr(&model)));
        let vox = TtsRegistration::new(VoxCpmModelFactory::native());
        assert!(matches!(
            vox.pipeline(&model),
            Err(TtsError::InvalidModel(_))
        ));
        assert!(vox.factory().supports_arch("voxcpm2"));
        assert!(!vox.factory().supports_arch("ming"));
    }
}
