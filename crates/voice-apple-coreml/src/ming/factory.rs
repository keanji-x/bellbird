//! [`ModelFactory`] loading `ming_dense` `.qtts` packages with the static CoreML ANE backend.
//!
//! 100% safe Rust (0 `unsafe`). Upgrades `AllowSelfProbe("apple")` to the authoritative
//! `NpuCapability::apple_ane()` token before invoking [`MingPipeline::load_with_backend_and_flow_steps`].

use std::sync::Arc;

use voice_contract::TtsError;
use voice_ming::MingPipeline;
use voice_models::factory::{OutputMode, TtsFactory};
use voice_runtime::{AccelBackend, LoadedModel, ModelFactory, ModelLoadRequest, NpuPolicy, WeightPackage};

use crate::common::{
    check_accel_policy, check_ane_policy, check_bundle_requirements, resolve_bundle_dir,
};
use crate::ffi::is_apple_ane_available;
use crate::ming::backend::CoreMlMingBackend;
use crate::ming::bundle::validate_ming_coreml_bundle;

/// Default DiT Euler flow steps for Apple ANE: 6 steps noticeably reduce the high-frequency
/// artifacts seen at 3 steps while remaining well above 2.6x real-time.
pub const APPLE_MING_FLOW_STEPS: usize = 6;

/// [`ModelFactory`] implementation for Ming 3.0 TTS 0.5B on Apple Silicon (CoreML ANE).
#[derive(Clone, Copy)]
pub struct AppleMingModelFactory(pub OutputMode);

impl std::fmt::Debug for AppleMingModelFactory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mode = match self.0 {
            OutputMode::Contract => "Contract",
            OutputMode::Native => "Native",
        };
        f.debug_tuple("AppleMingModelFactory").field(&mode).finish()
    }
}

impl TtsFactory for AppleMingModelFactory {
    type Pipeline = MingPipeline;
}

impl ModelFactory for AppleMingModelFactory {
    fn supports_arch(&self, arch: &str) -> bool {
        arch == "ming_dense"
    }

    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::ExclusiveNpu
    }

    fn load(&self, req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
        check_accel_policy(req.config.accel.policy)?;
        let authorized_npu = check_ane_policy(&req.device.npu, is_apple_ane_available())?;
        let bundle_dir = resolve_bundle_dir(req);
        let pkg = match &req.package {
            Some(existing) => Arc::clone(existing),
            None => Arc::new(WeightPackage::open(req.source)?),
        };
        let validated = validate_ming_coreml_bundle(&bundle_dir, Some(pkg.model_fingerprint))?;
        check_bundle_requirements(&validated.requirements, &authorized_npu)?;

        let backend: Arc<dyn AccelBackend> = Arc::new(CoreMlMingBackend::new(validated));
        // Pass the upgraded authoritative Apple ANE capability so MingPipeline::activate_npu
        // sees `Authoritative("coreml", "coreml:ane")` rather than `AllowSelfProbe("apple")`.
        let mut profile = req.device.clone();
        profile.npu = authorized_npu;

        let pipeline = MingPipeline::load_with_backend_and_flow_steps(
            pkg,
            backend,
            bundle_dir,
            profile,
            Arc::clone(&req.thermal),
            req.config.accel.initial_perf_hint,
            self.0,
            APPLE_MING_FLOW_STEPS,
        )?;
        crate::perf::emit_apple_hw_sample(None);
        Ok(Arc::new(pipeline))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU8;
    use voice_contract::ModelSource;
    use voice_hal::{DeviceProfile, NpuCapability};
    use voice_runtime::{AccelPolicy, ModelLoadConfig};

    #[test]
    fn factory_declares_ming_dense_exclusive_npu_and_rejects_cpu_only() {
        let factory = AppleMingModelFactory(OutputMode::Contract);
        assert!(factory.supports_arch("ming_dense"));
        assert!(!factory.supports_arch("ace_music"));
        assert!(!factory.supports_arch("voxcpm2"));
        assert_eq!(factory.npu_policy(), NpuPolicy::ExclusiveNpu);

        let thermal = Arc::new(AtomicU8::new(0));
        let device = DeviceProfile::probe();
        let mut config = ModelLoadConfig::default();
        config.accel.policy = AccelPolicy::CpuOnly;
        let req = ModelLoadRequest {
            source: &ModelSource::FilePath("nonexistent.qtts".into()),
            package: None,
            cache_dir: std::path::Path::new("nonexistent_cache"),
            device: &device,
            thermal,
            config,
        };
        assert!(matches!(
            factory.load(&req),
            Err(TtsError::InvalidArgument(_))
        ));
    }

    #[test]
    fn factory_checks_allow_self_probe_and_fails_closed_without_ane() {
        let candidate = NpuCapability::allow_self_probe("apple");
        assert!(check_ane_policy(&candidate, false).is_err());
        assert_eq!(
            check_ane_policy(&candidate, true).unwrap(),
            NpuCapability::apple_ane()
        );
        assert!(check_ane_policy(&NpuCapability::allow_self_probe("other"), true).is_err());
        assert!(check_ane_policy(&NpuCapability::denied("sim"), true).is_err());
        assert!(check_ane_policy(&NpuCapability::qualcomm(79, true), true).is_err());
    }

    #[test]
    fn apple_ming_flow_steps_is_six_and_within_bounds() {
        assert_eq!(APPLE_MING_FLOW_STEPS, 6);
        assert!((1..=voice_ming::MAX_FLOW_STEPS).contains(&APPLE_MING_FLOW_STEPS));
    }
}
