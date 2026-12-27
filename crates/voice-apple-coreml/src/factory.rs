//! [`ModelFactory`] loading `ace_music` `.qtts` packages with the static CoreML ANE backend.
//!
//! Completes the PR-1 `AllowSelfProbe { vendor: "apple" } -> NpuCapability::apple_ane()`
//! contract: HAL stays vendor-agnostic, while this adapter respects `AccelPolicy::CpuOnly`,
//! self-probes physical ANE presence, and validates the complete bundle before pipeline creation.

use std::path::PathBuf;
use std::sync::Arc;

use voice_ace::assets::{AceAssets, ACE_ARCH};
use voice_ace::pipeline::{AceLoadedModel, AceMusicPipeline};
use voice_contract::TtsError;
use voice_hal::{AccelAuthPolicy, NpuCapability};
use voice_runtime::accel::BundleRequirements;
use voice_runtime::package::QttsContainer;
use voice_runtime::{
    AccelBackend, AccelPolicy, LoadedModel, ModelFactory, ModelLoadRequest, NpuPolicy,
};

use crate::backend::CoreMlAccelBackend;
use crate::bundle::validate_coreml_bundle;
use crate::ffi::is_apple_ane_available;
use crate::vocoder::CoreMlLatentDecoder;

/// Verify HAL policy and CoreML self-probe, upgrading `AllowSelfProbe("apple")` to the
/// authoritative [`NpuCapability::apple_ane()`] token.
pub(crate) fn check_ane_policy(
    npu: &NpuCapability,
    ane_available: bool,
) -> Result<NpuCapability, TtsError> {
    match npu.auth_policy {
        AccelAuthPolicy::Denied { reason } => Err(TtsError::InvalidModel(format!(
            "Apple ANE denied by HAL policy: {reason}"
        ))),
        AccelAuthPolicy::AllowSelfProbe { vendor } => {
            if vendor != "apple" {
                return Err(TtsError::InvalidModel(format!(
                    "CoreML backend requires apple self-probe policy, got vendor={vendor:?}"
                )));
            }
            if !ane_available {
                return Err(TtsError::InvalidModel(
                    "CoreML ANE runtime is unavailable on this device".into(),
                ));
            }
            Ok(NpuCapability::apple_ane())
        }
        AccelAuthPolicy::Authoritative {
            backend_id,
            target_tag,
            ..
        } => {
            if backend_id != "coreml" || target_tag != "coreml:ane" {
                return Err(TtsError::InvalidModel(format!(
                    "CoreML backend unauthorized for backend={backend_id:?} target={target_tag:?}"
                )));
            }
            if !ane_available {
                return Err(TtsError::InvalidModel(
                    "CoreML ANE runtime is unavailable on this device".into(),
                ));
            }
            Ok(NpuCapability::apple_ane())
        }
    }
}

pub(crate) fn check_bundle_requirements(
    requirements: &BundleRequirements,
    authorized_npu: &NpuCapability,
) -> Result<(), TtsError> {
    requirements
        .check_device(authorized_npu)
        .map_err(|reason| {
            TtsError::InvalidModel(format!("CoreML bundle requirements not met: {reason}"))
        })
}

pub(crate) fn check_accel_policy(policy: AccelPolicy) -> Result<(), TtsError> {
    if policy == AccelPolicy::CpuOnly {
        return Err(TtsError::InvalidArgument(
            "model requires an accelerator".into(),
        ));
    }
    Ok(())
}

fn resolve_bundle_dir(req: &ModelLoadRequest<'_>) -> PathBuf {
    req.config
        .accel
        .graph_dir
        .as_deref()
        .or(req.config.accel.plugin_dir.as_deref())
        .unwrap_or(req.cache_dir)
        .to_path_buf()
}

/// [`ModelFactory`] implementation for ACE Music Flash on Apple Silicon (CoreML ANE).
#[derive(Debug, Default, Clone, Copy)]
pub struct AppleAceModelFactory;

impl ModelFactory for AppleAceModelFactory {
    fn supports_arch(&self, arch: &str) -> bool {
        arch == ACE_ARCH
    }

    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::ExclusiveNpu
    }

    fn load(&self, req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
        check_accel_policy(req.config.accel.policy)?;
        let authorized_npu = check_ane_policy(&req.device.npu, is_apple_ane_available())?;
        let bundle_dir = resolve_bundle_dir(req);
        let validated = validate_coreml_bundle(&bundle_dir)?;
        check_bundle_requirements(&validated.requirements, &authorized_npu)?;

        let cfg = validated.cfg;
        if cfg.short_dit.is_some() {
            return Err(TtsError::InvalidModel(
                "short_dit is not supported by the CoreML ANE backend".into(),
            ));
        }
        let pkg = match &req.package {
            Some(existing) => Arc::clone(existing),
            None => Arc::new(QttsContainer::open(req.source)?),
        };
        let model_id = pkg.metadata.model_id.clone();
        let assets = Arc::new(AceAssets::from_container(pkg)?);
        cfg.verify_against_assets(&assets)?;
        if cfg.dspark.is_some() && assets.dspark_markov().is_none() {
            return Err(TtsError::InvalidModel(
                "bundle declares dspark but .qtts is missing ace.dspark.markov_blob".into(),
            ));
        }

        let backend =
            CoreMlAccelBackend::from_ace_config_with_cpu_stages(&cfg, validated.cpu_stages);
        cfg.verify_against_backend(&backend)?;
        let backend_arc: Arc<dyn AccelBackend> = Arc::new(backend);
        let vocoder = Arc::new(CoreMlLatentDecoder::open_bundle(&bundle_dir)?);

        let pipeline = Arc::new(
            AceMusicPipeline::with_backend_and_decoder(
                assets,
                bundle_dir,
                cfg,
                backend_arc,
                vocoder,
            )
            .with_thermal(Arc::clone(&req.thermal))
            .with_npu(authorized_npu),
        );
        crate::perf::emit_apple_hw_sample(None);
        Ok(Arc::new(AceLoadedModel::new(pipeline, model_id)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factory_declares_ace_music_exclusive_npu_and_rejects_cpu_only() {
        let factory = AppleAceModelFactory;
        assert!(factory.supports_arch(ACE_ARCH));
        assert!(!factory.supports_arch("voxcpm2"));
        assert!(!factory.supports_arch("ming_dense"));
        assert_eq!(factory.npu_policy(), NpuPolicy::ExclusiveNpu);
        assert!(matches!(
            check_accel_policy(AccelPolicy::CpuOnly),
            Err(TtsError::InvalidArgument(_))
        ));
        assert!(check_accel_policy(AccelPolicy::Auto).is_ok());
        assert!(check_accel_policy(AccelPolicy::FullAccel).is_ok());
    }

    #[test]
    fn ane_policy_transitions_fail_closed_and_upgrade_self_probe() {
        assert!(check_ane_policy(&NpuCapability::denied("apple_simulator_no_ane"), true).is_err());

        let candidate = NpuCapability::allow_self_probe("apple");
        assert!(check_ane_policy(&candidate, false).is_err());
        let upgraded = check_ane_policy(&candidate, true).expect("upgrade should succeed");
        assert_eq!(upgraded, NpuCapability::apple_ane());

        assert!(check_ane_policy(&NpuCapability::allow_self_probe("other"), true).is_err());
        assert!(check_ane_policy(&NpuCapability::qualcomm(79, true), true).is_err());

        assert!(check_ane_policy(&NpuCapability::apple_ane(), false).is_err());
        assert_eq!(
            check_ane_policy(&NpuCapability::apple_ane(), true).unwrap(),
            NpuCapability::apple_ane()
        );

        // Bundle requirement checks fail fast on unsupported VTCM requirements.
        let apple = NpuCapability::apple_ane();
        assert!(check_bundle_requirements(&BundleRequirements::default(), &apple).is_ok());
        assert!(check_bundle_requirements(
            &BundleRequirements {
                requires_fp16: true,
                min_vtcm_mb: 0,
            },
            &apple
        )
        .is_ok());
        assert!(check_bundle_requirements(
            &BundleRequirements {
                requires_fp16: true,
                min_vtcm_mb: 4,
            },
            &apple
        )
        .is_err());
    }
}
