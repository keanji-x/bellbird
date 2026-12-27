//! App Store compliant static library wrapper for Bellbird on Apple Silicon (iOS 18+ / macOS 15+).
//!
//! Zero `dlopen` and zero parallel C-ABI: re-exports [`voice_engine::ffi`] verbatim so iOS hosts
//! link against the exact same `voice_engine.h` + `bellbird_bridge.h` contract as Android/desktop,
//! and registers [`voice_apple_coreml::AppleAceModelFactory`] into `voice-service`.

use std::sync::Arc;

use voice_apple_coreml::{query_apple_thermal_level, AppleAceModelFactory};
use voice_contract::ThermalLevel;

pub use voice_engine::ffi::*;

/// Register Apple Silicon accelerator factories (CoreML ANE for ACE Music) with `voice-service`.
///
/// On Apple targets this is also invoked automatically by `+[BellbirdAppleBackendLoader load]`
/// when the host app links with `-ObjC` or `-force_load`.
pub fn register_apple_backends() {
    voice_apple_coreml::perf::register_apple_os_log_sink();
    voice_engine::register_ace_model_factory(Arc::new(AppleAceModelFactory));
}

/// Idempotent 0-argument Apple Silicon backend registration hook declared in
/// `crates/voice-ios/include/bellbird_apple.h`.
///
/// Called automatically by `objc/ios_init.m` (`+[BellbirdAppleBackendLoader load]`) when the host
/// target links with `-ObjC` or `-force_load`. Host Swift/Flutter apps that may omit `-ObjC`
/// should also call `bellbird_register_apple_backends()` once explicitly at startup to guard
/// against dead-stripping. This is not a parallel inference C-ABI; all inference stays on
/// `voice_engine.h` / `bellbird_bridge.h`.
#[cfg(target_vendor = "apple")]
#[no_mangle]
pub extern "C" fn bellbird_register_apple_backends() {
    register_apple_backends();
}

/// Query current iOS/macOS `NSProcessInfo.thermalState` mapped to Bellbird [`ThermalLevel`].
pub fn apple_thermal_level() -> ThermalLevel {
    query_apple_thermal_level()
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_runtime::NpuPolicy;

    #[test]
    fn register_apple_backends_installs_coreml_ace_factory() {
        register_apple_backends();
        let factory = voice_engine::ace_model_factory();
        assert!(factory.supports_arch("ace_music"));
        assert!(!factory.supports_arch("voxcpm2"));
        assert_eq!(factory.npu_policy(), NpuPolicy::ExclusiveNpu);

        // Verify the registered factory is indeed AppleAceModelFactory (not the QNN default):
        // on non-Apple hosts it fails with an Apple/CoreML error rather than QNN.
        #[cfg(not(target_vendor = "apple"))]
        {
            use std::sync::atomic::AtomicU8;
            use voice_contract::ModelSource;
            use voice_hal::DeviceProfile;
            use voice_runtime::{ModelLoadConfig, ModelLoadRequest};

            let thermal = Arc::new(AtomicU8::new(0));
            let device = DeviceProfile::probe();
            let req = ModelLoadRequest {
                source: &ModelSource::FilePath("nonexistent.qtts".into()),
                package: None,
                cache_dir: std::path::Path::new("nonexistent_cache"),
                device: &device,
                thermal,
                config: ModelLoadConfig::default(),
            };
            let err = factory.load(&req).err().expect("non-Apple load must fail closed");
            let msg = err.to_string();
            assert!(
                msg.contains("Apple") || msg.contains("CoreML"),
                "expected Apple/CoreML factory error, got: {msg}"
            );
        }
        let _ = apple_thermal_level();
    }
}
