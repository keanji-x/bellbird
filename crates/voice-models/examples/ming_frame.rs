//! Device fixture runner. Pass the bundle fingerprint independently of the manifest.
use std::{path::Path, sync::Arc};
use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::AccelPluginLibrary;
use voice_models::ming::AcousticStep;
use voice_runtime::accel::{AccelBackendHealth, AccelTarget, PerfHint, PluginAccelBackend};

fn read<const N: usize>(file: &str) -> [f32; N] {
    let bytes = std::fs::read(file).unwrap();
    assert_eq!(bytes.len(), N * 4);
    std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}
fn main() -> Result<(), TtsError> {
    let fp = std::env::args().nth(1).expect("32 hex digit fingerprint");
    assert!(fp.len() == 32 && fp.is_ascii());
    let id = std::array::from_fn(|i| u8::from_str_radix(&fp[2 * i..2 * i + 2], 16).unwrap());
    let dir = std::env::current_dir().unwrap();
    let lib = AccelPluginLibrary::load_qnn_for_arch(&dir, 79).map_err(TtsError::Internal)?;
    let backend = PluginAccelBackend::new(
        Arc::new(lib),
        dir.clone(),
        AccelTarget::from_tag("qnn:v79").unwrap(),
        Arc::new(AccelBackendHealth::new()),
    );
    let (h, prev, noise) = (read("condition"), read("previous"), read("noise"));
    let mut first = None;
    for _ in 0..2 {
        let model = AcousticStep::open(&backend, &dir.join("bundle"), id, PerfHint::Balanced)?;
        let cancelled = CancelToken::new();
        cancelled.cancel();
        assert!(matches!(
            model.advance(&h, &prev, noise, &cancelled),
            Err(TtsError::Cancelled)
        ));
        let result = model.advance(&h, &prev, noise, &CancelToken::new())?;
        assert_eq!(*first.get_or_insert(result), result);
        println!(
            "cancel ok, latent={} embedding={}",
            result.0[0], result.1[0]
        );
        for (name, values) in [
            ("latent.bin", result.0.as_slice()),
            ("feedback.bin", result.1.as_slice()),
        ] {
            std::fs::write(
                Path::new(name),
                values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        }
    }
    Ok(())
}
