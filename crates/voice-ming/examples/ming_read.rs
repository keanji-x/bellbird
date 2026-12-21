//! Run with explicit plugin directory, graph bundle, QTTS, output PCM and body text.
use std::{io::Write, path::Path, sync::Arc, time::Instant};
use voice_contract::{CancelToken, ModelSource, SynthesisRequest, ThermalLevel, TtsError};
use voice_hal::DeviceProfile;
use voice_ming::{MingFactory, MingPipeline};
use voice_models::{factory::OutputMode, VoicePipeline};
use voice_runtime::{EngineRuntime, ModelLoadConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 6 {
        return Err("usage: ming_read PLUGIN_DIR GRAPH_DIR MODEL.qtts OUT.pcm TEXT".into());
    }
    let mut device = DeviceProfile::probe();
    #[cfg(not(target_os = "android"))]
    if std::env::var("VOICE_LITERT_ALLOW_CPU").as_deref() == Ok("1") {
        device = device.with_npu(voice_hal::NpuCapability::allow_self_probe("host"));
    }
    let rt = EngineRuntime::new(device);
    rt.register_factory(Arc::new(MingFactory(OutputMode::Contract)));
    let mut config = ModelLoadConfig::default();
    config.accel.plugin_dir = Some(Path::new(&a[1]).canonicalize()?);
    config.accel.graph_dir = Some(Path::new(&a[2]).canonicalize()?);
    let t = Instant::now();
    let handle = rt.load_package(&ModelSource::FilePath(a[3].clone()), Path::new("."), config)?;
    let model = rt.get_typed::<MingPipeline>(handle)?;
    println!(
        "loaded {:?}, {} Hz",
        t.elapsed(),
        model.output_sample_rate()
    );
    let request = SynthesisRequest {
        text: a[5].clone(),
        voice_id: model.list_voices()[0].voice_id.clone(),
        speech_rate: 1.,
    };
    {
        let _lease = rt.acquire_npu_lease(handle)?;
        assert!(rt.park(handle).is_err());
        let token = CancelToken::new();
        token.cancel();
        assert!(matches!(
            model.synthesize_stream(request.clone(), token, ThermalLevel::None),
            Err(TtsError::Cancelled)
        ));
        let t = Instant::now();
        let mut stream =
            model.synthesize_stream(request, CancelToken::new(), ThermalLevel::None)?;
        let mut output = std::fs::File::create_new(&a[4])?;
        let mut buf = [0; 4096];
        let mut n = 0;
        while let Some(chunk) = stream.read_pcm_into(&mut buf)? {
            if n == 0 {
                println!("first pcm {:?}", t.elapsed());
            }
            output.write_all(&buf[..chunk.bytes_written as usize])?;
            n += chunk.bytes_written as usize;
            if chunk.is_final {
                break;
            }
        }
        assert!(n > 0);
        println!("{n} PCM bytes in {:?}", t.elapsed());
    }
    rt.park(handle)?;
    drop(model);
    rt.unload(handle)?;
    println!("park/unload OK");
    Ok(())
}
