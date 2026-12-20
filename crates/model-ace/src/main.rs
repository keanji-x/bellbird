//! Fixed-shape V79 integration probe. All neural stages go through Bellbird.
mod bench;
mod music;
use model_ace::Flash;
use std::{fs, sync::Arc, time::Instant};
use voice_contract::CancelToken;
use voice_hal::DeviceProfile;
use voice_runtime::EngineRuntime;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn load(name: &str, len: usize) -> Result<Vec<f32>> {
    let data = fs::read(name)?;
    if data.len() != len * 4 {
        return Err(format!("bad size for {name}").into());
    }
    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}
fn save(name: &str, x: &[f32]) -> Result<()> {
    Ok(fs::write(
        name,
        x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )?)
}
struct Trial {
    runtime: EngineRuntime,
    arch: u16,
    cancel: CancelToken,
}
impl Trial {
    fn group<T>(&self, ids: &[&str], f: impl FnOnce(&Flash) -> Result<T>) -> Result<T> {
        let runtime = &self.runtime;
        let model = Arc::new(Flash::open(&std::env::current_dir()?, ids, self.arch)?);
        let handle = runtime.register_loaded(model)?;
        let result = (|| {
            let _lease = runtime.acquire_npu_lease(handle)?;
            let model = runtime.get_typed::<Flash>(handle)?;
            if runtime.npu_owner() != Some(handle) {
                return Err("missing exclusive NPU owner".into());
            }
            f(&model)
        })();
        runtime.unload(handle)?;
        result
    }
    fn chain(&self, ids: &[&str], mut x: Vec<f32>) -> Result<Vec<f32>> {
        self.group(ids, |model| {
            for id in ids {
                x = model.run(id, &x, &self.cancel)?;
            }
            Ok(x)
        })
    }
    fn encode(&self) -> Result<()> {
        for (name, n, ids) in [
            ("lyrics", 27, ["lyrics0", "lyrics1", "words2"]),
            ("prompt", 122, ["prompt0", "prompt1", "prompt2"]),
        ] {
            let output = self.chain(&ids, load(&format!("{name}.emb"), n * 1024)?)?;
            save(&format!("{name}.encoded"), &output)?;
        }
        Ok(())
    }
    fn flow(&self) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut packed = load("condition", 6058 * 128)?;
        const SIZE: usize = 128 * 128;
        let pos = SIZE + 256;
        packed[pos..pos + 122 * 1024].copy_from_slice(&load("prompt.encoded", 122 * 1024)?);
        packed[pos + 122 * 1024..pos + 149 * 1024]
            .copy_from_slice(&load("lyrics.encoded", 27 * 1024)?);
        let ids = music::read_ids("sample.ids")?;
        let mut table = fs::File::open("dit_emb")?;
        let start = packed.len() - 128 * 512;
        for (i, id) in ids.iter().enumerate() {
            let mut bytes = [0; 2048];
            table.seek(SeekFrom::Start((*id * 2048) as u64))?;
            table.read_exact(&mut bytes)?;
            for (j, b) in bytes.as_chunks::<4>().0.iter().enumerate() {
                packed[start + i * 512 + j] = f32::from_le_bytes(*b);
            }
        }
        let graphs = [
            "front", "flow0", "flow1", "flow2", "flow3", "flow4", "flow5", "tail",
        ];
        let state = packed[..SIZE].to_vec();
        self.group(&graphs, |model| {
            let mut predict = |state: &[f32], t: f32| -> Result<Vec<f32>> {
                packed[..SIZE].copy_from_slice(state);
                for i in 0..128 {
                    let theta = t * (-10000_f32.ln() * i as f32 / 128.).exp();
                    packed[SIZE + i] = theta.cos();
                    packed[SIZE + 128 + i] = theta.sin();
                }
                let mut x = model.run(graphs[0], &packed, &self.cancel)?;
                for id in &graphs[1..] {
                    x = model.run(id, &x, &self.cancel)?;
                }
                if x.len() != SIZE {
                    return Err("bad velocity size".into());
                }
                Ok(x)
            };

            let result = ab3(state, &mut predict)?;
            save("latent.out", &result)
        })
    }
}
fn ab3(
    mut x: Vec<f32>,
    predict: &mut impl FnMut(&[f32], f32) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let mut last = Vec::new();
    let mut older = Vec::new();
    for step in 0..15 {
        let t = 1. - step as f32 / 15.;
        let v = predict(&x, t)?;
        if step == 0 {
            let mid: Vec<_> = x.iter().zip(&v).map(|(x, v)| x - v / 30.).collect();
            let slope = predict(&mid, t - 1. / 30.)?;
            for (x, s) in x.iter_mut().zip(slope) {
                *x -= s / 15.;
            }
        } else {
            for j in 0..x.len() {
                let s = if step == 1 {
                    (3. * v[j] - last[j]) / 2.
                } else {
                    (23. * v[j] - 16. * last[j] + 5. * older[j]) / 12.
                };
                x[j] -= s / 15.;
            }
        }
        older = last;
        last = v;
    }
    Ok(x)
}
fn main() -> Result<()> {
    let device = DeviceProfile::probe();
    let arch = device.npu.qualcomm_arch().ok_or("no authorized Hexagon")?;
    if arch != 79 {
        return Err("this fixture targets v79".into());
    }
    let trial = Trial {
        runtime: EngineRuntime::new(device),
        arch,
        cancel: CancelToken::new(),
    };
    let arg = std::env::args()
        .nth(1)
        .ok_or("expected probe, text, replay, music, flow, decode or song")?;
    if let Some(tag) = arg.strip_prefix("bench-") {
        return bench::measure(&trial, tag);
    }
    let modes = if arg == "song" {
        vec!["text", "music", "flow", "decode"]
    } else {
        vec![arg.as_str()]
    };
    for mode in modes {
        let start = Instant::now();
        match mode {
            "probe" | "decode" => {
                let (input, output) = if mode == "probe" {
                    ("0.latent.f32", "0.spectrum.f32")
                } else {
                    ("latent.out", "song.spectrum.f32")
                };
                save(
                    output,
                    &trial.chain(&["ace.decoder"], load(input, 128 * 128)?)?,
                )?;
            }
            "text" => trial.encode()?,
            "music" | "replay" => music::generate(&trial, mode == "replay")?,
            "flow" => trial.flow()?,
            _ => return Err("unknown stage".into()),
        }
        if trial.runtime.npu_owner().is_some() || !trial.runtime.list_models().is_empty() {
            return Err("unreleased model".into());
        }
        println!("{mode} released, active elapsed {:?}", start.elapsed());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constant_velocity_is_integrated_over_unit_interval() {
        let mut passes = 0;
        let y = ab3(vec![1., -1.], &mut |_, _| {
            passes += 1;
            Ok(vec![0.75, -0.5])
        })
        .unwrap();
        assert_eq!(passes, 16);
        assert!((y[0] - 0.25).abs() < 1e-5 && (y[1] + 0.5).abs() < 1e-5);
    }
    #[test]
    fn failed_prediction_stops_solver() {
        let mut passes = 0;
        assert!(ab3(vec![1.], &mut |_, _| {
            passes += 1;
            Err("interrupted".into())
        })
        .is_err());
        assert_eq!(passes, 1);
    }
}
