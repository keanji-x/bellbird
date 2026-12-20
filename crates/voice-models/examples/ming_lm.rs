//! Compare one LM step and all appended KV rows with a fixed CPU fixture.
use voice_contract::{CancelToken, ModelSource, TtsError};
use voice_hal::{ClusterRole, ClusterThreadPool, DeviceProfile};
use voice_models::ming::backbone::{Backbone, State};
use voice_nn::CpuBackend;
use voice_runtime::package::WeightPackage;

fn read(name: &str) -> Vec<f32> {
    let b = std::fs::read(name).unwrap();
    assert!(b.len().is_multiple_of(4));
    b.as_chunks::<4>().0.iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect()
}

fn main() -> Result<(), TtsError> {
    let pkg = WeightPackage::open(&ModelSource::FilePath("ming.qtts".into()))?;
    let lm = Backbone::load(&pkg)?;
    let profile = DeviceProfile::probe();
    let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));
    let cpu = CpuBackend::pool_only(&pool);
    let mut s = State::default();
    let pos = read("check.pos")[0] as usize;
    assert!(pos < 255);
    let past = read("check.cache");
    for (j, rows) in past.as_chunks::<{255 * 64}>().0.iter().enumerate() {
        let (k, v) = s.cache.layer_mut(j / 4);
        let dst = if j % 4 < 2 { k } else { v };
        for i in 0..pos {
            let off = i * 128 + j % 2 * 64;
            dst[off..off + 64].copy_from_slice(&rows[i * 64..i * 64 + 64]);
        }
    }
    s.cache.set_len(pos);
    let x = read("check.x").try_into().unwrap();
    let cancel = CancelToken::new();
    cancel.cancel();
    assert!(matches!(
        lm.step(&cpu, &mut s, x, &cancel),
        Err(TtsError::Cancelled)
    ));
    assert_eq!(s.cache.len(), pos);
    let y = lm.step(&cpu, &mut s, x, &CancelToken::new())?;
    let mut result = y.to_vec();
    for i in 0..24 {
        let (k, v) = s.cache.layer(i);
        result.extend(&k[pos * 128..]);
        result.extend(&v[pos * 128..]);
    }
    let prompt = lm.prompt("清晨五点半，青石镇的第一班渡船还没有开。")?;
    println!(
        "position {pos}, prompt {}, output {}, cancel OK",
        prompt.len(),
        y[0]
    );
    result.extend(prompt.into_iter().flatten());
    std::fs::write(
        "row.bin",
        result
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    Ok(())
}
