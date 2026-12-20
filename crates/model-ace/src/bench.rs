//! Repeated real subgraph calls with a fixed input. Excludes file I/O.
use super::{load, save, Result, Trial};
use std::time::SystemTime;

pub(super) fn measure(trial: &Trial, tag: &str) -> Result<()> {
    let (file, count, repeats) = match tag {
        "music0" => ("lm1.f32", 9220 * 128, 20),
        "music0.pf8" => ("lm8.f32", 9360 * 128, 20),
        "flow0" => ("dit.0.0", 279 * 2048, 12),
        "ace.decoder" => ("0.latent.f32", 128 * 128, 3),
        _ => return Err("unsupported benchmark graph".into()),
    };
    let x = load(file, count)?;
    let start = SystemTime::now();
    trial.group(&[tag], |model| {
        println!("load_ms={}", start.elapsed()?.as_secs_f64() * 1000.);
        let mut y = Vec::new();
        for i in 0..=repeats {
            let t = SystemTime::now();
            model.run_into(tag, &x, &mut y, 0, &trial.cancel)?;
            println!(
                "run={i} inference_ms={}",
                t.elapsed()?.as_secs_f64() * 1000.
            );
        }
        save(&format!("{tag}.bird"), &y)
    })
}
