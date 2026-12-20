//! Repeated real subgraph calls with a fixed input. Excludes file I/O.
use super::{wall_ms, load, save, Result, Trial};
use std::collections::BTreeMap;

#[derive(serde::Deserialize)]
struct AuditShape {
    inputs: BTreeMap<String, Vec<usize>>,
    #[serde(default)]
    pf_inputs: Option<BTreeMap<String, Vec<usize>>>,
}

pub(super) fn measure(trial: &Trial, tag: &str) -> Result<()> {
    let (file, count, repeats) = match tag {
        "music0" => (Some("lm1.f32"), 9220 * 128, 20),
        "music0.pf8" => (Some("lm8.f32"), 9360 * 128, 20),
        "flow0" => (Some("dit.0.0"), 279 * 2048, 12),
        "ace.decoder" => (Some("0.latent.f32"), 128 * 128, 3),
        _ => {
            let audit: AuditShape = serde_json::from_slice(&std::fs::read(format!("{tag}/audit.json"))?)?;
            let dims = audit.inputs.values().next().ok_or("missing input")?;
            let n: usize = dims.iter().product();
            (None, n, 10)
        }
    };
    let x = match file {
        Some(f) => load(f, count)?,
        None => vec![0.01f32; count],
    };
    let pf_len: Option<usize> = if file.is_none() {
        let audit: AuditShape = serde_json::from_slice(&std::fs::read(format!("{tag}/audit.json"))?)?;
        audit.pf_inputs.and_then(|m| m.values().next().map(|d| d.iter().product()))
    } else {
        None
    };

    let start = wall_ms();
    trial.group(&[tag], |model| {
        println!("load_ms={:.2}", wall_ms() - start);
        let mut y = Vec::new();
        for i in 0..=repeats {
            let t = wall_ms();
            model.run_into(tag, &x, &mut y, 0, &trial.cancel)?;
            println!("run={i} inference_ms={:.3}", wall_ms() - t);
        }
        if let Some(plen) = pf_len {
            let xp = vec![0.01f32; plen];
            let mut yp = Vec::new();
            for i in 0..=5 {
                let t = wall_ms();
                model.run_into(tag, &xp, &mut yp, 0, &trial.cancel)?;
                println!("pf_run={i} inference_ms={:.3}", wall_ms() - t);
            }
        }
        if file.is_some() {
            save(&format!("{tag}.bird"), &y)?;
        }
        Ok(())
    })
}
