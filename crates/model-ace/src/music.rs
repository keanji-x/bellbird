//! Model-owned recurrent buffers: each pass through a shared layer gets its own slot.
use super::{load, save, Result, Trial};
use std::io::{Read, Seek, SeekFrom, Write};
const WIDTH: usize = 2048;
const PREFIX: usize = 200;
const TOKENS: usize = 128;
const CAP: usize = PREFIX + TOKENS;
const VOCAB: usize = 32768;
const STATE: usize = 3 * (3 * 6144 + 16 * 128 * 128) + 2 * CAP * 512;
const CTRL: usize = 512;
const VISITS: [usize; 8] = [0, 1, 2, 3, 2, 3, 4, 5];
const IDS: [&str; 9] = [
    "music0", "music1", "music2", "music3", "music4", "music5", "write", "inject", "head",
];

pub fn read_ids(path: &str) -> Result<Vec<usize>> {
    let s = std::fs::read_to_string(path)?;
    let ids = s
        .split_whitespace()
        .map(str::parse)
        .collect::<std::result::Result<Vec<usize>, _>>()?;
    if ids.len() != TOKENS || ids.iter().any(|&i| i >= VOCAB) {
        return Err("invalid music sequence".into());
    }
    Ok(ids)
}
fn control(pos: usize) -> [f32; CTRL] {
    let mut row = [0.; CTRL];
    for j in 0..32 {
        let theta = pos as f64 * 1e7_f64.powf(-(j as f64) / 32.);
        row[j] = theta.cos() as f32;
        row[j + 32] = theta.sin() as f32;
    }
    row[64..64 + CAP - 1 - pos].fill(-10000.);
    row
}
fn choose(mut scores: Vec<f32>, history: &[usize], seed: &mut u64) -> usize {
    for &i in history.iter().rev().take(50) {
        scores[i] = if scores[i] < 0. {
            scores[i] * 1.2
        } else {
            scores[i] / 1.2
        };
    }
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.select_nth_unstable_by(100, |&i, &j| {
        scores[j].total_cmp(&scores[i]).then(i.cmp(&j))
    });
    order.truncate(100);
    order.sort_unstable_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
    let max = scores[order[0]];
    let mut total = 0.;
    for &i in &order {
        scores[i] = (scores[i] - max).exp();
        total += scores[i];
    }
    let mut sum = 0.;
    for &i in &order {
        sum += scores[i];
        if sum >= total * 0.95 {
            break;
        }
    }
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut draw = ((*seed >> 40) as f32 / 16777216.) * sum;
    for &i in &order {
        draw -= scores[i];
        if draw < 0. {
            return i;
        }
    }
    order[0]
}
pub(super) fn generate(trial: &Trial, replay: bool) -> Result<()> {
    let prefix = load("lm.prefix", PREFIX * WIDTH)?;
    let initial = load("loop_initial", CAP * WIDTH)?;
    let mut table = std::fs::File::open("music_emb")?;
    let fixed = if replay {
        Some(read_ids("reference.ids")?)
    } else {
        None
    };
    let mut seed = 43;
    let mut history = Vec::new();
    let mut output = std::fs::File::create(if replay { "replay.ids" } else { "sample.ids" })?;
    let mut states: Vec<_> = (0..8).map(|_| vec![0.; WIDTH + CTRL + STATE]).collect();
    let mut scratch = vec![0.; WIDTH + CTRL + STATE];
    trial.group(&IDS, |model| {
        let mut x = vec![0.; WIDTH];
        let mut write = Vec::new();
        for pos in 0..CAP - 1 {
            if pos < PREFIX {
                x.copy_from_slice(&prefix[pos * WIDTH..(pos + 1) * WIDTH]);
            }
            let ctrl = control(pos);
            for (slot, &i) in VISITS.iter().enumerate() {
                if i == 2 {
                    if slot == 2 {
                        write = model.run("write", &x, &trial.cancel)?;
                        x.copy_from_slice(&initial[pos * WIDTH..(pos + 1) * WIDTH]);
                    }
                    x.extend_from_slice(&write);
                    x = model.run("inject", &x, &trial.cancel)?;
                }
                let state = &mut states[slot];
                state[..WIDTH].copy_from_slice(&x);
                state[WIDTH..WIDTH + CTRL].copy_from_slice(&ctrl);
                model.run_into(IDS[i], state, &mut scratch, CTRL, &trial.cancel)?;
                if scratch.len() != WIDTH + CTRL + STATE {
                    return Err("cache shape mismatch".into());
                }
                x.copy_from_slice(&scratch[CTRL..CTRL + WIDTH]);
                std::mem::swap(state, &mut scratch);
            }
            if pos + 1 < PREFIX {
                continue;
            }
            let logits = model.run("head", &x, &trial.cancel)?;
            if logits.len() != VOCAB {
                return Err("bad logit length".into());
            }
            let id = if let Some(ref fixed) = fixed {
                let idx = history.len();
                save(&format!("scores{idx}.f32"), &logits)?;
                fixed[idx]
            } else {
                choose(logits, &history, &mut seed)
            };
            history.push(id);
            writeln!(output, "{id}")?;
            if history.len() == TOKENS {
                break;
            }
            table.seek(SeekFrom::Start((id * WIDTH * 4) as u64))?;
            let mut buf = [0; WIDTH * 4];
            table.read_exact(&mut buf)?;
            for (a, b) in x.iter_mut().zip(buf.as_chunks::<4>().0.iter()) {
                *a = f32::from_le_bytes(*b);
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn causal_bias_and_rotary() {
        for pos in [0, 199, 200, 326] {
            let row = control(pos);
            assert!(row[64..64 + CAP - pos - 1].iter().all(|&v| v == -10000.));
            assert!(row[64 + CAP - pos - 1..64 + CAP].iter().all(|&v| v == 0.));
            for i in 0..32 {
                assert!((row[i] * row[i] + row[32 + i] * row[32 + i] - 1.).abs() < 1e-5);
            }
        }
    }
    #[test]
    fn top_k_sampling_rejects_excluded_tail() {
        let mut values = vec![-100.; VOCAB];
        values[50] = 100.;
        assert_eq!(choose(values, &[], &mut 43), 50);
    }
}
