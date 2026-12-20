//! Model-owned recurrent buffers: each pass through a shared layer gets its own slot.
use super::{load, save, wall_ms, Result, Trial};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

const WIDTH: usize = 2048;
const PREFIX: usize = 200;
const TOKENS: usize = 128;
const CAP: usize = PREFIX + TOKENS;
const VOCAB: usize = 32768;
const STATE_4L: usize = 3 * (3 * 6144 + 16 * 128 * 128) + 2 * CAP * 512;
const CTRL: usize = 512;
const VISITS_4L: [usize; 8] = [0, 1, 2, 3, 2, 3, 4, 5];
const IDS_4L: [&str; 9] = [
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

fn control_rows_direct(start: usize, n: usize) -> Vec<f32> {
    let mut buf = vec![0.; n * CTRL];
    for i in 0..n {
        let pos = start + i;
        let row = &mut buf[i * CTRL..(i + 1) * CTRL];
        for j in 0..32 {
            let theta = pos as f64 * 1e7_f64.powf(-(j as f64) / 32.);
            row[j] = theta.cos() as f32;
            row[j + 32] = theta.sin() as f32;
        }
        // Past KV slots [0..CAP): valid iff j < start.
        if start < CAP {
            row[64 + start..64 + CAP].fill(-10000.);
        }
        // Current chunk slots [CAP..CAP+n): valid iff j <= i.
        if i + 1 < n {
            row[64 + CAP + i + 1..64 + CAP + n].fill(-10000.);
        }
    }
    buf
}

fn control_rows(start: usize, n: usize) -> Vec<f32> {
    let mut buf = vec![0.; n * CTRL];
    for i in 0..n {
        let pos = start + i;
        let row = &mut buf[i * CTRL..(i + 1) * CTRL];
        for j in 0..32 {
            let theta = pos as f64 * 1e7_f64.powf(-(j as f64) / 32.);
            row[j] = theta.cos() as f32;
            row[j + 32] = theta.sin() as f32;
        }
        // Right-aligned causal mask matching cache_graph.controls(start, n, CAP).
        let valid_lo = CAP - n - start;
        let valid_hi = CAP - n + i;
        for j in 0..CAP {
            if j < valid_lo || j > valid_hi {
                row[64 + j] = -10000.;
            }
        }
    }
    buf
}

fn control(pos: usize) -> [f32; CTRL] {
    let v = control_rows(pos, 1);
    v.try_into().expect("control length")
}

/// Exact FP32 orthogonal loop injection on CPU (~2 us/row, avoids 2 FastRPC roundtrips/token).
fn ortho_inject_cpu(state: &mut [f32], update: &[f32], decay: &[f32], rows: usize) {
    for r in 0..rows {
        let s = &mut state[r * WIDTH..(r + 1) * WIDTH];
        let u = &update[r * WIDTH..(r + 1) * WIDTH];
        let mut max_abs = 0.01f32;
        for i in 0..WIDTH {
            s[i] *= decay[i];
            let a = u[i].abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let inv_scale = 1.0 / max_abs;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for i in 0..WIDTH {
            let sc = (u[i] * inv_scale) as f64;
            num += (s[i] as f64) * sc;
            den += sc * sc;
        }
        let eps = (0.001 * inv_scale) as f64;
        let factor = (num / (den + eps * eps)) as f32;
        for i in 0..WIDTH {
            let sc = u[i] * inv_scale;
            s[i] = (s[i] - sc * factor) + u[i];
        }
    }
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

fn generate_4l_fast(trial: &Trial, replay: bool) -> Result<()> {
    let prefix = load("lm.prefix", PREFIX * WIDTH)?;
    let initial = load("loop_initial", CAP * WIDTH)?;
    let decay = load("loop_decay", WIDTH)?;
    let mut table = std::fs::File::open("music_emb")?;
    let fixed = if replay {
        Some(read_ids("reference.ids")?)
    } else {
        None
    };
    let loop_depth: usize = std::env::var("ACE_LOOP_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let visits: Vec<usize> = match loop_depth {
        1 => vec![0, 1, 2, 3, 4, 5],
        2 => vec![0, 1, 2, 3, 2, 3, 4, 5],
        _ => return Err("unsupported ACE_LOOP_DEPTH (expected 1 or 2)".into()),
    };
    let pf_chunk: usize = std::env::var("ACE_PF_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let ids = ["music0", "music1", "music2", "music3", "music4", "music5", "write", "head"];
    let max_header = pf_chunk.max(1) * (WIDTH + CTRL);
    let buf_len = max_header + STATE_4L;

    let mut seed = 43;
    let mut history = Vec::new();
    let mut output = std::fs::File::create(if replay { "replay.ids" } else { "sample.ids" })?;
    let mut states: Vec<_> = (0..visits.len()).map(|_| vec![0.; buf_len]).collect();
    let mut scratch = vec![0.; buf_len];

    let t_open = wall_ms();
    trial.group(&ids, |model| {
        let t_loaded = wall_ms();
        let mut x = vec![0.; pf_chunk.max(1) * WIDTH];
        let mut write = Vec::new();

        let mut advance = |hidden: &mut Vec<f32>, pos: usize, n: usize| -> Result<()> {
            let ctrl = control_rows(pos, n);
            let in_len = n * (WIDTH + CTRL) + STATE_4L;
            let out_len = n * WIDTH + STATE_4L;
            let in_off = buf_len - in_len;
            let out_off = buf_len - out_len;
            for (slot, &shard_idx) in visits.iter().enumerate() {
                if shard_idx == 2 {
                    if slot == 2 {
                        write = model.run("write", hidden, &trial.cancel)?;
                        hidden.copy_from_slice(&initial[pos * WIDTH..(pos + n) * WIDTH]);
                    }
                    ortho_inject_cpu(hidden, &write, &decay, n);
                }
                let state = &mut states[slot];
                state[in_off..in_off + n * WIDTH].copy_from_slice(hidden);
                state[in_off + n * WIDTH..in_off + n * (WIDTH + CTRL)].copy_from_slice(&ctrl);
                model.run_into(ids[shard_idx], &state[in_off..], &mut scratch, out_off, &trial.cancel)?;
                hidden.copy_from_slice(&scratch[out_off..out_off + n * WIDTH]);
                std::mem::swap(state, &mut scratch);
            }
            Ok(())
        };

        let mut pos = 0usize;
        let mut last_hidden = vec![0.; WIDTH];
        while pos < PREFIX {
            let n = if pf_chunk > 1 && pos + pf_chunk <= PREFIX {
                pf_chunk
            } else {
                1
            };
            x.resize(n * WIDTH, 0.);
            x.copy_from_slice(&prefix[pos * WIDTH..(pos + n) * WIDTH]);
            advance(&mut x, pos, n)?;
            if pos + n == PREFIX {
                last_hidden.copy_from_slice(&x[(n - 1) * WIDTH..n * WIDTH]);
            }
            pos += n;
        }
        let t_prefill = wall_ms();

        let mut step_x = last_hidden;
        for step in 0..TOKENS {
            let logits = model.run("head", &step_x, &trial.cancel)?;
            if logits.len() != VOCAB {
                return Err("bad logit length".into());
            }
            let id = if let Some(ref fixed) = fixed {
                save(&format!("scores{step}.f32"), &logits)?;
                fixed[step]
            } else {
                choose(logits, &history, &mut seed)
            };
            history.push(id);
            writeln!(output, "{id}")?;
            if step + 1 == TOKENS {
                break;
            }
            table.seek(SeekFrom::Start((id * WIDTH * 4) as u64))?;
            let mut buf = [0; WIDTH * 4];
            table.read_exact(&mut buf)?;
            for (a, b) in step_x.iter_mut().zip(buf.as_chunks::<4>().0.iter()) {
                *a = f32::from_le_bytes(*b);
            }
            advance(&mut step_x, PREFIX + step, 1)?;
        }
        let t_done = wall_ms();
        let decode_ms = t_done - t_prefill;
        println!(
            "music_4l depth={loop_depth} pf={pf_chunk} load_ms={:.1} prefill_ms={:.1} decode_ms={:.1} ms_per_tok={:.2} decode_rtf={:.3}",
            t_loaded - t_open,
            t_prefill - t_loaded,
            decode_ms,
            decode_ms / (TOKENS as f64),
            (decode_ms / 1000.0) / 5.12,
        );
        Ok(())
    })
}

fn generate_4l_stateful(trial: &Trial, replay: bool) -> Result<()> {
    let prefix = load("lm.prefix", PREFIX * WIDTH)?;
    let initial = load("loop_initial", CAP * WIDTH)?;
    let decay = load("loop_decay", WIDTH)?;
    let mut table = std::fs::File::open("music_emb")?;
    let fixed = if replay {
        Some(read_ids("reference.ids")?)
    } else {
        None
    };
    let loop_depth: usize = std::env::var("ACE_LOOP_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    // (shard_idx, plugin_slot_id)
    let visits: Vec<(usize, u32)> = match loop_depth {
        1 => vec![(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)],
        2 => vec![
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (2, 1),
            (3, 1),
            (4, 0),
            (5, 0),
        ],
        _ => return Err("unsupported ACE_LOOP_DEPTH (expected 1 or 2)".into()),
    };
    let pf_chunk: usize = std::env::var("ACE_PF_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let ids = [
        "music0", "music1", "music2", "music3", "music4", "music5", "write", "head",
    ];
    let mut seed = 43;
    let mut history = Vec::new();
    let mut output = std::fs::File::create(if replay { "replay.ids" } else { "sample.ids" })?;

    let t_open = wall_ms();
    trial.group(&ids, |model| {
        let t_loaded = wall_ms();
        let mut x = vec![0.; pf_chunk.max(1) * WIDTH];
        let mut next_x = vec![0.; pf_chunk.max(1) * WIDTH];
        let mut write = Vec::new();

        let mut advance = |hidden: &mut Vec<f32>, pos: usize, n: usize| -> Result<()> {
            let ctrl = control_rows_direct(pos, n);
            next_x.resize(n * WIDTH, 0.);
            for (step_idx, &(shard_idx, slot_id)) in visits.iter().enumerate() {
                if shard_idx == 2 {
                    if step_idx == 2 {
                        write = model.run("write", hidden, &trial.cancel)?;
                        hidden.copy_from_slice(&initial[pos * WIDTH..(pos + n) * WIDTH]);
                    }
                    ortho_inject_cpu(hidden, &write, &decay, n);
                }
                model.run_recurrent(
                    ids[shard_idx],
                    hidden,
                    &ctrl,
                    n,
                    slot_id,
                    pos as u32,
                    &mut next_x[..n * WIDTH],
                    &trial.cancel,
                )?;
                std::mem::swap(hidden, &mut next_x);
            }
            Ok(())
        };

        let mut pos = 0usize;
        let mut last_hidden = vec![0.; WIDTH];
        while pos < PREFIX {
            let n = if pf_chunk > 1 && pos + pf_chunk <= PREFIX {
                pf_chunk
            } else {
                1
            };
            x.resize(n * WIDTH, 0.);
            x.copy_from_slice(&prefix[pos * WIDTH..(pos + n) * WIDTH]);
            advance(&mut x, pos, n)?;
            if pos + n == PREFIX {
                last_hidden.copy_from_slice(&x[(n - 1) * WIDTH..n * WIDTH]);
            }
            pos += n;
        }
        let t_prefill = wall_ms();

        let mut step_x = last_hidden;
        for step in 0..TOKENS {
            let logits = model.run("head", &step_x, &trial.cancel)?;
            if logits.len() != VOCAB {
                return Err("bad logit length".into());
            }
            let id = if let Some(ref fixed) = fixed {
                save(&format!("scores{step}.f32"), &logits)?;
                fixed[step]
            } else {
                choose(logits, &history, &mut seed)
            };
            history.push(id);
            writeln!(output, "{id}")?;
            if step + 1 == TOKENS {
                break;
            }
            table.seek(SeekFrom::Start((id * WIDTH * 4) as u64))?;
            let mut buf = [0; WIDTH * 4];
            table.read_exact(&mut buf)?;
            for (a, b) in step_x.iter_mut().zip(buf.as_chunks::<4>().0.iter()) {
                *a = f32::from_le_bytes(*b);
            }
            advance(&mut step_x, PREFIX + step, 1)?;
        }
        let t_done = wall_ms();
        let decode_ms = t_done - t_prefill;
        println!(
            "music_stateful depth={loop_depth} pf={pf_chunk} load_ms={:.1} prefill_ms={:.1} decode_ms={:.1} ms_per_tok={:.2} decode_rtf={:.3}",
            t_loaded - t_open,
            t_prefill - t_loaded,
            decode_ms,
            decode_ms / (TOKENS as f64),
            (decode_ms / 1000.0) / 5.12,
        );
        Ok(())
    })
}

pub(super) fn generate(trial: &Trial, replay: bool) -> Result<()> {
    if Path::new("music0/audit.json").is_file() && Path::new("loop_decay").is_file() {
        if let Ok(text) = std::fs::read_to_string("music0/audit.json") {
            if text.contains("\"gdn_in\"") {
                return generate_4l_stateful(trial, replay);
            }
        }
        if Path::new("music0/music0.pf16.ctx.onnx").is_file() {
            return generate_4l_fast(trial, replay);
        }
    }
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
    let mut states: Vec<_> = (0..8).map(|_| vec![0.; WIDTH + CTRL + STATE_4L]).collect();
    let mut scratch = vec![0.; WIDTH + CTRL + STATE_4L];
    trial.group(&IDS_4L, |model| {
        let mut x = vec![0.; WIDTH];
        let mut write = Vec::new();
        for pos in 0..CAP - 1 {
            if pos < PREFIX {
                x.copy_from_slice(&prefix[pos * WIDTH..(pos + 1) * WIDTH]);
            }
            let ctrl = control(pos);
            for (slot, &i) in VISITS_4L.iter().enumerate() {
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
                model.run_into(IDS_4L[i], state, &mut scratch, CTRL, &trial.cancel)?;
                if scratch.len() != WIDTH + CTRL + STATE_4L {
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
    #[test]
    fn ortho_inject_removes_parallel_component() {
        let mut state = vec![0.; WIDTH];
        let mut update = vec![0.; WIDTH];
        let decay = vec![1.; WIDTH];
        state[0] = 3.0;
        state[1] = 4.0;
        update[0] = 2.0;
        ortho_inject_cpu(&mut state, &update, &decay, 1);
        assert!((state[0] - 2.0).abs() < 1e-3);
        assert!((state[1] - 4.0).abs() < 1e-3);
    }
}
