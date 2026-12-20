//! Dense Qwen2 token recurrence. New KV rows become visible only after every layer succeeds.
use super::Hidden;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};
use voice_contract::{CancelToken, TtsError};
use voice_hal::{ops, row_q8::RowQ8};
use voice_nn::{gqa_attend_single, ComputeBackend, EmbeddingTable, KvCache, RopeTable};
use voice_runtime::package::WeightPackage;
use voice_tokenizer::ByteLevelBpeTokenizer;

const WIDTH: usize = 896;
const FF: usize = 4864;
const CONTEXT: usize = 1024;
const LAYERS: usize = 24;

struct Layer<'a> {
    input: Vec<f32>,
    post: Vec<f32>,
    bias: Vec<f32>,
    qkv: RowQ8<'a>,
    out: RowQ8<'a>,
    gate_up: RowQ8<'a>,
    down: RowQ8<'a>,
}

#[derive(serde::Deserialize)]
struct Prompt {
    prefix: Vec<usize>,
    suffix: Vec<usize>,
    speaker_pad: usize,
}

pub struct Backbone<'a> {
    layers: Vec<Layer<'a>>,
    rope: RopeTable,
    norm: Vec<f32>,
    stop: Vec<f32>,
    bias: Vec<f32>,
    tokenizer: ByteLevelBpeTokenizer,
    table: EmbeddingTable<'a>,
    prompt: Prompt,
}

pub struct State {
    pub cache: KvCache,
    scratch: Vec<i8>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            cache: KvCache::new(LAYERS, 128, 256),
            scratch: vec![0; FF * 2],
        }
    }
}

impl<'a> Backbone<'a> {
    pub fn load(pkg: &'a WeightPackage) -> Result<Self, TtsError> {
        if pkg.arch_str() != "ming_dense" {
            return Err(TtsError::InvalidModel("expected ming_dense".into()));
        }
        let table = pkg.load_embedding("embeddings")?;
        let prompt: Prompt = serde_json::from_value(pkg.metadata.model_config.clone())
            .map_err(|e| TtsError::InvalidModel(e.to_string()))?;
        if table.dim() != WIDTH
            || prompt.speaker_pad >= prompt.prefix.len()
            || prompt.suffix.is_empty()
            || prompt
                .prefix
                .iter()
                .chain(&prompt.suffix)
                .any(|&i| i >= table.rows())
        {
            return Err(TtsError::InvalidModel(
                "invalid Ming prompt or embeddings".into(),
            ));
        }
        let tokenizer = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(
            pkg.tokenizer_json_bytes()
                .ok_or_else(|| TtsError::InvalidModel("missing tokenizer".into()))?,
        )?;
        tokenizer.validate_vocab_bounds(table.rows())?;
        let mut layers = Vec::new();
        for i in 0..LAYERS {
            let row = |key, n, k| pkg.tensor_row_q8(&format!("layers.{i}.{key}"), n, k);
            let vec = |key, n| pkg.tensor_f32_vec_checked(&format!("layers.{i}.{key}"), n);
            layers.push(Layer {
                input: vec("input_layernorm.weight", WIDTH)?,
                post: vec("post_attention_layernorm.weight", WIDTH)?,
                bias: vec("bias", 1152)?,
                qkv: row("qkv", 1152, WIDTH)?,
                out: row("out", WIDTH, WIDTH)?,
                gate_up: row("gate_up", FF * 2, WIDTH)?,
                down: row("down", WIDTH, FF)?,
            });
        }
        Ok(Self {
            layers,
            table,
            prompt,
            tokenizer,
            rope: RopeTable::new(64, CONTEXT, 1e6),
            norm: pkg.tensor_f32_vec_checked("model.model.norm.weight", WIDTH)?,
            stop: pkg.tensor_f32_vec_checked("stop_head.weight", 2 * WIDTH)?,
            bias: pkg.tensor_f32_vec_checked("stop_head.bias", 2)?,
        })
    }

    /// Prefix and speaker slot are immutable for this package's single IP voice.
    pub(super) fn prefix_len(&self) -> usize {
        self.prompt.prefix.len()
    }

    pub fn prompt(&self, text: &str) -> Result<Vec<Hidden>, TtsError> {
        let body = self.tokenizer.encode_plain_text(text);
        let p = &self.prompt;
        if body.is_empty() || body.len() + p.prefix.len() + p.suffix.len() > 384 {
            return Err(TtsError::InvalidArgument("Ming prompt length".into()));
        }
        let ids = p
            .prefix
            .iter()
            .copied()
            .chain(body.into_iter().map(|i| i as usize))
            .chain(p.suffix.iter().copied());
        ids.enumerate()
            .map(|(j, id)| {
                let mut x = [0.; WIDTH];
                if j != p.speaker_pad {
                    self.table.lookup(id, &mut x)?;
                }
                Ok(x)
            })
            .collect()
    }

    pub fn step(
        &self,
        cpu: &impl ComputeBackend,
        state: &mut State,
        mut x: Hidden,
        cancel: &CancelToken,
    ) -> Result<Hidden, TtsError> {
        let cache = &mut state.cache;
        let pos = cache.len();
        if pos >= CONTEXT || cache.num_layers() != self.layers.len() || cache.kv_dim() != 128 {
            return Err(TtsError::InvalidArgument("Ming KV layout or length".into()));
        }
        cache.ensure_capacity(pos + 1);
        if let Some(pool) = cpu.cpu_pool().filter(|p| p.num_threads() > 1) {
            return self.step_team(pool, state, x, pos, cancel);
        }
        let mut qkv = [0.; 1152];
        let mut h = [0.; WIDTH];
        let mut attn = [0.; WIDTH];
        let mut gu = [0.; 2 * FF];
        let mut act = [0.; FF];
        for (i, b) in self.layers.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            cpu.rmsnorm_batch(&x, &b.input, WIDTH, 1e-6, &mut h);
            cpu.project_row_q8(&h, &b.qkv, &mut qkv, &mut state.scratch);
            for (v, bias) in qkv.iter_mut().zip(&b.bias) {
                *v += bias;
            }
            self.rope.apply_inplace(&mut qkv[..1024], 16, pos);
            cache.write_token(i, pos, &qkv[896..1024], &qkv[1024..]);
            let (keys, values) = cache.layer_mut(i);
            let used = (pos + 1) * 128;
            cpu.gqa_single::<CONTEXT>(
                &qkv[..896],
                &keys[..used],
                &values[..used],
                pos + 1,
                64,
                &mut attn,
            );
            cpu.project_row_q8(&attn, &b.out, &mut h, &mut state.scratch);
            for (v, a) in x.iter_mut().zip(h) {
                *v += a;
            }
            cpu.rmsnorm_batch(&x, &b.post, WIDTH, 1e-6, &mut h);
            cpu.project_row_q8(&h, &b.gate_up, &mut gu, &mut state.scratch);
            cpu.silu_mul(&gu[..FF], &gu[FF..], &mut act);
            cpu.project_row_q8(&act, &b.down, &mut h, &mut state.scratch);
            for (v, a) in x.iter_mut().zip(h) {
                *v += a;
            }
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(TtsError::Internal("invalid Ming hidden state".into()));
        }
        cache.advance(1);
        Ok(x)
    }

    /// Execute all 24 layers inside a single persistent worker team (`1` pool wakeup per step
    /// instead of `144`), eliminating inter-operator dispatch overhead and inter-step spin waste.
    fn step_team(
        &self,
        pool: &voice_hal::ClusterThreadPool,
        state: &mut State,
        x_in: Hidden,
        pos: usize,
        cancel: &CancelToken,
    ) -> Result<Hidden, TtsError> {
        struct SharedBufs<'a> {
            x: UnsafeCell<Hidden>,
            h: UnsafeCell<Hidden>,
            qkv: UnsafeCell<[f32; 1152]>,
            attn: UnsafeCell<Hidden>,
            gu: UnsafeCell<[f32; 2 * FF]>,
            act: UnsafeCell<[f32; FF]>,
            hi: UnsafeCell<[i8; FF]>,
            lo: UnsafeCell<[i8; FF]>,
            unit: UnsafeCell<f32>,
            cache: UnsafeCell<&'a mut KvCache>,
        }
        // SAFETY: Every phase strictly separates worker 0 serial writes from disjoint worker
        // slice writes using `TeamBarrier::wait()` release/acquire edges.
        unsafe impl Sync for SharedBufs<'_> {}

        #[inline]
        fn split_range(tid: usize, n_workers: usize, total: usize, grain: usize) -> (usize, usize) {
            let tiles = total.div_ceil(grain);
            let base = tiles / n_workers;
            let rem = tiles % n_workers;
            let start_tile = tid * base + tid.min(rem);
            let my_tiles = base + usize::from(tid < rem);
            let start = (start_tile * grain).min(total);
            let end = ((start_tile + my_tiles) * grain).min(total);
            (start, end)
        }

        let shared = SharedBufs {
            x: UnsafeCell::new(x_in),
            h: UnsafeCell::new([0.; WIDTH]),
            qkv: UnsafeCell::new([0.; 1152]),
            attn: UnsafeCell::new([0.; WIDTH]),
            gu: UnsafeCell::new([0.; 2 * FF]),
            act: UnsafeCell::new([0.; FF]),
            hi: UnsafeCell::new([0; FF]),
            lo: UnsafeCell::new([0; FF]),
            unit: UnsafeCell::new(1.0),
            cache: UnsafeCell::new(&mut state.cache),
        };
        let cancelled = AtomicBool::new(false);
        let used = (pos + 1) * 128;

        let shared_ref = &shared;
        pool.run_team(|tid, n_workers, barrier| {
            let shared = shared_ref;
            let mut scores = [0.0_f32; CONTEXT];
            for (i, b) in self.layers.iter().enumerate() {
                if tid == 0 {
                    if cancel.is_cancelled() {
                        cancelled.store(true, Ordering::Release);
                    } else {
                        unsafe {
                            ops::rmsnorm(&*shared.x.get(), &b.input, 1e-6, &mut *shared.h.get());
                            let hi = &mut (&mut *shared.hi.get())[..WIDTH];
                            let lo = &mut (&mut *shared.lo.get())[..WIDTH];
                            *shared.unit.get() =
                                RowQ8::quantize_activation(&*shared.h.get(), hi, lo);
                        }
                    }
                }
                if !barrier.wait() || cancelled.load(Ordering::Acquire) {
                    return;
                }

                // 1. QKV projection (1152 rows)
                let (s, e) = split_range(tid, n_workers, 1152, 16);
                if s < e {
                    unsafe {
                        let hi = &(&*shared.hi.get())[..WIDTH];
                        let lo = &(&*shared.lo.get())[..WIDTH];
                        let dst = &mut (&mut *shared.qkv.get())[s..e];
                        b.qkv.project_rows_prequant(hi, lo, *shared.unit.get(), s, dst);
                    }
                }
                if !barrier.wait() {
                    return;
                }

                if tid == 0 {
                    unsafe {
                        let qkv = &mut *shared.qkv.get();
                        for (v, bias) in qkv.iter_mut().zip(&b.bias) {
                            *v += bias;
                        }
                        self.rope.apply_inplace(&mut qkv[..1024], 16, pos);
                        (*shared.cache.get()).write_token(i, pos, &qkv[896..1024], &qkv[1024..]);
                    }
                }
                if !barrier.wait() {
                    return;
                }

                // 2. Parallel GQA over 14 query heads (head_dim = 64, group_size = 7)
                let (hs, he) = split_range(tid, n_workers, 14, 1);
                if hs < he {
                    unsafe {
                        let qkv = &*shared.qkv.get();
                        let (keys, values) = (*shared.cache.get()).layer_mut(i);
                        let k_used = &keys[..used];
                        let v_used = &values[..used];
                        let attn = &mut *shared.attn.get();
                        for head in hs..he {
                            let kv_off = (head / 7) * 64;
                            gqa_attend_single(
                                &qkv[head * 64..(head + 1) * 64],
                                &k_used[kv_off..],
                                &v_used[kv_off..],
                                pos + 1,
                                1,
                                1,
                                64,
                                128,
                                0.125,
                                &mut scores,
                                &mut attn[head * 64..(head + 1) * 64],
                            );
                        }
                    }
                }
                if !barrier.wait() {
                    return;
                }

                if tid == 0 {
                    unsafe {
                        let hi = &mut (&mut *shared.hi.get())[..WIDTH];
                        let lo = &mut (&mut *shared.lo.get())[..WIDTH];
                        *shared.unit.get() =
                            RowQ8::quantize_activation(&*shared.attn.get(), hi, lo);
                    }
                }
                if !barrier.wait() {
                    return;
                }

                // 3. Attention output projection (896 rows)
                let (s, e) = split_range(tid, n_workers, WIDTH, 16);
                if s < e {
                    unsafe {
                        let hi = &(&*shared.hi.get())[..WIDTH];
                        let lo = &(&*shared.lo.get())[..WIDTH];
                        let dst = &mut (&mut *shared.h.get())[s..e];
                        b.out.project_rows_prequant(hi, lo, *shared.unit.get(), s, dst);
                    }
                }
                if !barrier.wait() {
                    return;
                }

                if tid == 0 {
                    unsafe {
                        let x = &mut *shared.x.get();
                        let h = &*shared.h.get();
                        for (v, a) in x.iter_mut().zip(h) {
                            *v += a;
                        }
                        ops::rmsnorm(x, &b.post, 1e-6, &mut *shared.h.get());
                        let hi = &mut (&mut *shared.hi.get())[..WIDTH];
                        let lo = &mut (&mut *shared.lo.get())[..WIDTH];
                        *shared.unit.get() = RowQ8::quantize_activation(&*shared.h.get(), hi, lo);
                    }
                }
                if !barrier.wait() {
                    return;
                }

                // 4. Gate + Up projection (9728 rows)
                let (s, e) = split_range(tid, n_workers, 2 * FF, 16);
                if s < e {
                    unsafe {
                        let hi = &(&*shared.hi.get())[..WIDTH];
                        let lo = &(&*shared.lo.get())[..WIDTH];
                        let dst = &mut (&mut *shared.gu.get())[s..e];
                        b.gate_up
                            .project_rows_prequant(hi, lo, *shared.unit.get(), s, dst);
                    }
                }
                if !barrier.wait() {
                    return;
                }

                // 5. Parallel SwiGLU (4864 elements)
                let (s, e) = split_range(tid, n_workers, FF, 64);
                if s < e {
                    unsafe {
                        let gu = &*shared.gu.get();
                        let dst = &mut (&mut *shared.act.get())[s..e];
                        ops::silu_mul(&gu[s..e], &gu[FF + s..FF + e], dst);
                    }
                }
                if !barrier.wait() {
                    return;
                }

                if tid == 0 {
                    unsafe {
                        *shared.unit.get() = RowQ8::quantize_activation(
                            &*shared.act.get(),
                            &mut *shared.hi.get(),
                            &mut *shared.lo.get(),
                        );
                    }
                }
                if !barrier.wait() {
                    return;
                }

                // 6. Down projection (896 rows) + fused residual add
                let (s, e) = split_range(tid, n_workers, WIDTH, 16);
                if s < e {
                    unsafe {
                        let hi = &*shared.hi.get();
                        let lo = &*shared.lo.get();
                        let dst = &mut (&mut *shared.h.get())[s..e];
                        b.down
                            .project_rows_prequant(hi, lo, *shared.unit.get(), s, dst);
                        let x_slice = &mut (&mut *shared.x.get())[s..e];
                        for (v, a) in x_slice.iter_mut().zip(dst.iter()) {
                            *v += a;
                        }
                    }
                }
                if !barrier.wait() {
                    return;
                }
            }
        });

        if cancelled.load(Ordering::Acquire) {
            return Err(TtsError::Cancelled);
        }
        let x = shared.x.into_inner();
        if !x.iter().all(|v| v.is_finite()) {
            return Err(TtsError::Internal("invalid Ming hidden state".into()));
        }
        state.cache.advance(1);
        Ok(x)
    }

    /// Batched causal CPU prefill over `tokens`, amortizing each W8 weight read across the full
    /// prompt instead of reading 358 MB per token. Returns the final token's hidden state.
    pub fn prefill_batch(
        &self,
        cpu: &impl ComputeBackend,
        state: &mut State,
        tokens: &[Hidden],
        cancel: &CancelToken,
    ) -> Result<Hidden, TtsError> {
        let m = tokens.len();
        if m == 0 {
            return Err(TtsError::InvalidArgument("empty Ming prefill batch".into()));
        }
        if m == 1 {
            return self.step(cpu, state, tokens[0], cancel);
        }
        let cache = &mut state.cache;
        let start_pos = cache.len();
        if start_pos + m > CONTEXT
            || cache.num_layers() != self.layers.len()
            || cache.kv_dim() != 128
        {
            return Err(TtsError::InvalidArgument("Ming KV layout or length".into()));
        }
        cache.ensure_capacity(start_pos + m);

        let mut x = vec![0.0_f32; m * WIDTH];
        for (t, tok) in tokens.iter().enumerate() {
            x[t * WIDTH..(t + 1) * WIDTH].copy_from_slice(tok);
        }
        let mut h = vec![0.0_f32; m * WIDTH];
        let mut qkv = vec![0.0_f32; m * 1152];
        let mut attn = vec![0.0_f32; m * WIDTH];
        let mut gu = vec![0.0_f32; m * 2 * FF];
        let mut act = vec![0.0_f32; m * FF];

        for (i, b) in self.layers.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            cpu.rmsnorm_batch(&x, &b.input, WIDTH, 1e-6, &mut h);
            cpu.project_row_q8_batch(m, &h, &b.qkv, &mut qkv);
            for t in 0..m {
                let row = &mut qkv[t * 1152..(t + 1) * 1152];
                for (v, bias) in row.iter_mut().zip(&b.bias) {
                    *v += bias;
                }
                self.rope.apply_inplace(&mut row[..1024], 16, start_pos + t);
                cache.write_token(i, start_pos + t, &row[896..1024], &row[1024..]);
            }
            let (keys, values) = cache.layer_mut(i);
            let total_kv = (start_pos + m) * 128;
            let k_used = &keys[..total_kv];
            let v_used = &values[..total_kv];
            if let Some(pool) = cpu.cpu_pool() {
                pool.parallel_chunks_mut(&mut attn, 64, |first_slot, sub| {
                    let mut scores = [0.0_f32; CONTEXT];
                    for (local_s, dst) in sub.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                        let slot = first_slot + local_s;
                        let t = slot / 14;
                        let head = slot % 14;
                        let kv_len = start_pos + t + 1;
                        let kv_off = (head / 7) * 64;
                        let q_h = &qkv[t * 1152 + head * 64..][..64];
                        gqa_attend_single(
                            q_h,
                            &k_used[kv_off..],
                            &v_used[kv_off..],
                            kv_len,
                            1,
                            1,
                            64,
                            128,
                            0.125,
                            &mut scores,
                            dst,
                        );
                    }
                });
            } else {
                let mut scores = [0.0_f32; CONTEXT];
                for t in 0..m {
                    let kv_len = start_pos + t + 1;
                    gqa_attend_single(
                        &qkv[t * 1152..t * 1152 + 896],
                        k_used,
                        v_used,
                        kv_len,
                        14,
                        7,
                        64,
                        128,
                        0.125,
                        &mut scores,
                        &mut attn[t * WIDTH..(t + 1) * WIDTH],
                    );
                }
            }
            cpu.project_row_q8_batch(m, &attn, &b.out, &mut h);
            for (v, a) in x.iter_mut().zip(&h) {
                *v += a;
            }
            cpu.rmsnorm_batch(&x, &b.post, WIDTH, 1e-6, &mut h);
            cpu.project_row_q8_batch(m, &h, &b.gate_up, &mut gu);
            if let Some(pool) = cpu.cpu_pool() {
                pool.parallel_chunks_mut(&mut act, FF, |first_t, sub| {
                    for (local_t, dst) in sub.as_chunks_mut::<FF>().0.iter_mut().enumerate() {
                        let t = first_t + local_t;
                        let base = t * 2 * FF;
                        ops::silu_mul(&gu[base..base + FF], &gu[base + FF..base + 2 * FF], dst);
                    }
                });
            } else {
                for t in 0..m {
                    let base = t * 2 * FF;
                    ops::silu_mul(
                        &gu[base..base + FF],
                        &gu[base + FF..base + 2 * FF],
                        &mut act[t * FF..(t + 1) * FF],
                    );
                }
            }
            cpu.project_row_q8_batch(m, &act, &b.down, &mut h);
            for (v, a) in x.iter_mut().zip(&h) {
                *v += a;
            }
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(TtsError::Internal("invalid Ming hidden state".into()));
        }
        cache.advance(m);
        let mut last = [0.0_f32; WIDTH];
        last.copy_from_slice(&x[(m - 1) * WIDTH..m * WIDTH]);
        Ok(last)
    }

    pub fn condition(&self, cpu: &impl ComputeBackend, mut x: Hidden) -> (Hidden, bool) {
        cpu.rmsnorm_inplace(&mut x, &self.norm, 1e-6);
        let logit = |i: usize| {
            self.stop[i * WIDTH..(i + 1) * WIDTH]
                .iter()
                .zip(&x)
                .fold(self.bias[i], |sum, (w, v)| sum + w * v)
        };
        let stop = logit(1) > logit(0);
        (x, stop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_hal::{ClusterRole, ClusterThreadPool};
    use voice_nn::CpuBackend;

    fn make_row_q8_payload(n: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as i32 % 11 - 5) as i8 as u8
        };
        let mut bytes = Vec::with_capacity(n * k + n * 4);
        for i in 0..n {
            let scale = 0.002_f32 + (i % 7) as f32 * 0.0005;
            bytes.extend_from_slice(&scale.to_le_bytes());
        }
        for _ in 0..n * k {
            bytes.push(next());
        }
        bytes
    }

    #[test]
    fn step_team_and_prefill_batch_match_sequential_reference() {
        let n_layers = 2usize;
        let mut payloads: Vec<Vec<u8>> = Vec::new();
        for l in 0..n_layers {
            let base = (l as u64 + 1) * 100;
            payloads.push(make_row_q8_payload(1152, WIDTH, base + 1));
            payloads.push(make_row_q8_payload(WIDTH, WIDTH, base + 2));
            payloads.push(make_row_q8_payload(FF * 2, WIDTH, base + 3));
            payloads.push(make_row_q8_payload(WIDTH, FF, base + 4));
        }

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let idx = l * 4;
            layers.push(Layer {
                input: vec![1.0; WIDTH],
                post: vec![1.0; WIDTH],
                bias: (0..1152).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect(),
                qkv: RowQ8::from_payload(1152, WIDTH, &payloads[idx]).unwrap(),
                out: RowQ8::from_payload(WIDTH, WIDTH, &payloads[idx + 1]).unwrap(),
                gate_up: RowQ8::from_payload(FF * 2, WIDTH, &payloads[idx + 2]).unwrap(),
                down: RowQ8::from_payload(WIDTH, FF, &payloads[idx + 3]).unwrap(),
            });
        }

        let embed_bytes = vec![0u8; WIDTH * 2];
        let mut vocab = serde_json::Map::new();
        let mut n = 0u32;
        for b in 0u32..=255 {
            let ch = if (33..=126).contains(&b)
                || (161..=172).contains(&b)
                || (174..=255).contains(&b)
            {
                char::from_u32(b).unwrap()
            } else {
                let c = char::from_u32(256 + n).unwrap();
                n += 1;
                c
            };
            vocab.insert(ch.to_string(), serde_json::Value::from(b));
        }
        let tok_json = serde_json::to_vec(&serde_json::json!({
            "model": { "vocab": vocab, "merges": [] }
        }))
        .unwrap();
        let backbone = Backbone {
            layers,
            rope: RopeTable::new(64, CONTEXT, 1e6),
            norm: vec![1.0; WIDTH],
            stop: vec![0.0; 2 * WIDTH],
            bias: vec![0.0; 2],
            tokenizer: ByteLevelBpeTokenizer::from_tokenizer_json_bytes(&tok_json).unwrap(),
            table: EmbeddingTable::from_bf16_bytes("embeddings", 1, WIDTH, &embed_bytes).unwrap(),
            prompt: Prompt {
                prefix: vec![0],
                suffix: vec![0],
                speaker_pad: 0,
            },
        };

        let pool_serial =
            ClusterThreadPool::with_cluster_mask(ClusterRole::PerfSteady, 1, vec![], 0);
        let pool_team =
            ClusterThreadPool::with_cluster_mask(ClusterRole::PerfSteady, 4, vec![], 0);
        let cpu_serial = CpuBackend::pool_only(&pool_serial);
        let cpu_team = CpuBackend::pool_only(&pool_team);
        let cancel = CancelToken::new();

        // Build 7 deterministic token vectors (exercises 4 + 2 + 1 batch tiles).
        let tokens: Vec<Hidden> = (0..7)
            .map(|t| {
                let mut h = [0.0_f32; WIDTH];
                for (i, v) in h.iter_mut().enumerate() {
                    *v = (((t * 37 + i * 13) % 29) as f32 - 14.0) * 0.03;
                }
                h
            })
            .collect();

        let mut st_ref = State {
            cache: KvCache::new(n_layers, 128, 32),
            scratch: vec![0; FF * 2],
        };
        let mut st_team = State {
            cache: KvCache::new(n_layers, 128, 32),
            scratch: vec![0; FF * 2],
        };
        let mut st_batch = State {
            cache: KvCache::new(n_layers, 128, 32),
            scratch: vec![0; FF * 2],
        };

        let mut last_ref = [0.0_f32; WIDTH];
        let mut last_team = [0.0_f32; WIDTH];
        for tok in &tokens {
            last_ref = backbone.step(&cpu_serial, &mut st_ref, *tok, &cancel).unwrap();
            last_team = backbone.step(&cpu_team, &mut st_team, *tok, &cancel).unwrap();
        }
        let last_batch = backbone
            .prefill_batch(&cpu_team, &mut st_batch, &tokens, &cancel)
            .unwrap();

        let max_team_diff = last_ref
            .iter()
            .zip(&last_team)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_batch_diff = last_ref
            .iter()
            .zip(&last_batch)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_team_diff < 1e-5,
            "step_team diverged from fallback: max_diff={max_team_diff}"
        );
        assert!(
            max_batch_diff < 1e-5,
            "prefill_batch diverged from sequential step: max_diff={max_batch_diff}"
        );

        assert_eq!(st_ref.cache.len(), 7);
        assert_eq!(st_team.cache.len(), 7);
        assert_eq!(st_batch.cache.len(), 7);
        for l in 0..n_layers {
            let (kr, vr) = st_ref.cache.layer_mut(l);
            let (kt, vt) = st_team.cache.layer_mut(l);
            let (kb, vb) = st_batch.cache.layer_mut(l);
            let used = 7 * 128;
            let k_team = kr[..used]
                .iter()
                .zip(&kt[..used])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let v_team = vr[..used]
                .iter()
                .zip(&vt[..used])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let k_batch = kr[..used]
                .iter()
                .zip(&kb[..used])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let v_batch = vr[..used]
                .iter()
                .zip(&vb[..used])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                k_team < 1e-5 && v_team < 1e-5,
                "KV team diff layer {l}: {k_team}/{v_team}"
            );
            assert!(
                k_batch < 1e-5 && v_batch < 1e-5,
                "KV batch diff layer {l}: {k_batch}/{v_batch}"
            );
        }
    }
}
