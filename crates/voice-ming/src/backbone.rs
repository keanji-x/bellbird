//! Dense Qwen2 token recurrence. New KV rows become visible only after every layer succeeds.
mod team;

use super::Hidden;
use std::collections::HashMap;
use voice_contract::{CancelToken, TtsError};
use voice_hal::{ops, row_q8::RowQ8};
use voice_nn::{gqa_attend_single, ComputeBackend, EmbeddingTable, KvCache, PoolCpuBackend, RopeTable};
use voice_runtime::package::WeightPackage;
use voice_tokenizer::ByteLevelBpeTokenizer;

const WIDTH: usize = 896;
const FF: usize = 4864;
const CONTEXT: usize = 1024;
const LAYERS: usize = 24;

fn finite_vec(name: &str, v: Vec<f32>) -> Result<Vec<f32>, TtsError> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(v)
    } else {
        Err(TtsError::InvalidModel(format!(
            "non-finite Ming tensor: {name}"
        )))
    }
}

struct Layer<'a> {
    input: Vec<f32>,
    post: Vec<f32>,
    bias: Vec<f32>,
    qkv: RowQ8<'a>,
    out: RowQ8<'a>,
    gate_up: RowQ8<'a>,
    down: RowQ8<'a>,
}

const DEFAULT_RNG_SEED: u64 = 1234;

fn default_rng_seed() -> u64 {
    DEFAULT_RNG_SEED
}

#[derive(Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Prompt {
    prefix: Vec<usize>,
    suffix: Vec<usize>,
    speaker_pad: usize,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MultiModelConfig {
    prompts: HashMap<String, Prompt>,
    #[serde(default = "default_rng_seed")]
    seed: u64,
}

enum ModelConfig {
    Multi {
        prompts: HashMap<String, Prompt>,
        seed: u64,
    },
    Single(Prompt),
}

fn parse_model_config(value: &serde_json::Value) -> Result<ModelConfig, TtsError> {
    let obj = value
        .as_object()
        .ok_or_else(|| TtsError::InvalidModel("Ming model_config must be a JSON object".into()))?;
    if obj.contains_key("prompts") || obj.contains_key("seed") {
        let multi: MultiModelConfig = serde_json::from_value(value.clone())
            .map_err(|e| TtsError::InvalidModel(e.to_string()))?;
        Ok(ModelConfig::Multi {
            prompts: multi.prompts,
            seed: multi.seed,
        })
    } else {
        let single: Prompt = serde_json::from_value(value.clone())
            .map_err(|e| TtsError::InvalidModel(e.to_string()))?;
        Ok(ModelConfig::Single(single))
    }
}

fn validate_prompt(prompt: &Prompt, vocab_rows: usize) -> Result<(), TtsError> {
    if prompt.prefix.is_empty()
        || prompt.speaker_pad >= prompt.prefix.len()
        || prompt.suffix.is_empty()
        || prompt
            .prefix
            .iter()
            .chain(&prompt.suffix)
            .any(|&i| i >= vocab_rows)
    {
        return Err(TtsError::InvalidModel(
            "invalid Ming prompt or embeddings".into(),
        ));
    }
    Ok(())
}

pub struct Backbone<'a> {
    layers: Vec<Layer<'a>>,
    rope: RopeTable,
    norm: Vec<f32>,
    stop: Vec<f32>,
    bias: Vec<f32>,
    tokenizer: ByteLevelBpeTokenizer,
    table: EmbeddingTable<'a>,
    prompts: HashMap<String, Prompt>,
    default_voice: String,
    default_seed: u64,
}

#[derive(Default)]
struct BatchScratch {
    x: Vec<f32>,
    h: Vec<f32>,
    qkv: Vec<f32>,
    attn: Vec<f32>,
    gu: Vec<f32>,
    act: Vec<f32>,
}

#[derive(Default)]
pub(super) struct PrefillScratch {
    pub(super) x: Vec<Hidden>,
    pub(super) y: Vec<Hidden>,
    pub(super) kv: Vec<f32>,
}

pub struct State {
    pub cache: KvCache,
    scratch: Vec<i8>,
    batch: BatchScratch,
    prefill: PrefillScratch,
}

impl State {
    pub(super) fn cache_and_prefill(&mut self) -> (&mut KvCache, &mut PrefillScratch) {
        (&mut self.cache, &mut self.prefill)
    }

    pub(super) fn heap_bytes(&self) -> u64 {
        let kv_elems = self
            .cache
            .num_layers()
            .saturating_mul(self.cache.capacity())
            .saturating_mul(self.cache.kv_dim())
            .saturating_mul(2);
        let batch_f32s = self.batch.x.capacity()
            + self.batch.h.capacity()
            + self.batch.qkv.capacity()
            + self.batch.attn.capacity()
            + self.batch.gu.capacity()
            + self.batch.act.capacity();
        let prefill_bytes = (self.prefill.x.capacity() + self.prefill.y.capacity())
            .saturating_mul(std::mem::size_of::<Hidden>())
            + self
                .prefill
                .kv
                .capacity()
                .saturating_mul(std::mem::size_of::<f32>());
        (kv_elems.saturating_mul(std::mem::size_of::<f32>())
            + self.scratch.capacity()
            + batch_f32s.saturating_mul(std::mem::size_of::<f32>())
            + prefill_bytes) as u64
    }
}

impl Default for State {
    fn default() -> Self {
        Self {
            cache: KvCache::new(LAYERS, 128, 256),
            scratch: vec![0; FF * 2],
            batch: BatchScratch::default(),
            prefill: PrefillScratch::default(),
        }
    }
}

impl<'a> Backbone<'a> {
    pub fn load(pkg: &'a WeightPackage) -> Result<Self, TtsError> {
        if pkg.arch_str() != "ming_dense" {
            return Err(TtsError::InvalidModel("expected ming_dense".into()));
        }
        let table = pkg.load_embedding("embeddings")?;
        if table.dim() != WIDTH {
            return Err(TtsError::InvalidModel(
                "invalid Ming prompt or embeddings".into(),
            ));
        }
        if pkg.metadata.voices.is_empty() {
            return Err(TtsError::InvalidModel(
                "Ming dense requires at least one built-in voice".into(),
            ));
        }
        let mut seen_voices = std::collections::HashSet::new();
        for v in &pkg.metadata.voices {
            if v.voice_id.is_empty() || !seen_voices.insert(v.voice_id.as_str()) {
                return Err(TtsError::InvalidModel(
                    "Ming dense voice IDs must be non-empty and unique".into(),
                ));
            }
        }
        let default_voice = pkg.metadata.voices[0].voice_id.clone();
        let config = parse_model_config(&pkg.metadata.model_config)?;
        let (prompts, default_seed) = match config {
            ModelConfig::Single(prompt) => {
                if pkg.metadata.voices.len() != 1 {
                    return Err(TtsError::InvalidModel(
                        "multi-voice Ming package requires model_config.prompts map".into(),
                    ));
                }
                validate_prompt(&prompt, table.rows())?;
                let mut map = HashMap::with_capacity(1);
                map.insert(default_voice.clone(), prompt);
                (map, DEFAULT_RNG_SEED)
            }
            ModelConfig::Multi { prompts, seed } => {
                if prompts.len() != pkg.metadata.voices.len() {
                    return Err(TtsError::InvalidModel(
                        "Ming prompts map must match declared voices".into(),
                    ));
                }
                for v in &pkg.metadata.voices {
                    let prompt = prompts.get(&v.voice_id).ok_or_else(|| {
                        TtsError::InvalidModel(format!(
                            "missing Ming prompt for voice {}",
                            v.voice_id
                        ))
                    })?;
                    validate_prompt(prompt, table.rows())?;
                }
                (prompts, seed)
            }
        };
        let tokenizer = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(
            pkg.tokenizer_json_bytes()
                .ok_or_else(|| TtsError::InvalidModel("missing tokenizer".into()))?,
        )?;
        tokenizer.validate_vocab_bounds(table.rows())?;
        let mut layers = Vec::new();
        for i in 0..LAYERS {
            let row = |key, n, k| pkg.tensor_row_q8(&format!("layers.{i}.{key}"), n, k);
            let vec = |key, n| {
                let name = format!("layers.{i}.{key}");
                finite_vec(&name, pkg.tensor_f32_vec_checked(&name, n)?)
            };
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
            prompts,
            default_voice,
            default_seed,
            tokenizer,
            rope: RopeTable::new(64, CONTEXT, 1e6),
            norm: finite_vec(
                "model.model.norm.weight",
                pkg.tensor_f32_vec_checked("model.model.norm.weight", WIDTH)?,
            )?,
            stop: finite_vec(
                "stop_head.weight",
                pkg.tensor_f32_vec_checked("stop_head.weight", 2 * WIDTH)?,
            )?,
            bias: finite_vec(
                "stop_head.bias",
                pkg.tensor_f32_vec_checked("stop_head.bias", 2)?,
            )?,
        })
    }

    /// Approximate resident CPU heap bytes owned by the backbone (scales, norms, biases,
    /// stop head, RoPE tables, and BPE tokenizer tables).
    pub(super) fn heap_bytes(&self) -> u64 {
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        let per_layer_f32: u64 = self
            .layers
            .iter()
            .map(|l| {
                (l.input.len()
                    + l.post.len()
                    + l.bias.len()
                    + l.qkv.shape().0
                    + l.out.shape().0
                    + l.gate_up.shape().0
                    + l.down.shape().0) as u64
            })
            .sum();
        let rope_bytes = (CONTEXT * 64) as u64 * f32_bytes; // cos + sin tables ([CONTEXT, head_dim/2] each)
        (per_layer_f32 + (self.norm.len() + self.stop.len() + self.bias.len()) as u64) * f32_bytes
            + rope_bytes
            + self.tokenizer.heap_bytes()
    }

    /// Default RNG seed configured for this package (defaults to 1234).
    pub(super) fn default_seed(&self) -> u64 {
        self.default_seed
    }

    /// Prefix and speaker slot are immutable for each built-in IP voice.
    pub(super) fn prefix_len_for(&self, voice_id: &str) -> Result<usize, TtsError> {
        self.prompts
            .get(voice_id)
            .map(|p| p.prefix.len())
            .ok_or_else(|| TtsError::UnknownVoice(voice_id.to_string()))
    }

    pub fn prompt(&self, text: &str) -> Result<Vec<Hidden>, TtsError> {
        self.prompt_for(&self.default_voice, text)
    }

    pub fn prompt_for(&self, voice_id: &str, text: &str) -> Result<Vec<Hidden>, TtsError> {
        let p = self
            .prompts
            .get(voice_id)
            .ok_or_else(|| TtsError::UnknownVoice(voice_id.to_string()))?;
        let body = self.tokenizer.encode_plain_text(text);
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
        cpu: &PoolCpuBackend<'_>,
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
        let pool = cpu.pool();
        if pool.num_threads() > 1 {
            return team::step_team(self, pool, state, x, pos, cancel);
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
            let (k_used, v_used) = cache.layer_slices(i, pos + 1);
            cpu.gqa_single::<CONTEXT>(&qkv[..896], k_used, v_used, pos + 1, 64, &mut attn);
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
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(TtsError::Internal("invalid Ming hidden state".into()));
        }
        cache.advance(1);
        Ok(x)
    }

    /// Batched causal CPU prefill over `tokens`, amortizing each W8 weight read across the full
    /// prompt instead of reading 358 MB per token. Returns the final token's hidden state.
    pub fn prefill_batch(
        &self,
        cpu: &PoolCpuBackend<'_>,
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

        let batch = &mut state.batch;
        batch.x.resize(m * WIDTH, 0.0);
        for (t, tok) in tokens.iter().enumerate() {
            batch.x[t * WIDTH..(t + 1) * WIDTH].copy_from_slice(tok);
        }
        batch.h.resize(m * WIDTH, 0.0);
        batch.qkv.resize(m * 1152, 0.0);
        batch.attn.resize(m * WIDTH, 0.0);
        batch.gu.resize(m * 2 * FF, 0.0);
        batch.act.resize(m * FF, 0.0);

        let x = &mut batch.x[..m * WIDTH];
        let h = &mut batch.h[..m * WIDTH];
        let qkv = &mut batch.qkv[..m * 1152];
        let attn = &mut batch.attn[..m * WIDTH];
        let gu = &mut batch.gu[..m * 2 * FF];
        let act = &mut batch.act[..m * FF];
        let pool = cpu.pool();

        for (i, b) in self.layers.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            cpu.rmsnorm_batch(x, &b.input, WIDTH, 1e-6, h);
            cpu.project_row_q8_batch(m, h, &b.qkv, qkv);
            for t in 0..m {
                let row = &mut qkv[t * 1152..(t + 1) * 1152];
                for (v, bias) in row.iter_mut().zip(&b.bias) {
                    *v += bias;
                }
                self.rope.apply_inplace(&mut row[..1024], 16, start_pos + t);
                cache.write_token(i, start_pos + t, &row[896..1024], &row[1024..]);
            }
            let (k_used, v_used) = cache.layer_slices(i, start_pos + m);
            pool.parallel_chunks_mut(attn, 64, |first_slot, sub| {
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
            cpu.project_row_q8_batch(m, attn, &b.out, h);
            for (v, a) in x.iter_mut().zip(h.iter()) {
                *v += a;
            }
            cpu.rmsnorm_batch(x, &b.post, WIDTH, 1e-6, h);
            cpu.project_row_q8_batch(m, h, &b.gate_up, gu);
            pool.parallel_chunks_mut(act, FF, |first_t, sub| {
                for (local_t, dst) in sub.as_chunks_mut::<FF>().0.iter_mut().enumerate() {
                    let t = first_t + local_t;
                    let base = t * 2 * FF;
                    ops::silu_mul(&gu[base..base + FF], &gu[base + FF..base + 2 * FF], dst);
                }
            });
            cpu.project_row_q8_batch(m, act, &b.down, h);
            for (v, a) in x.iter_mut().zip(h.iter()) {
                *v += a;
            }
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(TtsError::Internal("invalid Ming hidden state".into()));
        }
        cache.advance(m);
        let mut last = [0.0_f32; WIDTH];
        last.copy_from_slice(&x[(m - 1) * WIDTH..m * WIDTH]);
        Ok(last)
    }

    pub fn condition(
        &self,
        cpu: &PoolCpuBackend<'_>,
        mut x: Hidden,
    ) -> Result<(Hidden, bool), TtsError> {
        cpu.rmsnorm_inplace(&mut x, &self.norm, 1e-6);
        let logit = |i: usize| {
            self.stop[i * WIDTH..(i + 1) * WIDTH]
                .iter()
                .zip(&x)
                .fold(self.bias[i], |sum, (w, v)| sum + w * v)
        };
        let l0 = logit(0);
        let l1 = logit(1);
        if !l0.is_finite() || !l1.is_finite() || !x.iter().all(|v| v.is_finite()) {
            return Err(TtsError::Internal("non-finite Ming stop logits".into()));
        }
        Ok((x, l1 > l0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use voice_hal::{ClusterRole, ClusterThreadPool};
    use voice_nn::PoolCpuBackend;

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

    fn make_synthetic_backbone<'a>(
        n_layers: usize,
        payloads: &'a [Vec<u8>],
        embed_bytes: &'a [u8],
    ) -> Backbone<'a> {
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
        let mut prompts = HashMap::new();
        prompts.insert(
            "lingxiaorou".to_string(),
            Prompt {
                prefix: vec![0],
                suffix: vec![0],
                speaker_pad: 0,
            },
        );
        Backbone {
            layers,
            rope: RopeTable::new(64, CONTEXT, 1e6),
            norm: vec![1.0; WIDTH],
            stop: vec![0.0; 2 * WIDTH],
            bias: vec![0.0; 2],
            tokenizer: ByteLevelBpeTokenizer::from_tokenizer_json_bytes(&tok_json).unwrap(),
            table: EmbeddingTable::from_bf16_bytes("embeddings", 1, WIDTH, embed_bytes).unwrap(),
            prompts,
            default_voice: "lingxiaorou".to_string(),
            default_seed: DEFAULT_RNG_SEED,
        }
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
        let embed_bytes = vec![0u8; WIDTH * 2];
        let backbone = make_synthetic_backbone(n_layers, &payloads, &embed_bytes);

        let pool_serial = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
        let cpu_serial = PoolCpuBackend::new(&pool_serial);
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
            ..State::default()
        };
        let mut last_ref = [0.0_f32; WIDTH];
        for tok in &tokens {
            last_ref = backbone.step(&cpu_serial, &mut st_ref, *tok, &cancel).unwrap();
        }

        // Exercise true multi-worker concurrency across 2, 3, and 4 workers (explicit non-empty
        // core masks so `active_threads == n_workers`, never collapsing to 1).
        for n_workers in [2usize, 3, 4] {
            let cores: Vec<usize> = (0..n_workers).collect();
            let pool_team = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, cores);
            let observed_workers = AtomicUsize::new(0);
            pool_team.run_team(|_, nw, barrier| {
                observed_workers.store(nw, Ordering::Relaxed);
                let _ = barrier.wait();
            });
            assert_eq!(
                observed_workers.load(Ordering::Relaxed),
                n_workers,
                "run_team did not engage all {n_workers} workers"
            );

            let cpu_team = PoolCpuBackend::new(&pool_team);
            let mut st_team = State {
                cache: KvCache::new(n_layers, 128, 32),
                ..State::default()
            };
            let mut last_team = [0.0_f32; WIDTH];
            for tok in &tokens {
                last_team = backbone.step(&cpu_team, &mut st_team, *tok, &cancel).unwrap();
            }
            let max_team_diff = last_ref
                .iter()
                .zip(&last_team)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_team_diff < 1e-5,
                "step_team ({n_workers}w) diverged from serial: max_diff={max_team_diff}"
            );
            assert_eq!(st_team.cache.len(), 7);
            for l in 0..n_layers {
                let (kr, vr) = st_ref.cache.layer(l);
                let (kt, vt) = st_team.cache.layer(l);
                let k_diff = kr
                    .iter()
                    .zip(kt)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let v_diff = vr
                    .iter()
                    .zip(vt)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    k_diff < 1e-5 && v_diff < 1e-5,
                    "KV team ({n_workers}w) diff layer {l}: {k_diff}/{v_diff}"
                );
            }

            // Also verify prefill_batch under 4 real workers.
            if n_workers == 4 {
                let mut st_batch = State {
                    cache: KvCache::new(n_layers, 128, 32),
                    ..State::default()
                };
                let last_batch = backbone
                    .prefill_batch(&cpu_team, &mut st_batch, &tokens, &cancel)
                    .unwrap();
                let max_batch_diff = last_ref
                    .iter()
                    .zip(&last_batch)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_batch_diff < 1e-5,
                    "prefill_batch diverged from serial: max_diff={max_batch_diff}"
                );
                assert_eq!(st_batch.cache.len(), 7);
                for l in 0..n_layers {
                    let (kr, vr) = st_ref.cache.layer(l);
                    let (kb, vb) = st_batch.cache.layer(l);
                    let k_diff = kr
                        .iter()
                        .zip(kb)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    let v_diff = vr
                        .iter()
                        .zip(vb)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        k_diff < 1e-5 && v_diff < 1e-5,
                        "KV batch diff layer {l}: {k_diff}/{v_diff}"
                    );
                }

                // Verify BatchScratch reuse across long -> short -> long matches fresh State.
                st_batch.cache.reset();
                let short_reused = backbone
                    .prefill_batch(&cpu_team, &mut st_batch, &tokens[..3], &cancel)
                    .unwrap();
                let mut st_short_fresh = State {
                    cache: KvCache::new(n_layers, 128, 32),
                    ..State::default()
                };
                let short_fresh = backbone
                    .prefill_batch(&cpu_team, &mut st_short_fresh, &tokens[..3], &cancel)
                    .unwrap();
                for (a, b) in short_reused.iter().zip(&short_fresh) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                st_batch.cache.reset();
                let long_reused = backbone
                    .prefill_batch(&cpu_team, &mut st_batch, &tokens, &cancel)
                    .unwrap();
                for (a, b) in long_reused.iter().zip(&last_batch) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }

                // Multi-worker cancellation (both pre-cancelled and concurrent mid-step)
                // leaves cache.len() untouched and allows subsequent retries to succeed.
                let cancel_now = CancelToken::new();
                cancel_now.cancel();
                let len_before = st_team.cache.len();
                assert!(matches!(
                    backbone.step(&cpu_team, &mut st_team, tokens[0], &cancel_now),
                    Err(TtsError::Cancelled)
                ));
                assert_eq!(st_team.cache.len(), len_before);

                // Deterministic mid-final-layer cancellation (triggered right after worker 0
                // passes the layer-start barrier of the last layer) must reject KV commit and
                // leave cache.len() untouched so subsequent retries succeed.
                let mid_cancel = CancelToken::new();
                st_team.cache.ensure_capacity(len_before + 1);
                let mid_res = team::step_team_with_hook(
                    &backbone,
                    &pool_team,
                    &mut st_team,
                    tokens[0],
                    len_before,
                    &mid_cancel,
                    &|layer_idx| {
                        if layer_idx + 1 == n_layers {
                            mid_cancel.cancel();
                        }
                    },
                );
                assert!(matches!(mid_res, Err(TtsError::Cancelled)));
                assert_eq!(st_team.cache.len(), len_before);
                backbone
                    .step(&cpu_team, &mut st_team, tokens[0], &CancelToken::new())
                    .unwrap();
                assert_eq!(st_team.cache.len(), len_before + 1);
            }
        }
    }

    #[test]
    fn condition_rejects_non_finite_stop_logits() {
        let embed_bytes = vec![0u8; WIDTH * 2];
        let mut backbone = make_synthetic_backbone(0, &[], &embed_bytes);
        backbone.bias = vec![0.0, f32::NAN];
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
        let cpu = PoolCpuBackend::new(&pool);
        assert!(matches!(
            backbone.condition(&cpu, [1.0; WIDTH]),
            Err(TtsError::Internal(_))
        ));
    }

    #[test]
    fn model_config_parses_single_and_multi_voice_layouts() {
        let single_json = serde_json::json!({
            "prefix": [1, 2, 3],
            "suffix": [4],
            "speaker_pad": 1
        });
        match parse_model_config(&single_json).unwrap() {
            ModelConfig::Single(p) => {
                assert_eq!(p.prefix, [1, 2, 3]);
                assert_eq!(p.speaker_pad, 1);
                validate_prompt(&p, 10).unwrap();
                assert!(validate_prompt(&p, 4).is_err());
            }
            ModelConfig::Multi { .. } => panic!("expected legacy single prompt"),
        }

        let multi_json = serde_json::json!({
            "seed": 4242,
            "prompts": {
                "voice_a": { "prefix": [1, 2], "suffix": [3], "speaker_pad": 0 },
                "voice_b": { "prefix": [1, 2, 3], "suffix": [4, 5], "speaker_pad": 2 }
            }
        });
        match parse_model_config(&multi_json).unwrap() {
            ModelConfig::Multi { prompts, seed } => {
                assert_eq!(seed, 4242);
                assert_eq!(prompts.len(), 2);
                assert_eq!(prompts["voice_b"].prefix.len(), 3);
                validate_prompt(&prompts["voice_a"], 10).unwrap();
                validate_prompt(&prompts["voice_b"], 10).unwrap();
            }
            ModelConfig::Single(_) => panic!("expected multi-voice prompts"),
        }

        // Mixed, corrupted, or out-of-range configs must fail closed instead of falling back.
        for bad in [
            serde_json::json!({
                "prefix": [1, 2],
                "suffix": [3],
                "speaker_pad": 0,
                "prompts": null,
                "seed": -1
            }),
            serde_json::json!({
                "prefix": [1, 2],
                "suffix": [3],
                "speaker_pad": 0,
                "prompts": { "a": { "prefix": [1], "suffix": [2], "speaker_pad": 0 } }
            }),
            serde_json::json!({
                "prompts": { "a": { "prefix": [1], "suffix": [2], "speaker_pad": 0 } },
                "seed": -1
            }),
            serde_json::json!({
                "prompts": { "a": { "prefix": [1], "suffix": [2], "speaker_pad": 0, "extra": 1 } }
            }),
        ] {
            assert!(
                matches!(parse_model_config(&bad), Err(TtsError::InvalidModel(_))),
                "expected InvalidModel for {bad}"
            );
        }
    }
}
