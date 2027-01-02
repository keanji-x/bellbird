//! Dense Qwen2 token recurrence. New KV rows become visible only after every layer succeeds.

use super::{decode::DecodeScratch, Hidden};
use std::collections::HashMap;
use voice_contract::{CancelToken, TtsError};
use voice_hal::{ops, row_q8::RowQ8, QuantDType};
use voice_nn::{gqa_attend_single, ComputeBackend, EmbeddingTable, KvCache, PoolCpuBackend, RopeTable};
use voice_runtime::package::WeightPackage;
use voice_tokenizer::ByteLevelBpeTokenizer;

const WIDTH: usize = 896;
const FF: usize = 4864;
pub(super) const CONTEXT: usize = 1024;
const LAYERS: usize = 24;
const LATENT_DIM: usize = 64;
pub(super) const MAX_PROMPT_AUDIO_FRAMES: usize = 64;
const MAX_PROMPT_TOKENS: usize = 384;

fn reserve_to<T>(vec: &mut Vec<T>, target: usize) {
    if vec.capacity() < target {
        vec.reserve(target - vec.len());
    }
}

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

fn deserialize_non_null_string<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    <String as serde::Deserialize>::deserialize(deserializer).map(Some)
}

#[derive(Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Prompt {
    prefix: Vec<usize>,
    suffix: Vec<usize>,
    speaker_pad: usize,
    #[serde(default, deserialize_with = "deserialize_non_null_string")]
    speaker_embed: Option<String>,
    #[serde(default, deserialize_with = "deserialize_non_null_string")]
    prompt_audio_embeds: Option<String>,
    #[serde(default, deserialize_with = "deserialize_non_null_string")]
    prompt_last_latent: Option<String>,
}

#[derive(Clone)]
struct ResolvedPrompt {
    prefix: Vec<usize>,
    suffix: Vec<usize>,
    speaker_pad: usize,
    speaker_embed: Option<Box<Hidden>>,
    prompt_audio_embeds: Vec<Hidden>,
    prompt_last_latent: Option<Box<super::Latent>>,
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
            .speaker_embed
            .as_deref()
            .is_some_and(str::is_empty)
        || prompt
            .prompt_audio_embeds
            .as_deref()
            .is_some_and(str::is_empty)
        || prompt
            .prompt_last_latent
            .as_deref()
            .is_some_and(str::is_empty)
        || prompt.prompt_audio_embeds.is_some() != prompt.prompt_last_latent.is_some()
        || (prompt.prompt_audio_embeds.is_some() && prompt.speaker_embed.is_none())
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

fn load_checked_f32_vec(
    pkg: &WeightPackage,
    name: &str,
    label: &str,
    expected_elems: usize,
) -> Result<Vec<f32>, TtsError> {
    let v = finite_vec(name, pkg.tensor_f32_vec_checked(name, expected_elems)?)?;
    if !v.iter().any(|&x| x != 0.0) {
        return Err(TtsError::InvalidModel(format!(
            "Ming {label} {name} must be non-zero"
        )));
    }
    Ok(v)
}

fn require_f32_shape(
    pkg: &WeightPackage,
    name: &str,
    label: &str,
) -> Result<(u16, [u64; 4]), TtsError> {
    let (entry, _) = pkg
        .tensor_bytes(name)
        .ok_or_else(|| TtsError::InvalidModel(format!("missing tensor: {name}")))?;
    if entry.dtype != QuantDType::F32 {
        return Err(TtsError::InvalidModel(format!(
            "Ming {label} {name} must have dtype F32, got {:?}",
            entry.dtype
        )));
    }
    Ok((entry.ndim, entry.shape))
}

fn load_checked_f32_1d<const N: usize>(
    pkg: &WeightPackage,
    name: &str,
    label: &str,
) -> Result<[f32; N], TtsError> {
    let (ndim, shape) = require_f32_shape(pkg, name, label)?;
    if ndim != 1 || shape[0] != N as u64 {
        return Err(TtsError::InvalidModel(format!(
            "Ming {label} {name} must have shape [{N}], got ndim={ndim} shape={:?}",
            &shape[..usize::from(ndim).min(4)]
        )));
    }
    let v = load_checked_f32_vec(pkg, name, label, N)?;
    let mut arr = [0.0f32; N];
    arr.copy_from_slice(&v);
    Ok(arr)
}

fn load_checked_prompt_audio_embeds(
    pkg: &WeightPackage,
    name: &str,
) -> Result<Vec<Hidden>, TtsError> {
    let (ndim, shape) = require_f32_shape(pkg, name, "prompt_audio_embeds")?;
    if ndim != 2
        || shape[1] != WIDTH as u64
        || !(1..=MAX_PROMPT_AUDIO_FRAMES as u64).contains(&shape[0])
    {
        return Err(TtsError::InvalidModel(format!(
            "Ming prompt_audio_embeds {name} must have shape [1..={MAX_PROMPT_AUDIO_FRAMES}, {WIDTH}], got ndim={ndim} shape={:?}",
            &shape[..usize::from(ndim).min(4)]
        )));
    }
    let frames = shape[0] as usize;
    let v = load_checked_f32_vec(pkg, name, "prompt_audio_embeds", frames * WIDTH)?;
    Ok(v.as_chunks::<WIDTH>().0.to_vec())
}

fn resolve_prompt(
    pkg: &WeightPackage,
    prompt: Prompt,
    vocab_rows: usize,
) -> Result<ResolvedPrompt, TtsError> {
    validate_prompt(&prompt, vocab_rows)?;
    let speaker_embed = match prompt.speaker_embed.as_deref() {
        Some(name) => Some(Box::new(load_checked_f32_1d::<WIDTH>(
            pkg,
            name,
            "speaker_embed",
        )?)),
        None => None,
    };
    let (prompt_audio_embeds, prompt_last_latent) = match (
        prompt.prompt_audio_embeds.as_deref(),
        prompt.prompt_last_latent.as_deref(),
    ) {
        (Some(audio_name), Some(last_name)) => (
            load_checked_prompt_audio_embeds(pkg, audio_name)?,
            Some(Box::new(load_checked_f32_1d::<LATENT_DIM>(
                pkg,
                last_name,
                "prompt_last_latent",
            )?)),
        ),
        (None, None) => (Vec::new(), None),
        _ => unreachable!("validate_prompt enforces strict pairing"),
    };
    if prompt.prefix.len() + prompt.suffix.len() + prompt_audio_embeds.len() >= MAX_PROMPT_TOKENS {
        return Err(TtsError::InvalidModel(
            "Ming prompt prefix + suffix + prompt_audio_embeds leaves no room for text tokens"
                .into(),
        ));
    }
    Ok(ResolvedPrompt {
        prefix: prompt.prefix,
        suffix: prompt.suffix,
        speaker_pad: prompt.speaker_pad,
        speaker_embed,
        prompt_audio_embeds,
        prompt_last_latent,
    })
}

pub struct Backbone<'a> {
    layers: Vec<Layer<'a>>,
    rope: RopeTable,
    norm: Vec<f32>,
    stop: Vec<f32>,
    bias: Vec<f32>,
    tokenizer: ByteLevelBpeTokenizer,
    table: EmbeddingTable<'a>,
    prompts: HashMap<String, ResolvedPrompt>,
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
    pub(super) decode: DecodeScratch,
}

impl State {
    pub(super) fn cache_and_prefill(&mut self) -> (&mut KvCache, &mut PrefillScratch) {
        (&mut self.cache, &mut self.prefill)
    }

    pub(super) fn reset(&mut self) {
        self.cache.reset();
        self.decode.reset();
    }

    pub(super) fn reserve_batch(&mut self, m: usize) {
        if m <= 1 {
            return;
        }
        reserve_to(&mut self.batch.x, m * WIDTH);
        reserve_to(&mut self.batch.h, m * WIDTH);
        reserve_to(&mut self.batch.qkv, m * 1152);
        reserve_to(&mut self.batch.attn, m * WIDTH);
        reserve_to(&mut self.batch.gu, m * 2 * FF);
        reserve_to(&mut self.batch.act, m * FF);
    }

    pub(super) fn reserve_prefill(&mut self, p: usize, n: usize) {
        let win = super::prefill::WINDOW_LEN;
        reserve_to(&mut self.prefill.x, win);
        reserve_to(&mut self.prefill.y, win);
        reserve_to(&mut self.prefill.kv, 16 * win * 64);
        self.cache.ensure_capacity(p + n);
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
            + self.decode.heap_bytes()
    }
}

impl Default for State {
    fn default() -> Self {
        Self {
            cache: KvCache::new(LAYERS, 128, 256),
            scratch: vec![0; FF * 2],
            batch: BatchScratch::default(),
            prefill: PrefillScratch::default(),
            decode: DecodeScratch::default(),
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
                let resolved = resolve_prompt(pkg, prompt, table.rows())?;
                let mut map = HashMap::with_capacity(1);
                map.insert(default_voice.clone(), resolved);
                (map, DEFAULT_RNG_SEED)
            }
            ModelConfig::Multi {
                mut prompts,
                seed,
            } => {
                if prompts.len() != pkg.metadata.voices.len() {
                    return Err(TtsError::InvalidModel(
                        "Ming prompts map must match declared voices".into(),
                    ));
                }
                let mut resolved_map = HashMap::with_capacity(prompts.len());
                for v in &pkg.metadata.voices {
                    let prompt = prompts.remove(&v.voice_id).ok_or_else(|| {
                        TtsError::InvalidModel(format!(
                            "missing Ming prompt for voice {}",
                            v.voice_id
                        ))
                    })?;
                    resolved_map.insert(
                        v.voice_id.clone(),
                        resolve_prompt(pkg, prompt, table.rows())?,
                    );
                }
                (resolved_map, seed)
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
        let voice_embed_bytes = self
            .prompts
            .values()
            .map(|p| {
                let spk = usize::from(p.speaker_embed.is_some()) * WIDTH;
                let audio = p.prompt_audio_embeds.len() * WIDTH;
                let last = usize::from(p.prompt_last_latent.is_some()) * LATENT_DIM;
                (spk + audio + last) as u64
            })
            .sum::<u64>()
            * f32_bytes;
        (per_layer_f32 + (self.norm.len() + self.stop.len() + self.bias.len()) as u64) * f32_bytes
            + rope_bytes
            + voice_embed_bytes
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

    /// Initial acoustic history latent for DiT step 0 (zeros for IP/BASIC, tail frame for TTS anchor).
    pub(super) fn initial_latent_for(&self, voice_id: &str) -> Result<super::Latent, TtsError> {
        self.prompts
            .get(voice_id)
            .map(|p| {
                p.prompt_last_latent
                    .as_deref()
                    .copied()
                    .unwrap_or([0.; LATENT_DIM])
            })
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
        let total = p.prefix.len() + body.len() + p.suffix.len() + p.prompt_audio_embeds.len();
        if body.is_empty() || total > MAX_PROMPT_TOKENS {
            return Err(TtsError::InvalidArgument("Ming prompt length".into()));
        }
        let mut seq = Vec::with_capacity(total);
        let ids = p
            .prefix
            .iter()
            .copied()
            .chain(body.into_iter().map(|i| i as usize))
            .chain(p.suffix.iter().copied());
        for (j, id) in ids.enumerate() {
            if j == p.speaker_pad {
                seq.push(p.speaker_embed.as_deref().copied().unwrap_or([0.; WIDTH]));
            } else {
                let mut x = [0.; WIDTH];
                self.table.lookup(id, &mut x)?;
                seq.push(x);
            }
        }
        seq.extend_from_slice(&p.prompt_audio_embeds);
        Ok(seq)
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
pub(super) mod tests {
    use super::*;
    use voice_hal::{ClusterRole, ClusterThreadPool};
    use voice_nn::PoolCpuBackend;

    pub(crate) fn make_zero_row_q8_payloads() -> [Vec<u8>; 4] {
        let make = |n: usize, k: usize| {
            let mut bytes = vec![0u8; n * 4 + n * k];
            for i in 0..n {
                bytes[i * 4..(i + 1) * 4].copy_from_slice(&0.001_f32.to_le_bytes());
            }
            bytes
        };
        [
            make(1152, WIDTH),
            make(WIDTH, WIDTH),
            make(FF * 2, WIDTH),
            make(WIDTH, FF),
        ]
    }

    pub(crate) fn make_synthetic_backbone_shared<'a>(
        n_layers: usize,
        payloads: &'a [Vec<u8>; 4],
        embed_bytes: &'a [u8],
        voice_id: &str,
        prefix_len: usize,
        suffix_len: usize,
        stop_bias: [f32; 2],
    ) -> Backbone<'a> {
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(Layer {
                input: vec![1.0; WIDTH],
                post: vec![1.0; WIDTH],
                bias: vec![0.0; 1152],
                qkv: RowQ8::from_payload(1152, WIDTH, &payloads[0]).unwrap(),
                out: RowQ8::from_payload(WIDTH, WIDTH, &payloads[1]).unwrap(),
                gate_up: RowQ8::from_payload(FF * 2, WIDTH, &payloads[2]).unwrap(),
                down: RowQ8::from_payload(WIDTH, FF, &payloads[3]).unwrap(),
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
            voice_id.to_string(),
            ResolvedPrompt {
                prefix: vec![0; prefix_len],
                suffix: vec![0; suffix_len],
                speaker_pad: 0,
                speaker_embed: None,
                prompt_audio_embeds: Vec::new(),
                prompt_last_latent: None,
            },
        );
        let vocab_rows = embed_bytes.len() / (WIDTH * 2);
        Backbone {
            layers,
            rope: RopeTable::new(64, CONTEXT, 1e6),
            norm: vec![1.0; WIDTH],
            stop: vec![0.0; 2 * WIDTH],
            bias: stop_bias.to_vec(),
            tokenizer: ByteLevelBpeTokenizer::from_tokenizer_json_bytes(&tok_json).unwrap(),
            table: EmbeddingTable::from_bf16_bytes("embeddings", vocab_rows, WIDTH, embed_bytes)
                .unwrap(),
            prompts,
            default_voice: voice_id.to_string(),
            default_seed: DEFAULT_RNG_SEED,
        }
    }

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
            ResolvedPrompt {
                prefix: vec![0],
                suffix: vec![0],
                speaker_pad: 0,
                speaker_embed: None,
                prompt_audio_embeds: Vec::new(),
                prompt_last_latent: None,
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
    fn prefill_batch_matches_sequential_reference_and_respects_cancel() {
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
        let pool_batch = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
        let cpu_batch = PoolCpuBackend::new(&pool_batch);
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

        let mut st_batch = State {
            cache: KvCache::new(n_layers, 128, 32),
            ..State::default()
        };
        let last_batch = backbone
            .prefill_batch(&cpu_batch, &mut st_batch, &tokens, &cancel)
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
            .prefill_batch(&cpu_batch, &mut st_batch, &tokens[..3], &cancel)
            .unwrap();
        let mut st_short_fresh = State {
            cache: KvCache::new(n_layers, 128, 32),
            ..State::default()
        };
        let short_fresh = backbone
            .prefill_batch(&cpu_batch, &mut st_short_fresh, &tokens[..3], &cancel)
            .unwrap();
        for (a, b) in short_reused.iter().zip(&short_fresh) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        st_batch.cache.reset();
        let long_reused = backbone
            .prefill_batch(&cpu_batch, &mut st_batch, &tokens, &cancel)
            .unwrap();
        for (a, b) in long_reused.iter().zip(&last_batch) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Pre-cancelled step leaves cache.len() untouched and subsequent retries succeed.
        let cancel_now = CancelToken::new();
        cancel_now.cancel();
        let len_before = st_ref.cache.len();
        assert!(matches!(
            backbone.step(&cpu_serial, &mut st_ref, tokens[0], &cancel_now),
            Err(TtsError::Cancelled)
        ));
        assert_eq!(st_ref.cache.len(), len_before);
        backbone
            .step(&cpu_serial, &mut st_ref, tokens[0], &CancelToken::new())
            .unwrap();
        assert_eq!(st_ref.cache.len(), len_before + 1);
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
                "voice_b": {
                    "prefix": [1, 2, 3],
                    "suffix": [4, 5],
                    "speaker_pad": 2,
                    "speaker_embed": "voices.voice_b.spk_embed"
                }
            }
        });
        match parse_model_config(&multi_json).unwrap() {
            ModelConfig::Multi { prompts, seed } => {
                assert_eq!(seed, 4242);
                assert_eq!(prompts.len(), 2);
                assert_eq!(prompts["voice_b"].prefix.len(), 3);
                assert_eq!(
                    prompts["voice_b"].speaker_embed.as_deref(),
                    Some("voices.voice_b.spk_embed")
                );
                assert!(prompts["voice_a"].speaker_embed.is_none());
                validate_prompt(&prompts["voice_a"], 10).unwrap();
                validate_prompt(&prompts["voice_b"], 10).unwrap();
            }
            ModelConfig::Single(_) => panic!("expected multi-voice prompts"),
        }

        // Empty speaker_embed tensor name must fail closed.
        let empty_spk = Prompt {
            prefix: vec![1, 2],
            suffix: vec![3],
            speaker_pad: 0,
            speaker_embed: Some(String::new()),
            prompt_audio_embeds: None,
            prompt_last_latent: None,
        };
        assert!(matches!(
            validate_prompt(&empty_spk, 10),
            Err(TtsError::InvalidModel(_))
        ));

        // Prompt injection uses speaker_embed at speaker_pad and leaves other slots untouched.
        let dummy_payloads: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let embed_bytes = vec![0u8; 256 * WIDTH * 2];
        let mut backbone = make_synthetic_backbone_shared(
            0,
            &dummy_payloads,
            &embed_bytes,
            "lingxiaorou",
            1,
            1,
            [0.0, 0.0],
        );
        let custom_spk = [0.25f32; WIDTH];
        backbone.prompts.get_mut("lingxiaorou").unwrap().speaker_embed = Some(Box::new(custom_spk));
        let seq = backbone.prompt_for("lingxiaorou", "A").unwrap();
        assert_eq!(seq[0], custom_spk);
        assert_eq!(seq[1], [0.0f32; WIDTH]);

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
            serde_json::json!({
                "prefix": [1, 2],
                "suffix": [3],
                "speaker_pad": 0,
                "speaker_embed": null
            }),
            serde_json::json!({
                "prompts": { "a": { "prefix": [1], "suffix": [2], "speaker_pad": 0, "speaker_embed": null } }
            }),
        ] {
            assert!(
                matches!(parse_model_config(&bad), Err(TtsError::InvalidModel(_))),
                "expected InvalidModel for {bad}"
            );
        }
    }
}
