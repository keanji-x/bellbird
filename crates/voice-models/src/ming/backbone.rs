//! Dense Qwen2 token recurrence. New KV rows become visible only after every layer succeeds.
use super::Hidden;
use voice_contract::{CancelToken, TtsError};
use voice_hal::row_q8::RowQ8;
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
        if pos >= CONTEXT || cache.num_layers() != LAYERS || cache.kv_dim() != 128 {
            return Err(TtsError::InvalidArgument("Ming KV layout or length".into()));
        }
        cache.ensure_capacity(pos + 1);
        let mut qkv = [0.; 1152];
        let mut h = [0.; WIDTH];
        let mut attn = [0.; WIDTH];
        let mut scores = [0.; CONTEXT];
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
            gqa_attend_single(
                &qkv[..896],
                keys,
                values,
                pos + 1,
                14,
                7,
                64,
                128,
                0.125,
                &mut scores,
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
