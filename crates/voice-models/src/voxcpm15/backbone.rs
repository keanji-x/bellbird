//! LongRoPE tables, biased linear projections, and unified MiniCPM4 transformer blocks.

use voice_contract::{CancelToken, TtsError};
use voice_hal::ops::{rmsnorm_batch, silu_mul};
use voice_hal::{ClusterThreadPool, KleidiCpuBackend, RepackCache, StaticArena};

use crate::nn::LinearWeight;
use crate::qtts_format::QttsContainer;

use super::{VoxCpm15Dims, PREFILL_CHUNK};

// ============================================================================
// 3. LongRoPE Table (`MiniCPMLongRoPE`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct LongRopeTable {
    pub head_dim: usize,
    pub max_seq: usize,
    pub cos: Vec<f32>, // [max_seq, head_dim / 2]
    pub sin: Vec<f32>, // [max_seq, head_dim / 2]
}

impl LongRopeTable {
    pub fn new(
        head_dim: usize,
        max_seq: usize,
        theta: f32,
        max_position_embeddings: usize,
        original_max_position_embeddings: usize,
        short_factor: &[f32],
    ) -> Self {
        let half = head_dim / 2;
        let scale = (max_position_embeddings as f64)
            / (original_max_position_embeddings.max(2) as f64);
        let scaling_factor = (1.0
            + scale.ln() / (original_max_position_embeddings.max(2) as f64).ln())
        .sqrt() as f32;

        let mut inv_freq = vec![0.0f32; half];
        for (i, slot) in inv_freq.iter_mut().enumerate() {
            let ext = short_factor.get(i).copied().unwrap_or(1.0);
            let base_inv = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
            *slot = base_inv / ext;
        }

        let mut cos = vec![0.0f32; max_seq * half];
        let mut sin = vec![0.0f32; max_seq * half];
        for pos in 0..max_seq {
            let p = pos as f32;
            let row = pos * half;
            for i in 0..half {
                let angle = p * inv_freq[i];
                cos[row + i] = angle.cos() * scaling_factor;
                sin[row + i] = angle.sin() * scaling_factor;
            }
        }
        Self {
            head_dim,
            max_seq,
            cos,
            sin,
        }
    }

    /// Fill full-width `[cos_half, cos_half]` and `[sin_half, sin_half]` (`head_dim` elements)
    /// at sequence position `pos` for external split-half RoPE accelerators (e.g. QNN HTP LM shards).
    #[inline]
    pub fn fill_cos_sin_full(&self, pos: usize, cos_out: &mut [f32], sin_out: &mut [f32]) {
        let half = self.head_dim / 2;
        debug_assert!(pos < self.max_seq);
        debug_assert_eq!(cos_out.len(), self.head_dim);
        debug_assert_eq!(sin_out.len(), self.head_dim);
        let base = pos * half;
        cos_out[..half].copy_from_slice(&self.cos[base..base + half]);
        cos_out[half..self.head_dim].copy_from_slice(&self.cos[base..base + half]);
        sin_out[..half].copy_from_slice(&self.sin[base..base + half]);
        sin_out[half..self.head_dim].copy_from_slice(&self.sin[base..base + half]);
    }

    /// Apply split-half LongRoPE in-place to `num_heads` contiguous heads at `pos`.
    #[inline]
    pub fn apply_inplace(&self, vec: &mut [f32], num_heads: usize, pos: usize) {
        let half = self.head_dim / 2;
        debug_assert!(pos < self.max_seq);
        debug_assert_eq!(vec.len(), num_heads * self.head_dim);
        let c = &self.cos[pos * half..(pos + 1) * half];
        let s = &self.sin[pos * half..(pos + 1) * half];
        for h in 0..num_heads {
            let head = &mut vec[h * self.head_dim..(h + 1) * self.head_dim];
            for i in 0..half {
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * c[i] - x1 * s[i];
                head[i + half] = x1 * c[i] + x0 * s[i];
            }
        }
    }
}

// ============================================================================
// 4. Zero-Copy Weight Wrappers & Unified `MiniCpmBlock` (48 layers total!)
// ============================================================================

pub(super) struct BiasedLinear<'a> {
    pub(super) weight: LinearWeight<'a>,
    pub(super) bias: Vec<f32>,
}

impl<'a> BiasedLinear<'a> {
    pub(super) fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        prefix: &str,
    ) -> Result<Self, TtsError> {
        let weight = LinearWeight::load(container, repack, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if bias.len() != weight.n() {
            return Err(TtsError::InvalidModel(format!(
                "{prefix} bias len {} != weight n {}",
                bias.len(),
                weight.n()
            )));
        }
        Ok(Self { weight, bias })
    }

    pub(super) fn forward(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        m: usize,
        lhs: &[f32],
        dst: &mut [f32],
    ) {
        let n = self.weight.n();
        self.weight.matmul(backend, pool, arena, m, lhs, dst);
        for row in 0..m {
            let r = &mut dst[row * n..(row + 1) * n];
            for j in 0..n {
                r[j] += self.bias[j];
            }
        }
    }
}

/// Unified MiniCPM-4 transformer block powering `base_lm` (24L), `residual_lm` (8L),
/// `feat_encoder` (8L), and `feat_decoder` / `LocDiT` (8L).
pub(super) struct MiniCpmBlock<'a> {
    pub(super) input_norm: Vec<f32>,
    pub(super) post_attn_norm: Vec<f32>,
    pub(super) q_proj: LinearWeight<'a>,
    pub(super) k_proj: LinearWeight<'a>,
    pub(super) v_proj: LinearWeight<'a>,
    pub(super) o_proj: LinearWeight<'a>,
    pub(super) gate_proj: LinearWeight<'a>,
    pub(super) up_proj: LinearWeight<'a>,
    pub(super) down_proj: LinearWeight<'a>,
}

impl<'a> MiniCpmBlock<'a> {
    pub(super) fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        prefix: &str,
    ) -> Result<Self, TtsError> {
        Ok(Self {
            input_norm: container.tensor_f32_vec(&format!("{prefix}.input_layernorm.weight"))?,
            post_attn_norm: container
                .tensor_f32_vec(&format!("{prefix}.post_attention_layernorm.weight"))?,
            q_proj: LinearWeight::load(container, repack, &format!("{prefix}.self_attn.q_proj.weight"))?,
            k_proj: LinearWeight::load(container, repack, &format!("{prefix}.self_attn.k_proj.weight"))?,
            v_proj: LinearWeight::load(container, repack, &format!("{prefix}.self_attn.v_proj.weight"))?,
            o_proj: LinearWeight::load(container, repack, &format!("{prefix}.self_attn.o_proj.weight"))?,
            gate_proj: LinearWeight::load(container, repack, &format!("{prefix}.mlp.gate_proj.weight"))?,
            up_proj: LinearWeight::load(container, repack, &format!("{prefix}.mlp.up_proj.weight"))?,
            down_proj: LinearWeight::load(container, repack, &format!("{prefix}.mlp.down_proj.weight"))?,
        })
    }
}

pub(super) struct MiniCpmBackbone<'a> {
    pub(super) observed: Option<crate::observation::Op>,
    pub(super) layers: Vec<MiniCpmBlock<'a>>,
    pub(super) final_norm: Vec<f32>,
    pub(super) hidden_size: usize,
    pub(super) intermediate_size: usize,
    pub(super) num_heads: usize,
    pub(super) num_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) rms_eps: f32,
    pub(super) residual_scale: f32,
    pub(super) use_rope: bool,
}

fn check_layer_indices(
    container: &QttsContainer,
    prefix: &str,
    count: usize,
) -> Result<(), TtsError> {
    for entry in &container.tensors {
        if let Some(suffix) = entry.name.strip_prefix(prefix) {
            if suffix
                .split('.')
                .next()
                .and_then(|n| n.parse::<usize>().ok())
                .is_none_or(|i| i >= count)
            {
                return Err(TtsError::InvalidModel(format!(
                    "unexpected layer tensor {}",
                    entry.name
                )));
            }
        }
    }
    Ok(())
}

impl<'a> MiniCpmBackbone<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        container: &'a QttsContainer,
        repack: &'a RepackCache,
        prefix: &str,
        num_layers: usize,
        h: usize,
        inter: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        use_rope: bool,
        dims: &VoxCpm15Dims,
    ) -> Result<Self, TtsError> {
        check_layer_indices(container, &format!("{prefix}.layers."), num_layers)?;
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(MiniCpmBlock::load(
                container,
                repack,
                &format!("{prefix}.layers.{i}"),
            )?);
        }
        let final_norm = container.tensor_f32_vec(&format!("{prefix}.norm.weight"))?;
        let q = num_heads * head_dim;
        let kv = num_kv_heads * head_dim;
        if final_norm.len() != h {
            return Err(TtsError::InvalidModel(format!(
                "{prefix} final norm length mismatch"
            )));
        }
        for (i, l) in layers.iter().enumerate() {
            if l.input_norm.len() != h
                || l.post_attn_norm.len() != h
                || !l.q_proj.matches(q, h)
                || !l.k_proj.matches(kv, h)
                || !l.v_proj.matches(kv, h)
                || !l.o_proj.matches(h, q)
                || !l.gate_proj.matches(inter, h)
                || !l.up_proj.matches(inter, h)
                || !l.down_proj.matches(h, inter)
            {
                return Err(TtsError::InvalidModel(format!(
                    "inconsistent {prefix}.layers.{i}"
                )));
            }
        }
        let residual_scale = if dims.use_mup {
            dims.scale_depth / (num_layers as f32).sqrt()
        } else {
            1.0f32
        };
        Ok(Self {
            observed: match prefix {
                "base_lm" if dims.is_v2 => Some(crate::observation::Op::P0),
                "residual_lm" if dims.is_v2 => Some(crate::observation::Op::Res),
                _ => None,
            },
            layers,
            final_norm,
            hidden_size: h,
            intermediate_size: inter,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_eps: dims.rms_norm_eps,
            residual_scale,
            use_rope,
        })
    }

    /// Shared transformer layer + final RMSNorm pipeline across causal prefill, causal B1/Batch
    /// decode, and bidirectional encoder/DiT passes. `attend` receives `(layer_idx, q, k, v, scores, attn_out)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layers<F>(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        hidden: &mut [f32],
        m: usize,
        scratch: &mut MiniCpmScratch,
        cancel: &CancelToken,
        mut attend: F,
    ) -> Result<(), TtsError>
    where
        F: FnMut(usize, &mut [f32], &mut [f32], &[f32], &mut [f32], &mut [f32]),
    {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let res_scale = self.residual_scale;

        use crate::observation::{Op, Probe};
        let mut probe = self.observed.map(Probe::start);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Match the 0..14 shard exported by export_real_lm.py.
            if layer_idx == 14 && self.observed == Some(Op::P0) {
                if let Some(first) = probe.take() { first.finish(hidden); }
                probe = Some(Probe::start(Op::P1));
            }
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }

            let norm = &mut scratch.norm[..m * h];
            rmsnorm_batch(hidden, &layer.input_norm, h, self.rms_eps, norm);

            let q = &mut scratch.q[..m * q_dim];
            let k = &mut scratch.k[..m * kv_dim];
            let v = &mut scratch.v[..m * kv_dim];
            layer.q_proj.matmul(backend, pool, arena, m, norm, q);
            layer.k_proj.matmul(backend, pool, arena, m, norm, k);
            layer.v_proj.matmul(backend, pool, arena, m, norm, v);

            let attn_out = &mut scratch.attn_out[..m * q_dim];
            attend(layer_idx, q, k, v, &mut scratch.scores, attn_out);

            let proj_out = &mut scratch.proj_out[..m * h];
            layer
                .o_proj
                .matmul(backend, pool, arena, m, attn_out, proj_out);
            for (dst, &p) in hidden.iter_mut().zip(proj_out.iter()) {
                *dst += p * res_scale;
            }

            rmsnorm_batch(hidden, &layer.post_attn_norm, h, self.rms_eps, norm);
            let gate = &mut scratch.gate[..m * inter];
            let up = &mut scratch.up[..m * inter];
            layer.gate_proj.matmul(backend, pool, arena, m, norm, gate);
            layer.up_proj.matmul(backend, pool, arena, m, norm, up);
            let act = &mut scratch.act[..m * inter];
            silu_mul(gate, up, act);
            layer
                .down_proj
                .matmul(backend, pool, arena, m, act, proj_out);
            for (dst, &p) in hidden.iter_mut().zip(proj_out.iter()) {
                *dst += p * res_scale;
            }
        }

        let norm = &mut scratch.norm[..m * h];
        rmsnorm_batch(hidden, &self.final_norm, h, self.rms_eps, norm);
        hidden.copy_from_slice(norm);
        if let Some(last) = probe { last.finish(hidden); }
        Ok(())
    }

    /// Causal prefill over `seq_len` positions `[0..seq_len)`, filling `kv_cache` and writing
    /// final post-norm hidden states `[seq_len, H]` into `hidden` in-place.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_prefill_causal(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        rope: &LongRopeTable,
        hidden: &mut [f32],
        seq_len: usize,
        kv_cache: &mut BackboneKvCache,
        scratch: &mut MiniCpmScratch,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let group_size = self.num_heads / self.num_kv_heads;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        kv_cache.ensure_capacity(seq_len);
        if scratch.scores.len() < seq_len {
            scratch.scores.resize(seq_len, 0.0);
        }

        let mut start = 0usize;
        while start < seq_len {
            let chunk = (seq_len - start).min(PREFILL_CHUNK);
            scratch.ensure(chunk, h, q_dim, kv_dim, inter);
            let h_chunk = &mut hidden[start * h..(start + chunk) * h];

            self.run_layers(
                backend,
                pool,
                arena,
                h_chunk,
                chunk,
                scratch,
                cancel,
                |layer_idx, q, k, v, scores, attn_out| {
                    let (k_cache, v_cache) = kv_cache.layer_mut(layer_idx);
                    for c in 0..chunk {
                        let pos = start + c;
                        let q_tok = &mut q[c * q_dim..(c + 1) * q_dim];
                        let k_tok = &mut k[c * kv_dim..(c + 1) * kv_dim];
                        if self.use_rope {
                            rope.apply_inplace(q_tok, self.num_heads, pos);
                            rope.apply_inplace(k_tok, self.num_kv_heads, pos);
                        }
                        k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(k_tok);
                        v_cache[pos * kv_dim..(pos + 1) * kv_dim]
                            .copy_from_slice(&v[c * kv_dim..(c + 1) * kv_dim]);

                        let cur_len = pos + 1;
                        gqa_attend_single(
                            q_tok,
                            k_cache,
                            v_cache,
                            cur_len,
                            self.num_heads,
                            group_size,
                            self.head_dim,
                            kv_dim,
                            scale,
                            &mut scores[..cur_len],
                            &mut attn_out[c * q_dim..(c + 1) * q_dim],
                        );
                    }
                },
            )?;

            start += chunk;
        }

        kv_cache.len = seq_len;
        Ok(())
    }

    /// Single-token causal decode step at position `pos`, updating `kv_cache` and writing
    /// post-norm hidden state `[H]` into `out`. Strict `B = 1` delegation to [`decode_step_batch`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_step_causal(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        rope: &LongRopeTable,
        input: &[f32],
        pos: usize,
        kv_cache: &mut BackboneKvCache,
        scratch: &mut MiniCpmScratch,
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let prev_len = kv_cache.len;
        kv_cache.len = pos;
        let res = self.decode_step_batch(
            backend,
            pool,
            arena,
            rope,
            &[0],
            input,
            std::slice::from_mut(kv_cache),
            scratch,
            out,
            cancel,
        );
        if res.is_err() {
            kv_cache.len = prev_len;
        }
        res
    }

    /// Batched causal decode step across `batch_size = active_lanes.len()` (`1..=4`) independent
    /// sentences simultaneously, reading all backbone weights ONCE via KleidiAI `i8mm SMMLA`
    /// while each lane attends against its own independent `BackboneKvCache` at `kv_cache.len`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_step_batch(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        rope: &LongRopeTable,
        active_lanes: &[usize],
        inputs: &[f32],
        kv_caches: &mut [BackboneKvCache],
        scratch: &mut MiniCpmScratch,
        out_hidden: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let batch_size = active_lanes.len();
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let group_size = self.num_heads / self.num_kv_heads;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        if batch_size == 0 || batch_size > 4 {
            return Err(TtsError::InvalidArgument(format!(
                "MiniCpmBackbone::decode_step_batch expects 1..=4 active lanes, got {batch_size}"
            )));
        }
        if inputs.len() != batch_size * h || out_hidden.len() != batch_size * h {
            return Err(TtsError::InvalidArgument(format!(
                "decode_step_batch tensor length mismatch: inputs={} out={} expected={}",
                inputs.len(),
                out_hidden.len(),
                batch_size * h
            )));
        }

        let mut max_cur_len = 0usize;
        for (i, &lane) in active_lanes.iter().enumerate() {
            if lane >= kv_caches.len() {
                return Err(TtsError::InvalidArgument(format!(
                    "active lane {lane} out of bounds for {} kv_caches",
                    kv_caches.len()
                )));
            }
            if active_lanes[..i].contains(&lane) {
                return Err(TtsError::InvalidArgument(format!(
                    "duplicate active lane {lane} in decode_step_batch"
                )));
            }
            let pos = kv_caches[lane].len;
            if self.use_rope && pos >= rope.max_seq {
                return Err(TtsError::InvalidArgument(format!(
                    "lane {lane} position {pos} exceeds LongRopeTable max_seq {}",
                    rope.max_seq
                )));
            }
            let cur_len = pos + 1;
            kv_caches[lane].ensure_capacity(cur_len);
            max_cur_len = max_cur_len.max(cur_len);
        }

        scratch.ensure(batch_size, h, q_dim, kv_dim, inter);
        if scratch.scores.len() < max_cur_len {
            scratch.scores.resize(max_cur_len, 0.0);
        }

        out_hidden.copy_from_slice(inputs);

        self.run_layers(
            backend,
            pool,
            arena,
            out_hidden,
            batch_size,
            scratch,
            cancel,
            |layer_idx, q, k, v, scores, attn_out| {
                for (a, &lane) in active_lanes.iter().enumerate() {
                    let pos = kv_caches[lane].len;
                    let cur_len = pos + 1;
                    let q_row = &mut q[a * q_dim..(a + 1) * q_dim];
                    let k_row = &mut k[a * kv_dim..(a + 1) * kv_dim];
                    let v_row = &v[a * kv_dim..(a + 1) * kv_dim];

                    if self.use_rope {
                        rope.apply_inplace(q_row, self.num_heads, pos);
                        rope.apply_inplace(k_row, self.num_kv_heads, pos);
                    }

                    let (k_cache, v_cache) = kv_caches[lane].layer_mut(layer_idx);
                    k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(k_row);
                    v_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(v_row);

                    gqa_attend_single(
                        q_row,
                        k_cache,
                        v_cache,
                        cur_len,
                        self.num_heads,
                        group_size,
                        self.head_dim,
                        kv_dim,
                        scale,
                        &mut scores[..cur_len],
                        &mut attn_out[a * q_dim..(a + 1) * q_dim],
                    );
                }
            },
        )?;

        for &lane in active_lanes {
            kv_caches[lane].len += 1;
        }
        Ok(())
    }

    /// Batched bidirectional forward pass (`is_causal = false`) for `feat_encoder` (`B=1, S=5`, `m=5`)
    /// and `LocDiT` with CFG=2 (`B=2, S=9`, **`m=18`** — saturates Arm KleidiAI `i8mm SMMLA`!).
    ///
    /// Operates in-place on `hidden` of shape `[B * S, H]` (batch-major: `[b, s, h]`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_bidirectional(
        &self,
        backend: &KleidiCpuBackend,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        rope: &LongRopeTable,
        hidden: &mut [f32],
        batch: usize,
        seq_len: usize,
        scratch: &mut MiniCpmScratch,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let m = batch * seq_len;
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let group_size = self.num_heads / self.num_kv_heads;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        debug_assert_eq!(hidden.len(), m * h);
        scratch.ensure(m, h, q_dim, kv_dim, inter);
        if scratch.scores.len() < seq_len {
            scratch.scores.resize(seq_len, 0.0);
        }

        self.run_layers(
            backend,
            pool,
            arena,
            hidden,
            m,
            scratch,
            cancel,
            |_layer_idx, q, k, v, scores, attn_out| {
                // Apply LongRoPE at positions 0..seq_len independently for each batch item
                if self.use_rope {
                    for b in 0..batch {
                        for s in 0..seq_len {
                            let row = b * seq_len + s;
                            rope.apply_inplace(
                                &mut q[row * q_dim..(row + 1) * q_dim],
                                self.num_heads,
                                s,
                            );
                            rope.apply_inplace(
                                &mut k[row * kv_dim..(row + 1) * kv_dim],
                                self.num_kv_heads,
                                s,
                            );
                        }
                    }
                }

                // Bidirectional GQA per batch item (seq_len <= 11 -> L1-resident!)
                for b in 0..batch {
                    let k_b = &k[b * seq_len * kv_dim..(b + 1) * seq_len * kv_dim];
                    let v_b = &v[b * seq_len * kv_dim..(b + 1) * seq_len * kv_dim];
                    for s in 0..seq_len {
                        let row = b * seq_len + s;
                        gqa_attend_single(
                            &q[row * q_dim..(row + 1) * q_dim],
                            k_b,
                            v_b,
                            seq_len,
                            self.num_heads,
                            group_size,
                            self.head_dim,
                            kv_dim,
                            scale,
                            &mut scores[..seq_len],
                            &mut attn_out[row * q_dim..(row + 1) * q_dim],
                        );
                    }
                }
            },
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gqa_attend_single(
    q_tok: &[f32],
    k_seq: &[f32],
    v_seq: &[f32],
    kv_len: usize,
    num_heads: usize,
    group_size: usize,
    head_dim: usize,
    kv_dim: usize,
    scale: f32,
    scores: &mut [f32],
    o_tok: &mut [f32],
) {
    for head in 0..num_heads {
        let kv_h = head / group_size;
        let q_h = &q_tok[head * head_dim..(head + 1) * head_dim];
        let o_h = &mut o_tok[head * head_dim..(head + 1) * head_dim];

        let mut max_s = f32::NEG_INFINITY;
        for t in 0..kv_len {
            let k_h = &k_seq[t * kv_dim + kv_h * head_dim..][..head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_h[d] * k_h[d];
            }
            let sc = dot * scale;
            scores[t] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }

        let mut sum_exp = 0.0f32;
        for s in &mut scores[..kv_len] {
            let e = (*s - max_s).exp();
            *s = e;
            sum_exp += e;
        }
        let inv_sum = 1.0f32 / sum_exp;

        o_h.fill(0.0);
        for t in 0..kv_len {
            let w = scores[t] * inv_sum;
            let v_h = &v_seq[t * kv_dim + kv_h * head_dim..][..head_dim];
            for d in 0..head_dim {
                o_h[d] += w * v_h[d];
            }
        }
    }
}

pub(super) struct BackboneKvCache {
    pub(super) num_layers: usize,
    pub(super) kv_dim: usize,
    pub(super) cap: usize,
    pub(super) len: usize,
    pub(super) k: Vec<Vec<f32>>,
    pub(super) v: Vec<Vec<f32>>,
}

impl BackboneKvCache {
    pub(super) fn new(num_layers: usize, kv_dim: usize, initial_cap: usize) -> Self {
        let cap = initial_cap.max(64);
        let k = (0..num_layers).map(|_| vec![0.0f32; cap * kv_dim]).collect();
        let v = (0..num_layers).map(|_| vec![0.0f32; cap * kv_dim]).collect();
        Self {
            num_layers,
            kv_dim,
            cap,
            len: 0,
            k,
            v,
        }
    }

    fn ensure_capacity(&mut self, needed: usize) {
        if needed <= self.cap {
            return;
        }
        let new_cap = (self.cap * 2).max(needed);
        for l in 0..self.num_layers {
            self.k[l].resize(new_cap * self.kv_dim, 0.0);
            self.v[l].resize(new_cap * self.kv_dim, 0.0);
        }
        self.cap = new_cap;
    }

    #[inline]
    fn layer_mut(&mut self, layer: usize) -> (&mut [f32], &mut [f32]) {
        (&mut self.k[layer], &mut self.v[layer])
    }
}

#[derive(Default)]
pub(super) struct MiniCpmScratch {
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    scores: Vec<f32>,
}

impl MiniCpmScratch {
    fn ensure(&mut self, m: usize, h: usize, q_dim: usize, kv_dim: usize, inter: usize) {
        if self.norm.len() < m * h {
            self.norm.resize(m * h, 0.0);
        }
        if self.q.len() < m * q_dim {
            self.q.resize(m * q_dim, 0.0);
        }
        if self.k.len() < m * kv_dim {
            self.k.resize(m * kv_dim, 0.0);
        }
        if self.v.len() < m * kv_dim {
            self.v.resize(m * kv_dim, 0.0);
        }
        if self.attn_out.len() < m * q_dim {
            self.attn_out.resize(m * q_dim, 0.0);
        }
        if self.proj_out.len() < m * h {
            self.proj_out.resize(m * h, 0.0);
        }
        if self.gate.len() < m * inter {
            self.gate.resize(m * inter, 0.0);
        }
        if self.up.len() < m * inter {
            self.up.resize(m * inter, 0.0);
        }
        if self.act.len() < m * inter {
            self.act.resize(m * inter, 0.0);
        }
    }
}

