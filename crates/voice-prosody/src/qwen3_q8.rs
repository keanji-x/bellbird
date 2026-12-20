//! Zero-repack `Q8_0_G32` Qwen3 System 1 backend.
//!
//! Engineering properties:
//! - Direct `mmap` reads via `voice_hal::ops::matmul_q8_g32_prequant` (ZERO `.repack` disk cache).
//! - Reusable `Q8LhsScratch` + working buffers (ZERO per-sentence heap allocations; shared LHS
//!   quantization across Q/K/V and Gate/Up projections).
//! - Dynamic Prefix KV stored in head-major BF16 (`~24.3 MiB` for 222 tokens, 1-instruction NEON
//!   unpack, half bandwidth & half `RssAnon` vs FP32).
//! - Per-projection dual cancellation checks (`stream_cancel` read-only + independent `task_cancel`)
//!   for rapid exit on `onStop()`, OFF toggle, or timeout without mutating the TTS stream token.
//! - Dedicated `ClusterThreadPool` excluding AR/VAE Perf cores when available, parking at `spin=0`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use voice_contract::{CancelToken, TtsError};
use voice_hal::ops::Q8LhsScratch;
use voice_hal::quant::{bf16_from_f32, CanonicalQ8G32View};
use voice_hal::{ClusterRole, ClusterThreadPool, DeviceProfile};
use voice_models::qtts_format::QttsContainer;
use voice_nn::attention::{axpy_128_bf16, axpy_128_f32, dot_128_bf16, dot_128_f32};
use voice_nn::{ComputeBackend, CpuBackend, EmbeddingTable, HeadMajorBf16Kv, RopeTable};

use crate::schema::{ProsodyBackboneDims, ProsodyLmProfile};

struct LayerNorms {
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    q_name: String,
    k_name: String,
    v_name: String,
    o_name: String,
    gate_name: String,
    up_name: String,
    down_name: String,
}

struct WorkBuffers {
    lhs_scratch: Q8LhsScratch,
    x: Vec<f32>,
    norm_buf: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    k_hm: Vec<f32>,
    v_hm: Vec<f32>,
    attn_out: Vec<f32>,
    o_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    act_buf: Vec<f32>,
    last_h: Vec<f32>,
}

impl WorkBuffers {
    fn new(dims: &ProsodyBackboneDims) -> Self {
        let max_k = dims.hidden_size.max(dims.intermediate_size).max(dims.num_attention_heads * dims.head_dim);
        Self {
            lhs_scratch: Q8LhsScratch::with_capacity(64, max_k, 32),
            x: Vec::new(),
            norm_buf: Vec::new(),
            q_buf: Vec::new(),
            k_buf: Vec::new(),
            v_buf: Vec::new(),
            k_hm: Vec::new(),
            v_hm: Vec::new(),
            attn_out: Vec::new(),
            o_buf: Vec::new(),
            gate_buf: Vec::new(),
            up_buf: Vec::new(),
            act_buf: Vec::new(),
            last_h: vec![0.0; dims.hidden_size],
        }
    }

    fn ensure_len(&mut self, t: usize, dims: &ProsodyBackboneDims) {
        let h = dims.hidden_size;
        let q_dim = dims.num_attention_heads * dims.head_dim;
        let kv_dim = dims.num_key_value_heads * dims.head_dim;
        let inter = dims.intermediate_size;
        let resize_zero = |v: &mut Vec<f32>, n: usize| {
            if v.len() < n {
                v.resize(n, 0.0);
            }
        };
        resize_zero(&mut self.x, t * h);
        resize_zero(&mut self.norm_buf, t * h);
        resize_zero(&mut self.q_buf, t * q_dim);
        resize_zero(&mut self.k_buf, t * kv_dim);
        resize_zero(&mut self.v_buf, t * kv_dim);
        resize_zero(&mut self.k_hm, t * kv_dim);
        resize_zero(&mut self.v_hm, t * kv_dim);
        resize_zero(&mut self.attn_out, t * q_dim);
        resize_zero(&mut self.o_buf, t * h);
        resize_zero(&mut self.gate_buf, t * inter);
        resize_zero(&mut self.up_buf, t * inter);
        resize_zero(&mut self.act_buf, t * inter);
    }
}

/// Pluggable neural prosody classifier backend.
pub trait ProsodyBackend: Send + Sync {
    /// Run single-step prefill over `input_ids` appended to the cached static system prefix,
    /// returning softmax probabilities over `labels` (or `Ok(None)` if cancelled).
    fn classify_ids(
        &self,
        input_ids: &[u32],
        stream_cancel: &CancelToken,
        task_cancel: &AtomicBool,
    ) -> Result<Option<Vec<f32>>, TtsError>;
}

pub struct Qwen3Q8Backend {
    container: Arc<QttsContainer>,
    dims: ProsodyBackboneDims,
    label_head: Vec<f32>, // [num_labels * H]
    final_norm: Vec<f32>,
    layers: Vec<LayerNorms>,
    rope: RopeTable,
    prefix_kv: HeadMajorBf16Kv,
    pool: ClusterThreadPool,
    work: Mutex<WorkBuffers>,
}

fn check_finite(name: &str, v: &[f32]) -> Result<(), TtsError> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(TtsError::InvalidModel(format!(
            "non-finite weight in tensor {name}"
        )))
    }
}

fn check_q8_scales_finite(name: &str, view: &CanonicalQ8G32View<'_>) -> Result<(), TtsError> {
    // BF16 NaN/Inf has all 8 exponent bits set: (bits & 0x7F80) == 0x7F80.
    if view
        .scales_bf16
        .iter()
        .all(|&bits| (bits & 0x7F80) != 0x7F80)
    {
        Ok(())
    } else {
        Err(TtsError::InvalidModel(format!(
            "non-finite BF16 scale in Q8_0_G32 tensor {name}"
        )))
    }
}

/// Select Perf cluster cores excluding the first 2 slots typically pinned by VoxCPM2 AR + AudioVAE.
/// Falls back cleanly to available Perf cores if the device has fewer than 3 Perf cores.
fn build_prosody_pool(profile: &DeviceProfile) -> ClusterThreadPool {
    let perf = profile.cooperative_mask(true);
    let chosen: Vec<usize> = if perf.len() >= 3 {
        // Reserve perf[0..2] for VoxCPM2 AR + AudioVAE; use remaining Perf cores (1..=4 cores).
        perf[2..].iter().copied().take(4).collect()
    } else if !perf.is_empty() {
        perf.iter().copied().take(2).collect()
    } else {
        let non_little = profile.cooperative_mask(false);
        non_little.into_iter().take(2).collect()
    };
    let pool = if chosen.is_empty() {
        ClusterThreadPool::for_role(profile, ClusterRole::PerfSteady, Some(2))
    } else {
        ClusterThreadPool::with_cores(ClusterRole::PerfSteady, chosen)
    };
    pool.set_spin_iters(0);
    pool
}

impl Qwen3Q8Backend {
    pub(crate) fn load(
        container: Arc<QttsContainer>,
        profile: &ProsodyLmProfile,
        device: &DeviceProfile,
        cancel: &AtomicBool,
    ) -> Result<Self, TtsError> {
        // Defensively revalidate profile bounds & exact tensor descriptors before any allocation
        // or unsafe NEON kernel execution.
        let mut validated = profile.clone();
        validated.validate_and_sanitize()?;
        validated.validate_qwen3_q8_tensors(container.tensors())?;

        let dims = validated.dims.clone();
        let h = dims.hidden_size;
        let q_dim = dims.num_attention_heads * dims.head_dim;
        let kv_dim = dims.num_key_value_heads * dims.head_dim;
        let inter = dims.intermediate_size;

        // Validate embedding & label_head shapes and finiteness (length checked BEFORE allocation)
        let embed = container.tensor_q8_view("model.embed_tokens.weight")?;
        if embed.n != dims.vocab_size || embed.k != h || embed.group_size != 32 {
            return Err(TtsError::InvalidModel(format!(
                "embed_tokens shape mismatch: got [{}, {}] g{}, expected [{}, {}] g32",
                embed.n, embed.k, embed.group_size, dims.vocab_size, h
            )));
        }
        check_q8_scales_finite("model.embed_tokens.weight", &embed)?;

        let label_head = container
            .tensor_f32_vec_checked("sys1.label_head.weight", validated.labels.len() * h)?;
        check_finite("sys1.label_head.weight", &label_head)?;

        let final_norm = container.tensor_f32_vec_checked("model.norm.weight", h)?;
        check_finite("model.norm.weight", &final_norm)?;

        let mut layers = Vec::with_capacity(dims.num_hidden_layers);
        for l in 0..dims.num_hidden_layers {
            if cancel.load(Ordering::Acquire) {
                return Err(TtsError::Cancelled);
            }
            let p = format!("model.layers.{l}");
            let in_norm =
                container.tensor_f32_vec_checked(&format!("{p}.input_layernorm.weight"), h)?;
            let post_norm = container
                .tensor_f32_vec_checked(&format!("{p}.post_attention_layernorm.weight"), h)?;
            let q_norm = container
                .tensor_f32_vec_checked(&format!("{p}.self_attn.q_norm.weight"), dims.head_dim)?;
            let k_norm = container
                .tensor_f32_vec_checked(&format!("{p}.self_attn.k_norm.weight"), dims.head_dim)?;
            check_finite("in_norm", &in_norm)?;
            check_finite("post_norm", &post_norm)?;
            check_finite("q_norm", &q_norm)?;
            check_finite("k_norm", &k_norm)?;

            let q_name = format!("{p}.self_attn.q_proj.weight");
            let k_name = format!("{p}.self_attn.k_proj.weight");
            let v_name = format!("{p}.self_attn.v_proj.weight");
            let o_name = format!("{p}.self_attn.o_proj.weight");
            let gate_name = format!("{p}.mlp.gate_proj.weight");
            let up_name = format!("{p}.mlp.up_proj.weight");
            let down_name = format!("{p}.mlp.down_proj.weight");

            let check_q8 = |name: &str, exp_n: usize, exp_k: usize| -> Result<(), TtsError> {
                let v = container.tensor_q8_view(name)?;
                if v.n != exp_n || v.k != exp_k || v.group_size != 32 {
                    return Err(TtsError::InvalidModel(format!(
                        "{name} shape mismatch: got [{}, {}] g{}, expected [{exp_n}, {exp_k}] g32",
                        v.n, v.k, v.group_size
                    )));
                }
                check_q8_scales_finite(name, &v)
            };
            check_q8(&q_name, q_dim, h)?;
            check_q8(&k_name, kv_dim, h)?;
            check_q8(&v_name, kv_dim, h)?;
            check_q8(&o_name, h, q_dim)?;
            check_q8(&gate_name, inter, h)?;
            check_q8(&up_name, inter, h)?;
            check_q8(&down_name, h, inter)?;

            layers.push(LayerNorms {
                in_norm,
                post_norm,
                q_norm,
                k_norm,
                q_name,
                k_name,
                v_name,
                o_name,
                gate_name,
                up_name,
                down_name,
            });
        }

        let rope = RopeTable::new(dims.head_dim, dims.max_seq, dims.rope_theta);
        let pool = build_prosody_pool(device);
        let mut work = WorkBuffers::new(&dims);

        // Build dynamic BF16 Prefix KV once for the static system prompt (cancellable!)
        let dummy_stream_cancel = CancelToken::new();
        let backend = CpuBackend::pool_only(&pool);
        let (_, prefix_opt) = forward_inner(
            &container,
            &dims,
            &label_head,
            &final_norm,
            &layers,
            &rope,
            &backend,
            &mut work,
            &validated.chat_template.prefix_ids,
            None,
            true,
            &dummy_stream_cancel,
            cancel,
        )?;
        let Some(prefix_kv) = prefix_opt else {
            return Err(TtsError::Cancelled);
        };

        Ok(Self {
            container,
            dims,
            label_head,
            final_norm,
            layers,
            rope,
            prefix_kv,
            pool,
            work: Mutex::new(work),
        })
    }
}

impl ProsodyBackend for Qwen3Q8Backend {
    fn classify_ids(
        &self,
        input_ids: &[u32],
        stream_cancel: &CancelToken,
        task_cancel: &AtomicBool,
    ) -> Result<Option<Vec<f32>>, TtsError> {
        if input_ids.is_empty() {
            return Err(TtsError::InvalidArgument("empty prosody input_ids".into()));
        }
        if self.prefix_kv.len() + input_ids.len() > self.dims.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "prosody sequence length {} exceeds max_seq {}",
                self.prefix_kv.len() + input_ids.len(),
                self.dims.max_seq
            )));
        }
        let mut work = self.work.lock().unwrap_or_else(|e| e.into_inner());
        let backend = CpuBackend::pool_only(&self.pool);
        let (probs_opt, _) = forward_inner(
            &self.container,
            &self.dims,
            &self.label_head,
            &self.final_norm,
            &self.layers,
            &self.rope,
            &backend,
            &mut work,
            input_ids,
            Some(&self.prefix_kv),
            false,
            stream_cancel,
            task_cancel,
        )?;
        Ok(probs_opt)
    }
}

#[inline(always)]
fn is_cancelled(stream_cancel: &CancelToken, task_cancel: &AtomicBool) -> bool {
    stream_cancel.is_cancelled() || task_cancel.load(Ordering::Acquire)
}

#[allow(clippy::too_many_arguments)]
fn forward_inner(
    container: &QttsContainer,
    dims: &ProsodyBackboneDims,
    label_head: &[f32],
    final_norm: &[f32],
    layers: &[LayerNorms],
    rope: &RopeTable,
    backend: &CpuBackend<'_>,
    work: &mut WorkBuffers,
    ids: &[u32],
    prefix: Option<&HeadMajorBf16Kv>,
    capture_kv: bool,
    stream_cancel: &CancelToken,
    task_cancel: &AtomicBool,
) -> Result<(Option<Vec<f32>>, Option<HeadMajorBf16Kv>), TtsError> {
    if is_cancelled(stream_cancel, task_cancel) {
        return Ok((None, None));
    }

    let t = ids.len();
    let p_len = prefix.map_or(0, |p| p.len());
    let total_len = p_len + t;
    let h = dims.hidden_size;
    let heads = dims.num_attention_heads;
    let kv_heads = dims.num_key_value_heads;
    let hd = dims.head_dim;
    assert_eq!(hd, 128, "Qwen3Q8Backend requires head_dim == 128");
    let q_dim = heads * hd;
    let kv_dim = kv_heads * hd;
    let inter = dims.intermediate_size;
    let n_rep = heads / kv_heads;
    let eps = dims.rms_norm_eps;
    let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
    let pool = backend.pool();

    work.ensure_len(t, dims);

    let embed = EmbeddingTable::from_q8(container.tensor_q8_view("model.embed_tokens.weight")?);
    for (i, &id) in ids.iter().enumerate() {
        embed.lookup(id as usize, &mut work.x[i * h..(i + 1) * h])?;
    }

    let mut out_k = if capture_kv { Vec::with_capacity(layers.len()) } else { Vec::new() };
    let mut out_v = if capture_kv { Vec::with_capacity(layers.len()) } else { Vec::new() };

    pool.pin_caller_slot();
    pool.set_spin_iters(6_000);
    struct SpinReset<'a>(&'a ClusterThreadPool);
    impl Drop for SpinReset<'_> {
        fn drop(&mut self) {
            self.0.set_spin_iters(0);
        }
    }
    let _spin_guard = SpinReset(pool);

    for (l_idx, ly) in layers.iter().enumerate() {
        if is_cancelled(stream_cancel, task_cancel) {
            return Ok((None, None));
        }

        backend.rmsnorm_batch(&work.x[..t * h], &ly.in_norm, h, eps, &mut work.norm_buf[..t * h]);

        // Quantize LHS ONCE for Q, K, and V projections!
        backend.quantize_lhs_q8_g32(t, h, 32, &work.norm_buf[..t * h], &mut work.lhs_scratch);
        backend.matmul_q8_g32_prequant(
            &work.lhs_scratch,
            container.tensor_q8_view(&ly.q_name)?,
            &mut work.q_buf[..t * q_dim],
        );
        if is_cancelled(stream_cancel, task_cancel) {
            return Ok((None, None));
        }
        backend.matmul_q8_g32_prequant(
            &work.lhs_scratch,
            container.tensor_q8_view(&ly.k_name)?,
            &mut work.k_buf[..t * kv_dim],
        );
        backend.matmul_q8_g32_prequant(
            &work.lhs_scratch,
            container.tensor_q8_view(&ly.v_name)?,
            &mut work.v_buf[..t * kv_dim],
        );

        if is_cancelled(stream_cancel, task_cancel) {
            return Ok((None, None));
        }

        // Parallel QK-Norm + RoPE + head-major transpose
        let q_ptr = work.q_buf.as_mut_ptr() as usize;
        let k_ptr = work.k_buf.as_mut_ptr() as usize;
        let v_ptr = work.v_buf.as_ptr() as usize;
        let khm_ptr = work.k_hm.as_mut_ptr() as usize;
        let vhm_ptr = work.v_hm.as_mut_ptr() as usize;
        pool.parallel_for(t, 4, |ti_s, ti_e| {
            let worker_backend = CpuBackend::pool_only(pool);
            for ti in ti_s..ti_e {
                let pos = p_len + ti;
                unsafe {
                    let q_row = std::slice::from_raw_parts_mut((q_ptr as *mut f32).add(ti * q_dim), q_dim);
                    for hh in 0..heads {
                        worker_backend.rmsnorm_inplace(
                            &mut q_row[hh * hd..(hh + 1) * hd],
                            &ly.q_norm,
                            eps,
                        );
                    }
                    rope.apply_inplace(q_row, heads, pos);

                    let k_row = std::slice::from_raw_parts_mut((k_ptr as *mut f32).add(ti * kv_dim), kv_dim);
                    for kvh in 0..kv_heads {
                        worker_backend.rmsnorm_inplace(
                            &mut k_row[kvh * hd..(kvh + 1) * hd],
                            &ly.k_norm,
                            eps,
                        );
                    }
                    rope.apply_inplace(k_row, kv_heads, pos);

                    let v_row = std::slice::from_raw_parts((v_ptr as *const f32).add(ti * kv_dim), kv_dim);
                    for kvh in 0..kv_heads {
                        let dst_off = (kvh * t + ti) * hd;
                        std::ptr::copy_nonoverlapping(
                            k_row.as_ptr().add(kvh * hd),
                            (khm_ptr as *mut f32).add(dst_off),
                            hd,
                        );
                        std::ptr::copy_nonoverlapping(
                            v_row.as_ptr().add(kvh * hd),
                            (vhm_ptr as *mut f32).add(dst_off),
                            hd,
                        );
                    }
                }
            }
        });

        if capture_kv {
            out_k.push(work.k_hm[..t * kv_dim].iter().map(|&v| bf16_from_f32(v)).collect());
            out_v.push(work.v_hm[..t * kv_dim].iter().map(|&v| bf16_from_f32(v)).collect());
        }

        // Parallel NEON Causal GQA attention across heads
        let q_ro = &work.q_buf[..t * q_dim];
        let khm_ro = &work.k_hm[..t * kv_dim];
        let vhm_ro = &work.v_hm[..t * kv_dim];
        let attn_ptr = work.attn_out.as_mut_ptr() as usize;

        pool.parallel_for(heads, 1, |h_s, h_e| {
            let mut scores = vec![0.0f32; total_len];
            for hh in h_s..h_e {
                if is_cancelled(stream_cancel, task_cancel) {
                    return;
                }
                let kvh = hh / n_rep;
                let (pk_h, pv_h) = match prefix {
                    Some(p) => {
                        let (k, v) = p.layer_head(l_idx, kvh);
                        (Some(k), Some(v))
                    }
                    None => (None, None),
                };
                let lk_h = &khm_ro[kvh * t * hd..(kvh + 1) * t * hd];
                let lv_h = &vhm_ro[kvh * t * hd..(kvh + 1) * t * hd];

                for ti in 0..t {
                    if is_cancelled(stream_cancel, task_cancel) {
                        return;
                    }
                    let qh: &[f32; 128] = q_ro[ti * q_dim + hh * hd..ti * q_dim + (hh + 1) * hd]
                        .try_into()
                        .unwrap();
                    let mut max_s = f32::NEG_INFINITY;
                    if let Some(pkh) = pk_h {
                        for s in 0..p_len {
                            let pk_vec: &[u16; 128] = pkh[s * hd..(s + 1) * hd].try_into().unwrap();
                            let sc = dot_128_bf16(qh, pk_vec) * inv_sqrt_d;
                            scores[s] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                    }
                    for li in 0..=ti {
                        let lk_vec: &[f32; 128] = lk_h[li * hd..(li + 1) * hd].try_into().unwrap();
                        let sc = dot_128_f32(qh, lk_vec) * inv_sqrt_d;
                        scores[p_len + li] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let valid_len = p_len + ti + 1;
                    let mut sum_e = 0.0f32;
                    for sc in &mut scores[..valid_len] {
                        let e = (*sc - max_s).exp();
                        *sc = e;
                        sum_e += e;
                    }
                    let inv_e = if sum_e.is_finite() && sum_e > 0.0 {
                        1.0 / sum_e
                    } else {
                        0.0
                    };
                    let oh: &mut [f32; 128] = unsafe {
                        std::slice::from_raw_parts_mut(
                            (attn_ptr as *mut f32).add(ti * q_dim + hh * hd),
                            128,
                        )
                    }
                    .try_into()
                    .unwrap();
                    oh.fill(0.0);
                    if let Some(pvh) = pv_h {
                        for s in 0..p_len {
                            let pv_vec: &[u16; 128] = pvh[s * hd..(s + 1) * hd].try_into().unwrap();
                            axpy_128_bf16(oh, scores[s] * inv_e, pv_vec);
                        }
                    }
                    for li in 0..=ti {
                        let lv_vec: &[f32; 128] = lv_h[li * hd..(li + 1) * hd].try_into().unwrap();
                        axpy_128_f32(oh, scores[p_len + li] * inv_e, lv_vec);
                    }
                }
            }
        });

        if is_cancelled(stream_cancel, task_cancel) {
            return Ok((None, None));
        }

        backend.quantize_lhs_q8_g32(t, q_dim, 32, &work.attn_out[..t * q_dim], &mut work.lhs_scratch);
        backend.matmul_q8_g32_prequant(
            &work.lhs_scratch,
            container.tensor_q8_view(&ly.o_name)?,
            &mut work.o_buf[..t * h],
        );
        for i in 0..t * h {
            work.x[i] += work.o_buf[i];
        }

        if is_cancelled(stream_cancel, task_cancel) {
            return Ok((None, None));
        }

        backend.rmsnorm_batch(&work.x[..t * h], &ly.post_norm, h, eps, &mut work.norm_buf[..t * h]);

        // Quantize LHS ONCE for Gate and Up projections!
        backend.quantize_lhs_q8_g32(t, h, 32, &work.norm_buf[..t * h], &mut work.lhs_scratch);
        backend.matmul_q8_g32_prequant(
            &work.lhs_scratch,
            container.tensor_q8_view(&ly.gate_name)?,
            &mut work.gate_buf[..t * inter],
        );
        if is_cancelled(stream_cancel, task_cancel) {
            return Ok((None, None));
        }
        backend.matmul_q8_g32_prequant(
            &work.lhs_scratch,
            container.tensor_q8_view(&ly.up_name)?,
            &mut work.up_buf[..t * inter],
        );
        backend.silu_mul(
            &work.gate_buf[..t * inter],
            &work.up_buf[..t * inter],
            &mut work.act_buf[..t * inter],
        );

        if is_cancelled(stream_cancel, task_cancel) {
            return Ok((None, None));
        }

        backend.quantize_lhs_q8_g32(t, inter, 32, &work.act_buf[..t * inter], &mut work.lhs_scratch);
        backend.matmul_q8_g32_prequant(
            &work.lhs_scratch,
            container.tensor_q8_view(&ly.down_name)?,
            &mut work.o_buf[..t * h],
        );
        for i in 0..t * h {
            work.x[i] += work.o_buf[i];
        }
    }

    if capture_kv {
        return Ok((
            None,
            Some(HeadMajorBf16Kv::from_layers(t, kv_heads, hd, out_k, out_v)?),
        ));
    }

    // Final norm on last token + restricted [K, H] label head dot product
    work.last_h.copy_from_slice(&work.x[(t - 1) * h..t * h]);
    backend.rmsnorm_inplace(&mut work.last_h, final_norm, eps);
    let n_lbl = label_head.len() / h;
    let mut logits = vec![0.0f32; n_lbl];
    for c in 0..n_lbl {
        let row = &label_head[c * h..(c + 1) * h];
        let mut dot = 0.0f32;
        for d in 0..h {
            dot += row[d] * work.last_h[d];
        }
        logits[c] = dot;
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_l.is_finite() || logits.iter().any(|x| !x.is_finite()) {
        return Err(TtsError::InvalidModel(
            "non-finite logits produced by prosody_lm forward".into(),
        ));
    }
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
    let sum_e: f32 = exps.iter().sum();
    if !sum_e.is_finite() || sum_e <= 0.0 {
        return Err(TtsError::InvalidModel(
            "invalid softmax denominator in prosody_lm forward".into(),
        ));
    }
    let probs: Vec<f32> = exps.into_iter().map(|e| e / sum_e).collect();
    Ok((Some(probs), None))
}
