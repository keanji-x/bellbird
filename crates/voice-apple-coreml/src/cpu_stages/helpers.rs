//! Pure Rust CPU implementations of the 4 small linear ACE helper subgraphs:
//! - `write`: `y = (x @ W_projection^T) * scale`
//! - `front_cond`: varlen audio-only conditioning projection (`[f * 37, 128] -> [f, 2048]`)
//! - `front_step`: linear per-ODE-step delta (`[f + 2, 128] -> [1 + f, 2048]`)
//! - `tail`: DiT exit projection (`[dit_seq, 2048] (+ optional valid_mask) -> [f, 128]`)
//!
//! Strictly matches `tools/ace-flash/npu/{lm_graphs.py,condition.py}` in 100% safe Rust.

use std::sync::Arc;

use voice_ace::config::{DIT_HIDDEN_DIM, LATENT_DIM, LM_WIDTH, MUSIC_EMB_DIM};
use voice_contract::TtsError;
use voice_hal::ops::rmsnorm_batch_plus_one_f64acc;
use voice_hal::plugin_abi::{
    AccelInfo, AccelRunParams, TensorIn, TensorOut, VOICE_ACCEL_ABI_VERSION,
};
use voice_runtime::{AccelBackendHealth, CompiledSubgraph};

use crate::cpu_stages::weights::{
    check_all_finite, CpuStagesStore, FRONT_AUDIO_IN_DIM, FRONT_TIME_DIM,
};

const VARLEN_AUDIO_ROW_MULT: usize = 37;
const RMSNORM_EPS: f64 = 1e-6;

pub(crate) fn cpu_subgraph_info() -> AccelInfo {
    AccelInfo {
        abi_version: VOICE_ACCEL_ABI_VERSION,
        max_batch: 1,
        flags: 0,
        backend_id: "coreml".to_string(),
        target_tag: "coreml:ane".to_string(),
        backend_name: "AppleCPU".to_string(),
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn validate_2d_exact(
    label: &str,
    rank: u32,
    dims: [u32; 4],
    data_len: usize,
) -> Result<(usize, usize), String> {
    if rank != 2 {
        return Err(format!("{label}: expected rank 2, got {rank}"));
    }
    let (r, c) = (dims[0] as usize, dims[1] as usize);
    if r == 0 || c == 0 {
        return Err(format!("{label}: zero dimension ({r}x{c})"));
    }
    let total = r
        .checked_mul(c)
        .ok_or_else(|| format!("{label}: dimension overflow ({r}x{c})"))?;
    if total != data_len {
        return Err(format!(
            "{label}: data len {data_len} != expected {r}x{c} ({total})"
        ));
    }
    Ok((r, c))
}

fn find_input<'a>(inputs: &'a [TensorIn<'a>], name: &str) -> Result<&'a TensorIn<'a>, String> {
    inputs
        .iter()
        .find(|t| t.name.to_str().ok() == Some(name))
        .ok_or_else(|| format!("missing input tensor `{name}`"))
}

/// CPU implementation of `write`: `y[n, 2048] = (x[n, 2048] @ W^T) * scale`.
pub struct WriteSubgraph {
    store: Arc<CpuStagesStore>,
    health: Arc<AccelBackendHealth>,
    info: AccelInfo,
    scale: Vec<f32>,
}

impl WriteSubgraph {
    pub fn new(store: Arc<CpuStagesStore>, health: Arc<AccelBackendHealth>) -> Result<Self, TtsError> {
        let (entry, _) = store
            .container()
            .tensor_bytes("cpu.write.scale")
            .ok_or_else(|| TtsError::InvalidModel("missing `cpu.write.scale`".into()))?;
        let scale_len = usize::try_from(entry.shape[0])
            .map_err(|_| TtsError::InvalidModel("invalid `cpu.write.scale` shape".into()))?;
        let scale = store.load_f32_vec("cpu.write.scale", scale_len)?;
        if scale.len() != 1 && scale.len() != LM_WIDTH {
            return Err(TtsError::InvalidModel(format!(
                "`cpu.write.scale` must have len 1 or {LM_WIDTH}, got {}",
                scale.len()
            )));
        }
        Ok(Self {
            store,
            health,
            info: cpu_subgraph_info(),
            scale,
        })
    }
}

impl CompiledSubgraph for WriteSubgraph {
    fn subgraph_id(&self) -> &str {
        "write"
    }

    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn info(&self) -> &AccelInfo {
        &self.info
    }

    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }

    fn run_raw(
        &self,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        _params: &AccelRunParams,
    ) -> Result<(), String> {
        if inputs.len() != 1 || outputs.len() != 1 {
            return Err("write: expected 1 input and 1 output".into());
        }
        let inp = &inputs[0];
        let out = &mut outputs[0];
        let (n, c_in) = validate_2d_exact("write.x", inp.rank, inp.dims, inp.data.len())?;
        let (n_out, c_out) = validate_2d_exact("write.y", out.rank, out.dims, out.data.len())?;
        if c_in != LM_WIDTH || c_out != LM_WIDTH || n != n_out {
            return Err(format!(
                "write: shape mismatch (x=[{n},{c_in}], y=[{n_out},{c_out}], expected [n,{LM_WIDTH}])"
            ));
        }
        check_all_finite("write.x", inp.data)?;

        self.store
            .linear_forward("cpu.write.projection", LM_WIDTH, LM_WIDTH, n, inp.data, out.data)?;

        if self.scale.len() == 1 {
            let s = self.scale[0];
            for v in out.data.iter_mut() {
                *v *= s;
            }
        } else {
            for row in out.data.as_chunks_mut::<LM_WIDTH>().0 {
                for (v, &s) in row.iter_mut().zip(self.scale.iter()) {
                    *v *= s;
                }
            }
        }
        Ok(())
    }
}

/// CPU implementation of varlen `front_cond`: `[f * 37, 128] -> [f, 2048]`.
pub struct FrontCondSubgraph {
    store: Arc<CpuStagesStore>,
    health: Arc<AccelBackendHealth>,
    info: AccelInfo,
    target_proj_bias: Vec<f32>,
}

impl FrontCondSubgraph {
    pub fn new(store: Arc<CpuStagesStore>, health: Arc<AccelBackendHealth>) -> Result<Self, TtsError> {
        let target_proj_bias = store
            .load_optional_f32_vec("cpu.front.target_proj.bias", DIT_HIDDEN_DIM)?
            .unwrap_or_else(|| vec![0.0; DIT_HIDDEN_DIM]);
        Ok(Self {
            store,
            health,
            info: cpu_subgraph_info(),
            target_proj_bias,
        })
    }
}

impl CompiledSubgraph for FrontCondSubgraph {
    fn subgraph_id(&self) -> &str {
        "front_cond"
    }

    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn info(&self) -> &AccelInfo {
        &self.info
    }

    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }

    fn run_raw(
        &self,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        _params: &AccelRunParams,
    ) -> Result<(), String> {
        if inputs.len() != 1 || outputs.len() != 1 {
            return Err("front_cond: expected 1 input and 1 output".into());
        }
        let inp = &inputs[0];
        let out = &mut outputs[0];
        let (rows, c_in) = validate_2d_exact("front_cond.x", inp.rank, inp.dims, inp.data.len())?;
        let (f_out, c_out) = validate_2d_exact("front_cond.y", out.rank, out.dims, out.data.len())?;
        if c_in != LATENT_DIM || !rows.is_multiple_of(VARLEN_AUDIO_ROW_MULT) {
            return Err(format!(
                "front_cond: expected x [f*{VARLEN_AUDIO_ROW_MULT}, {LATENT_DIM}], got [{rows}, {c_in}]"
            ));
        }
        let f = rows / VARLEN_AUDIO_ROW_MULT;
        if f == 0 || f != f_out || c_out != DIT_HIDDEN_DIM {
            return Err(format!(
                "front_cond: output mismatch (expected [{f}, {DIT_HIDDEN_DIM}], got [{f_out}, {c_out}])"
            ));
        }
        check_all_finite("front_cond.x", inp.data)?;

        let src_len = f * LATENT_DIM;
        let emb_len = f * DIT_HIDDEN_DIM;
        let mus_len = f * MUSIC_EMB_DIM;
        let mask_off = src_len;
        let mark_off = mask_off + emb_len;
        let mus_off = mark_off + emb_len;

        let src = &inp.data[..src_len];
        let mask = &inp.data[mask_off..mark_off];
        let mark = &inp.data[mark_off..mus_off];
        let music = &inp.data[mus_off..mus_off + mus_len];

        let mut src_proj = vec![0.0f32; emb_len];
        self.store.linear_forward(
            "cpu.front.src_proj",
            DIT_HIDDEN_DIM,
            LATENT_DIM,
            f,
            src,
            &mut src_proj,
        )?;

        let mut audio = vec![0.0f32; f * FRONT_AUDIO_IN_DIM];
        for r in 0..f {
            let dst_row = &mut audio[r * FRONT_AUDIO_IN_DIM..(r + 1) * FRONT_AUDIO_IN_DIM];
            dst_row[..DIT_HIDDEN_DIM].copy_from_slice(&self.target_proj_bias);
            dst_row[DIT_HIDDEN_DIM..DIT_HIDDEN_DIM * 2]
                .copy_from_slice(&src_proj[r * DIT_HIDDEN_DIM..(r + 1) * DIT_HIDDEN_DIM]);
            dst_row[DIT_HIDDEN_DIM * 2..DIT_HIDDEN_DIM * 3]
                .copy_from_slice(&mask[r * DIT_HIDDEN_DIM..(r + 1) * DIT_HIDDEN_DIM]);
            dst_row[DIT_HIDDEN_DIM * 3..FRONT_AUDIO_IN_DIM]
                .copy_from_slice(&mark[r * DIT_HIDDEN_DIM..(r + 1) * DIT_HIDDEN_DIM]);
        }

        self.store.linear_forward(
            "cpu.front.proj_in",
            DIT_HIDDEN_DIM,
            FRONT_AUDIO_IN_DIM,
            f,
            &audio,
            out.data,
        )?;

        let mut music_proj = vec![0.0f32; emb_len];
        self.store.linear_forward(
            "cpu.front.music_proj",
            DIT_HIDDEN_DIM,
            MUSIC_EMB_DIM,
            f,
            music,
            &mut music_proj,
        )?;

        for (y, &m) in out.data.iter_mut().zip(music_proj.iter()) {
            *y += m;
        }
        Ok(())
    }
}

/// CPU implementation of `front_step`: `[f + 2, 128] -> [1 + f, 2048]`.
pub struct FrontStepSubgraph {
    store: Arc<CpuStagesStore>,
    health: Arc<AccelBackendHealth>,
    info: AccelInfo,
}

impl FrontStepSubgraph {
    pub fn new(store: Arc<CpuStagesStore>, health: Arc<AccelBackendHealth>) -> Result<Self, TtsError> {
        Ok(Self {
            store,
            health,
            info: cpu_subgraph_info(),
        })
    }
}

impl CompiledSubgraph for FrontStepSubgraph {
    fn subgraph_id(&self) -> &str {
        "front_step"
    }

    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn info(&self) -> &AccelInfo {
        &self.info
    }

    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }

    fn run_raw(
        &self,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        _params: &AccelRunParams,
    ) -> Result<(), String> {
        if inputs.len() != 1 || outputs.len() != 1 {
            return Err("front_step: expected 1 input and 1 output".into());
        }
        let inp = &inputs[0];
        let out = &mut outputs[0];
        let (rows, c_in) = validate_2d_exact("front_step.x", inp.rank, inp.dims, inp.data.len())?;
        let (rows_out, c_out) =
            validate_2d_exact("front_step.y", out.rank, out.dims, out.data.len())?;
        if c_in != LATENT_DIM || rows < 3 {
            return Err(format!(
                "front_step: expected x [f+2, {LATENT_DIM}] with f>=1, got [{rows}, {c_in}]"
            ));
        }
        let f = rows - 2;
        if rows_out != 1 + f || c_out != DIT_HIDDEN_DIM {
            return Err(format!(
                "front_step: output mismatch (expected [{}, {DIT_HIDDEN_DIM}], got [{rows_out}, {c_out}])",
                1 + f
            ));
        }
        check_all_finite("front_step.x", inp.data)?;

        let x_len = f * LATENT_DIM;
        let x_in = &inp.data[..x_len];
        let time_in = &inp.data[x_len..x_len + FRONT_TIME_DIM];

        let mut t_hidden = vec![0.0f32; DIT_HIDDEN_DIM];
        self.store.linear_forward(
            "cpu.front.t_embed.mlp.0",
            DIT_HIDDEN_DIM,
            FRONT_TIME_DIM,
            1,
            time_in,
            &mut t_hidden,
        )?;
        for v in &mut t_hidden {
            *v = silu_f32(*v);
        }
        let (t_row, dx_out) = out.data.split_at_mut(DIT_HIDDEN_DIM);
        self.store.linear_forward(
            "cpu.front.t_embed.mlp.2",
            DIT_HIDDEN_DIM,
            DIT_HIDDEN_DIM,
            1,
            &t_hidden,
            t_row,
        )?;
        if self
            .store
            .container()
            .tensor_bytes("cpu.front.step_target_proj.bias")
            .is_some()
        {
            return Err("front_step: unexpected `cpu.front.step_target_proj.bias`".into());
        }
        self.store.linear_forward(
            "cpu.front.step_target_proj",
            DIT_HIDDEN_DIM,
            LATENT_DIM,
            f,
            x_in,
            dx_out,
        )?;
        Ok(())
    }
}

/// CPU implementation of `tail`: `[dit_seq, 2048] (+ optional valid_mask) -> [f, 128]`.
pub struct TailSubgraph {
    store: Arc<CpuStagesStore>,
    health: Arc<AccelBackendHealth>,
    info: AccelInfo,
    final_norm_weight: Vec<f32>,
}

impl TailSubgraph {
    pub fn new(store: Arc<CpuStagesStore>, health: Arc<AccelBackendHealth>) -> Result<Self, TtsError> {
        let final_norm_weight =
            store.load_f32_vec("cpu.tail.final_norm.weight", DIT_HIDDEN_DIM)?;
        Ok(Self {
            store,
            health,
            info: cpu_subgraph_info(),
            final_norm_weight,
        })
    }
}

impl CompiledSubgraph for TailSubgraph {
    fn subgraph_id(&self) -> &str {
        "tail"
    }

    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn info(&self) -> &AccelInfo {
        &self.info
    }

    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }

    fn run_raw(
        &self,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        _params: &AccelRunParams,
    ) -> Result<(), String> {
        if outputs.len() != 1 {
            return Err("tail: expected 1 output".into());
        }
        let x_in = find_input(inputs, "x")?;
        // Varlen `tail` MUST receive `valid_mask` (condition.py:258 / ANE Masked4D parity).
        let vm = find_input(inputs, "valid_mask")?;
        if inputs.len() != 2 {
            return Err(
                "tail: expected exactly 2 inputs (`x` and `valid_mask`) in varlen mode".into(),
            );
        }
        let out = &mut outputs[0];
        let (dit_seq, c_in) = validate_2d_exact("tail.x", x_in.rank, x_in.dims, x_in.data.len())?;
        let (f, c_out) = validate_2d_exact("tail.y", out.rank, out.dims, out.data.len())?;
        if c_in != DIT_HIDDEN_DIM || c_out != LATENT_DIM || f == 0 || f > dit_seq {
            return Err(format!(
                "tail: shape mismatch (x=[{dit_seq},{c_in}], y=[{f},{c_out}], require dit_seq >= frames > 0)"
            ));
        }
        check_all_finite("tail.x", x_in.data)?;
        let valid_shape = match vm.rank {
            1 => vm.dims[0] as usize == dit_seq,
            2 => vm.dims[0] as usize == dit_seq && vm.dims[1] == 1,
            _ => false,
        };
        if !valid_shape || vm.data.len() != dit_seq {
            return Err(format!(
                "tail.valid_mask: expected [{dit_seq}] or [{dit_seq}, 1], got rank={} dims={:?} len={}",
                vm.rank, vm.dims, vm.data.len()
            ));
        }
        check_all_finite("tail.valid_mask", vm.data)?;

        let prefix = dit_seq - f;
        let tail_src = &x_in.data[prefix * DIT_HIDDEN_DIM..dit_seq * DIT_HIDDEN_DIM];

        let mut normed = vec![0.0f32; f * DIT_HIDDEN_DIM];
        rmsnorm_batch_plus_one_f64acc(tail_src, &self.final_norm_weight, RMSNORM_EPS, &mut normed);

        let mut proj = vec![0.0f32; f * DIT_HIDDEN_DIM];
        self.store.linear_forward(
            "cpu.tail.proj_out",
            DIT_HIDDEN_DIM,
            DIT_HIDDEN_DIM,
            f,
            &normed,
            &mut proj,
        )?;
        self.store.linear_forward(
            "cpu.tail.flow_head",
            LATENT_DIM,
            DIT_HIDDEN_DIM,
            f,
            &proj,
            out.data,
        )?;

        let vm_tail = &vm.data[prefix..dit_seq];
        for (row, &m) in out
            .data
            .as_chunks_mut::<LATENT_DIM>()
            .0
            .iter_mut()
            .zip(vm_tail.iter())
        {
            for v in row {
                *v *= m;
            }
        }
        Ok(())
    }
}
