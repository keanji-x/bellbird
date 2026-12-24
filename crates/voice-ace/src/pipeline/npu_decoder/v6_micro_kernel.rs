//! `ace-v6` 3-subgraph micro-kernel (`lo` / `mid` / `hi` + Snake table) tail strategy.

use voice_contract::{CancelToken, TtsError};
use crate::invalid;
use super::{runner::NpuVocoderRunner, NpuAceDecoder};

const STACK_IN_CAP: usize = 32;

impl NpuAceDecoder {
    /// Run one stereo side through the `ace-v6` 3-subgraph micro-kernel tail and assemble
    /// each frequency strip into `spec_buf`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_v6_micro_kernel_tail_tile(
        &mut self,
        runner: &dyn NpuVocoderRunner,
        side: usize,
        local_t_lo: usize,
        valid_t: usize,
        src_plane: usize,
        chunk_plane: usize,
        freq_bins: usize,
        strip_out_w: usize,
        expected_tail_out: usize,
        preverified: bool,
        cancel: &CancelToken,
        mut perf: Option<&mut crate::perf::NpuDecPushPerf>,
        spec_buf: &mut [f32],
    ) -> Result<(), TtsError> {
        let Some(ref mk) = self.meta.tail.micro_kernel else {
            return Err(invalid("NPU vocoder ace-v6 micro_kernel metadata missing"));
        };
        let mut stack_inputs: [(&str, &[f32]); STACK_IN_CAP] = [("", &[]); STACK_IN_CAP];
        let mut heap_inputs: Vec<(&str, &[f32])> = Vec::new();
        let num_strips = self.meta.tail.strips.len();
        let snake_cols = mk.snake_table_shape[2];
        let snake_table = self.mid_snake_table.as_slice();
        let need_heap = 1 + mk.snake_inputs.len() > STACK_IN_CAP;
        if need_heap {
            heap_inputs.reserve(1 + mk.snake_inputs.len());
        }
        for k in 0..num_strips {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let strip = &self.meta.tail.strips[k];
            let x_pair = (mk.x_input.as_str(), self.strip_bufs[k].as_slice());
            let (sg_id, inputs_slice): (&str, &[(&str, &[f32])]) = if k == 0 {
                stack_inputs[0] = x_pair;
                (mk.lo_subgraph.as_str(), &stack_inputs[..1])
            } else if k == num_strips - 1 {
                stack_inputs[0] = x_pair;
                (mk.hi_subgraph.as_str(), &stack_inputs[..1])
            } else {
                let r_idx = k - 1;
                let slice = if !need_heap {
                    stack_inputs[0] = x_pair;
                    for (i, si) in mk.snake_inputs.iter().enumerate() {
                        let base = (r_idx * 2 + si.row) * snake_cols + si.offset;
                        stack_inputs[1 + i] = (
                            si.name.as_str(),
                            &snake_table[base..base + si.len],
                        );
                    }
                    &stack_inputs[..1 + mk.snake_inputs.len()]
                } else {
                    heap_inputs.clear();
                    heap_inputs.push(x_pair);
                    for si in &mk.snake_inputs {
                        let base = (r_idx * 2 + si.row) * snake_cols + si.offset;
                        heap_inputs.push((
                            si.name.as_str(),
                            &snake_table[base..base + si.len],
                        ));
                    }
                    heap_inputs.as_slice()
                };
                (mk.mid_subgraph.as_str(), slice)
            };
            let t_npu = perf.as_ref().map(|_| std::time::Instant::now());
            let written = runner.run_multi_into(
                sg_id,
                inputs_slice,
                &mut self.out_buf[..expected_tail_out],
                cancel,
            )?;
            if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_npu) {
                p.tail_n += 1;
                p.tail_npu_us += crate::perf::elapsed_us(t0);
            }
            let side_spec = &self.out_buf[..written];
            let t_ver = perf.as_ref().map(|_| std::time::Instant::now());
            Self::verify_output(sg_id, side_spec, expected_tail_out, preverified)?;
            if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_ver) {
                p.tail_ver_us += crate::perf::elapsed_us(t0);
            }
            let t_dr = perf.as_ref().map(|_| std::time::Instant::now());
            for part in 0..2 {
                let src_part_off = part * src_plane;
                let dst_part_off = (side * 2 + part) * chunk_plane;
                for dt in 0..valid_t {
                    let s0 = src_part_off + (local_t_lo + dt) * strip_out_w;
                    let d0 = dst_part_off + dt * freq_bins + strip.out_lo;
                    spec_buf[d0..d0 + strip_out_w]
                        .copy_from_slice(&side_spec[s0..s0 + strip_out_w]);
                }
            }
            if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_dr) {
                p.tail_drain_us += crate::perf::elapsed_us(t0);
            }
        }
        Ok(())
    }
}
