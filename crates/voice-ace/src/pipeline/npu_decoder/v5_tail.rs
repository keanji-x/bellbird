//! Legacy `ace-v5` monolithic `dec_tail` execution strategy.
//!
//! Isolated in its own module so future `ace-v5` retirement is a single-file deletion.

use voice_contract::{CancelToken, TtsError};
use super::{runner::NpuVocoderRunner, NpuAceDecoder};

const STACK_IN_CAP: usize = 32;

impl NpuAceDecoder {
    /// Run one stereo side through the legacy `ace-v5` monolithic `dec_tail` subgraph and
    /// copy the valid STFT span into `spec_buf`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_v5_monolithic_tail_tile(
        &mut self,
        runner: &dyn NpuVocoderRunner,
        side: usize,
        local_t_lo: usize,
        src_plane: usize,
        chunk_plane: usize,
        freq_bins: usize,
        expected_tail_out: usize,
        preverified: bool,
        cancel: &CancelToken,
        mut perf: Option<&mut crate::perf::NpuDecPushPerf>,
        spec_buf: &mut [f32],
    ) -> Result<(), TtsError> {
        let mut stack_inputs: [(&str, &[f32]); STACK_IN_CAP] = [("", &[]); STACK_IN_CAP];
        let mut heap_inputs: Vec<(&str, &[f32])> = Vec::new();
        let n_strips = self.meta.tail.strips.len();
        let inputs_slice: &[(&str, &[f32])] = if n_strips <= STACK_IN_CAP {
            for (i, (s, buf)) in self.meta.tail.strips.iter().zip(&self.strip_bufs).enumerate() {
                stack_inputs[i] = (s.input.as_str(), buf.as_slice());
            }
            &stack_inputs[..n_strips]
        } else {
            heap_inputs.clear();
            for (s, buf) in self.meta.tail.strips.iter().zip(&self.strip_bufs) {
                heap_inputs.push((s.input.as_str(), buf.as_slice()));
            }
            heap_inputs.as_slice()
        };
        let t_npu = perf.as_ref().map(|_| std::time::Instant::now());
        let written = runner.run_multi_into(
            &self.meta.tail.subgraph,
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
        Self::verify_output(
            &self.meta.tail.subgraph,
            side_spec,
            expected_tail_out,
            preverified,
        )?;
        if let (Some(p), Some(t0)) = (perf.as_deref_mut(), t_ver) {
            p.tail_ver_us += crate::perf::elapsed_us(t0);
        }

        let t_dr = perf.as_ref().map(|_| std::time::Instant::now());
        for part in 0..2 {
            let src_off = part * src_plane + local_t_lo * freq_bins;
            let dst_off = (side * 2 + part) * chunk_plane;
            spec_buf[dst_off..dst_off + chunk_plane]
                .copy_from_slice(&side_spec[src_off..src_off + chunk_plane]);
        }
        if let (Some(p), Some(t0)) = (perf, t_dr) {
            p.tail_drain_us += crate::perf::elapsed_us(t0);
        }
        Ok(())
    }
}
