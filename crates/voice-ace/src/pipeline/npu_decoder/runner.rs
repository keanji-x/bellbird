//! Subgraph execution trait implemented by [`Flash`] and synthetic unit-test mocks.

use voice_contract::{CancelToken, TtsError};
use crate::{invalid, Flash};

/// Minimal subgraph execution interface implemented by [`Flash`] and synthetic unit-test mocks.
pub(crate) trait NpuVocoderRunner {
    fn run_multi(
        &self,
        id: &str,
        inputs: &[(&str, &[f32])],
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError>;

    /// Execute a multi-input subgraph into a caller-owned pre-sized output slice.
    /// Returns the number of floats written.
    fn run_multi_into(
        &self,
        id: &str,
        inputs: &[(&str, &[f32])],
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<usize, TtsError> {
        let produced = self.run_multi(id, inputs, cancel)?;
        if out.len() < produced.len() {
            return Err(invalid(format!(
                "NPU vocoder {id} output buffer len {} < produced {}",
                out.len(),
                produced.len()
            )));
        }
        out[..produced.len()].copy_from_slice(&produced);
        Ok(produced.len())
    }

    /// Returns `true` when outputs written by `run_multi` / `run_multi_into` are already
    /// guaranteed finite (e.g. checked by `CompiledSubgraph::run_guarded` via ARM64 NEON).
    fn outputs_preverified_finite(&self) -> bool {
        false
    }

    /// Optional per-stage `PerfHint` override hook (e.g., `Burst` for `ace-v6` micro-kernel tail
    /// and `Balanced` for `dec_pre`/`dec_front`).
    fn set_perf_hint(&self, _hint: voice_runtime::PerfHint) {}
}

impl NpuVocoderRunner for Flash {
    fn run_multi(
        &self,
        id: &str,
        inputs: &[(&str, &[f32])],
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        Flash::run_multi(self, id, inputs, cancel)
    }

    fn run_multi_into(
        &self,
        id: &str,
        inputs: &[(&str, &[f32])],
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<usize, TtsError> {
        Flash::run_multi_into(self, id, inputs, out, cancel)
    }

    fn outputs_preverified_finite(&self) -> bool {
        true
    }

    fn set_perf_hint(&self, hint: voice_runtime::PerfHint) {
        Flash::set_perf_hint(self, hint);
    }
}
