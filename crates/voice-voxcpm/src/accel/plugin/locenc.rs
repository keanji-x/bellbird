//! Accelerator plugin-backed `PatchEncoder` adapter for VoxCPM LocEnc.

use std::sync::Arc;

use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::{AccelInfo, AccelRunParams, AccelSubgraphHandle, TensorIn, TensorOut};
use voice_runtime::accel::{AccelBackendHealth, CompiledSubgraph, PluginCompiledSubgraph};
use voice_runtime::observation::{Op, Probe};

use super::super::{validate_patch_encode_io, PatchEncodeInput, PatchEncoder};

/// Accelerator plugin-backed `PatchEncoder` (`voice_accel_v3` C-ABI).
///
/// Invokes subgraph `"patch_feat"` (`[B, P, D]`) -> `"lm_embed"` (`[B, H_lm]`).
pub struct PluginPatchEncoder {
    subgraph: PluginCompiledSubgraph,
    model_fp: [u8; 16],
    max_batch: usize,
}

impl PluginPatchEncoder {
    pub fn from_subgraph(
        subgraph: PluginCompiledSubgraph,
        model_fp: [u8; 16],
        max_batch: usize,
    ) -> Self {
        Self {
            subgraph,
            model_fp,
            max_batch: max_batch.max(1),
        }
    }

    pub fn new(handle: AccelSubgraphHandle, model_fp: [u8; 16]) -> Self {
        let max_b = (handle.info().max_batch as usize).max(1);
        Self::with_max_batch_and_health(
            handle,
            model_fp,
            max_b,
            Arc::new(AccelBackendHealth::new()),
        )
    }

    pub fn with_max_batch(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
    ) -> Self {
        Self::with_max_batch_and_health(
            handle,
            model_fp,
            max_batch,
            Arc::new(AccelBackendHealth::new()),
        )
    }

    pub fn with_max_batch_and_health(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        let sg = PluginCompiledSubgraph::new("locenc", handle, health);
        Self::from_subgraph(sg, model_fp, max_batch)
    }

    pub fn info(&self) -> &AccelInfo {
        self.subgraph.info()
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model_fp
    }
}

impl PatchEncoder for PluginPatchEncoder {
    fn backend_name(&self) -> &str {
        self.subgraph.backend_name()
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn encode_patches(
        &self,
        input: &PatchEncodeInput<'_>,
        out_lm_embed: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let h_lm = validate_patch_encode_io(self.max_batch, input, out_lm_embed)?;

        let b_u32 = u32::try_from(input.batch_size)
            .map_err(|_| TtsError::InvalidArgument("batch_size exceeds u32".into()))?;
        let p_u32 = u32::try_from(input.patch_size)
            .map_err(|_| TtsError::InvalidArgument("patch_size exceeds u32".into()))?;
        let d_u32 = u32::try_from(input.feat_dim)
            .map_err(|_| TtsError::InvalidArgument("feat_dim exceeds u32".into()))?;
        let h_u32 = u32::try_from(h_lm)
            .map_err(|_| TtsError::InvalidArgument("h_lm exceeds u32".into()))?;

        let name_in = c"patch_feat";
        let name_out = c"lm_embed";

        let params = AccelRunParams::new(b_u32, input.perf_hint.to_abi());
        let inputs = [TensorIn::new(
            name_in,
            input.patch_feat,
            3,
            [b_u32, p_u32, d_u32, 0],
        )];
        self.subgraph.health().execute_guarded(
            "LocEnc",
            self.subgraph.backend_name(),
            cancel,
            || {
                out_lm_embed.fill(f32::NAN);
                let probe = Probe::start(Op::Enc);
                {
                    let mut outputs = [TensorOut::new(
                        name_out,
                        out_lm_embed,
                        2,
                        [b_u32, h_u32, 0, 0],
                    )];
                    self.subgraph
                        .run_raw(&inputs, &mut outputs, &params)
                        .inspect_err(|e| probe.failed_with_error(e))?;
                }
                Ok(probe.finish(out_lm_embed))
            },
        )
    }
}

