use super::*;
use voice_hal::ClusterThreadPool;
use voice_nn::istft::InverseStft;
use voice_runtime::{StreamingDecoder, WeightPackage};

const HOPS: usize = 160;
const BINS: usize = 3530;

pub(super) struct Wave {
    stages: Vec<Arc<dyn CompiledSubgraph>>,
    params: AccelRunParams,
    weight: Vec<f32>,
    bias: Vec<f32>,
    fft: InverseStft,
}

impl Wave {
    pub fn open(
        pkg: &WeightPackage,
        backend: &dyn AccelBackend,
        dir: &Path,
        hint: PerfHint,
    ) -> Result<Self, TtsError> {
        let stages = (0..6)
            .map(|i| {
                backend.open_subgraph(&format!("ming.wave{i}"), dir, pkg.model_fingerprint, hint)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            stages,
            params: AccelRunParams::new(1, hint.to_abi()),
            weight: pkg.tensor_f32_vec_checked("audio.decoder.fc1.weight", 896 * 64)?,
            bias: pkg.tensor_f32_vec_checked("audio.decoder.fc1.bias", 896)?,
            fft: InverseStft::new(3528, 882),
        })
    }
}

/// One independent acoustic fragment per decode. Keep the 24-frame context
/// between overlapping windows inside the fragment.
pub(super) struct Fragment(pub Arc<Wave>);
impl StreamingDecoder<[Latent]> for Fragment {
    fn backend(&self) -> &'static str {
        "accelerator"
    }
    fn reset(&mut self) {}
    fn decode(
        &mut self,
        input: &[Latent],
        _: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        let wave = &self.0;
        if input.is_empty() || input.len() > 640 {
            return Err(TtsError::InvalidArgument("Ming frame count".into()));
        }
        let mut features = vec![[0.; 896]; input.len()];
        for (v, row) in input.iter().zip(&mut features) {
            for ((y, w), b) in row
                .iter_mut()
                .zip(wave.weight.as_chunks::<64>().0)
                .zip(&wave.bias)
            {
                *y = w.iter().zip(v).fold(*b, |sum, (w, x)| sum + w * x);
            }
        }
        let mut done: usize = 0;
        let mut spec = Vec::with_capacity(input.len() * 4 * BINS);
        let mut x = vec![0.; HOPS * 896];
        let mut y = vec![0.; HOPS * BINS];
        while done < input.len() {
            let start = done.saturating_sub(24);
            for (j, row) in x.as_chunks_mut::<896>().0.iter_mut().enumerate() {
                let t = (start as f32 + (j as f32 + 0.5) * 0.25 - 0.5)
                    .clamp(0., (input.len() - 1) as f32);
                let left = t as usize;
                let right = (left + 1).min(input.len() - 1);
                let beta = t - left as f32;
                for (i, val) in row.iter_mut().enumerate() {
                    *val = (1. - beta) * features[left][i] + beta * features[right][i];
                }
            }
            for (i, stage) in wave.stages.iter().enumerate() {
                let width = if i == 5 { BINS } else { 896 };
                stage.run_guarded(
                    "ming.wave",
                    &[TensorIn::new(c"input", &x, 2, [160, 896, 0, 0])],
                    &mut [TensorOut::new(
                        c"output",
                        &mut y[..HOPS * width],
                        2,
                        [160, width as u32, 0, 0],
                    )],
                    &wave.params,
                    cancel,
                )?;
                if width == 896 {
                    x.copy_from_slice(&y[..HOPS * 896]);
                }
            }
            let end = (start + 40).min(input.len());
            spec.extend_from_slice(&y[(done - start) * 4 * BINS..(end - start) * 4 * BINS]);
            done = end;
        }
        wave.fft
            .decode(&spec, 100.)
            .ok_or_else(|| TtsError::Internal("invalid Ming spectrum".into()))
    }
}
