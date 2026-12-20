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

    /// Run `fc1`, linear upsampling, and all 6 NPU AudioVAE stages to produce the raw STFT
    /// log-magnitude/phase spectrum `[frames * 4, 3530]`.
    fn decode_spectrum(
        &self,
        input: &[Latent],
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        if input.is_empty() || input.len() > 640 {
            return Err(TtsError::InvalidArgument("Ming frame count".into()));
        }
        let mut features = vec![[0.; 896]; input.len()];
        let weight_rows = self.weight.as_chunks::<64>().0;
        pool.parallel_chunks_mut(&mut features, 4, |chunk_idx, chunk| {
            let first_t = chunk_idx * 4;
            for (local_t, row) in chunk.iter_mut().enumerate() {
                let v = &input[first_t + local_t];
                for ((y, w), b) in row.iter_mut().zip(weight_rows).zip(&self.bias) {
                    *y = w.iter().zip(v).fold(*b, |sum, (w, x)| sum + w * x);
                }
            }
        });
        let mut done: usize = 0;
        let mut spec = Vec::with_capacity(input.len() * 4 * BINS);
        let mut x = vec![0.; HOPS * 896];
        let mut mid = vec![0.; HOPS * 896];
        let mut y = vec![0.; HOPS * BINS];
        while done < input.len() {
            let start = done.saturating_sub(24);
            let max_frame = (input.len() - 1) as f32;
            pool.parallel_chunks_mut(&mut x, 896 * 8, |chunk_idx, sub| {
                let first_j = chunk_idx * 8;
                for (local_j, row) in sub.as_chunks_mut::<896>().0.iter_mut().enumerate() {
                    let j = first_j + local_j;
                    let t = (start as f32 + (j as f32 + 0.5) * 0.25 - 0.5).clamp(0., max_frame);
                    let left = t as usize;
                    let right = (left + 1).min(input.len() - 1);
                    let beta = t - left as f32;
                    let one_minus_beta = 1. - beta;
                    let fl = &features[left];
                    let fr = &features[right];
                    for i in 0..896 {
                        row[i] = one_minus_beta * fl[i] + beta * fr[i];
                    }
                }
            });
            for (i, stage) in self.stages.iter().enumerate() {
                if i < 5 {
                    stage.run_guarded(
                        "ming.wave",
                        &[TensorIn::new(c"input", &x, 2, [160, 896, 0, 0])],
                        &mut [TensorOut::new(c"output", &mut mid, 2, [160, 896, 0, 0])],
                        &self.params,
                        cancel,
                    )?;
                    std::mem::swap(&mut x, &mut mid);
                } else {
                    stage.run_guarded(
                        "ming.wave",
                        &[TensorIn::new(c"input", &x, 2, [160, 896, 0, 0])],
                        &mut [TensorOut::new(
                            c"output",
                            &mut y,
                            2,
                            [160, BINS as u32, 0, 0],
                        )],
                        &self.params,
                        cancel,
                    )?;
                }
            }
            let end = (start + 40).min(input.len());
            spec.extend_from_slice(&y[(done - start) * 4 * BINS..(end - start) * 4 * BINS]);
            done = end;
        }
        Ok(spec)
    }

    /// Reconstruct 44.1 kHz mono PCM from a spectrum produced by [`Self::decode_spectrum`].
    fn spectrum_to_pcm(
        &self,
        spec: &[f32],
        pool: &ClusterThreadPool,
    ) -> Result<Vec<f32>, TtsError> {
        self.fft
            .decode_parallel(pool, spec, 100.)
            .ok_or_else(|| TtsError::Internal("invalid Ming spectrum".into()))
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
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        let spec = self.0.decode_spectrum(input, pool, cancel)?;
        self.0.spectrum_to_pcm(&spec, pool)
    }
}
