use super::*;
use voice_hal::ClusterThreadPool;
use voice_nn::istft::InverseStft;
use voice_runtime::{StreamingDecoder, WeightPackage};

const HOPS: usize = 160;
const BINS: usize = 3530;

pub(super) struct Wave {
    stages: Vec<Arc<dyn CompiledSubgraph>>,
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
        let weight = pkg.tensor_f32_vec_checked("audio.decoder.fc1.weight", 896 * 64)?;
        let bias = pkg.tensor_f32_vec_checked("audio.decoder.fc1.bias", 896)?;
        if !weight.iter().all(|v| v.is_finite()) || !bias.iter().all(|v| v.is_finite()) {
            return Err(TtsError::InvalidModel(
                "non-finite Ming wave fc1 weights".into(),
            ));
        }
        Ok(Self {
            stages,
            weight,
            bias,
            fft: InverseStft::new(3528, 882),
        })
    }

    pub fn heap_bytes(&self) -> u64 {
        ((self.weight.len() + self.bias.len()) * std::mem::size_of::<f32>()) as u64
    }
}

/// One independent acoustic fragment per decode. Keep the 24-frame context
/// between overlapping windows inside the fragment and reuse scratch buffers across chunks.
pub(super) struct Fragment {
    wave: Arc<Wave>,
    params: AccelRunParams,
    features: Vec<[f32; 896]>,
    x: Vec<f32>,
    mid: Vec<f32>,
    y: Vec<f32>,
    spec: Vec<f32>,
}

impl Fragment {
    pub fn new(wave: Arc<Wave>, hint: PerfHint) -> Self {
        Self {
            wave,
            params: AccelRunParams::new(1, hint.to_abi()),
            features: Vec::new(),
            x: vec![0.; HOPS * 896],
            mid: vec![0.; HOPS * 896],
            y: vec![0.; HOPS * BINS],
            spec: Vec::new(),
        }
    }

    pub fn set_perf_hint(&mut self, hint: PerfHint) {
        self.params = AccelRunParams::new(1, hint.to_abi());
    }
}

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
        let wave = &self.wave;
        if input.is_empty() || input.len() > 640 {
            return Err(TtsError::InvalidArgument("Ming frame count".into()));
        }
        self.features.resize(input.len(), [0.; 896]);
        let weight_rows = wave.weight.as_chunks::<64>().0;
        pool.parallel_chunks_mut(&mut self.features, 4, |chunk_idx, chunk| {
            let first_t = chunk_idx * 4;
            for (local_t, row) in chunk.iter_mut().enumerate() {
                let v = &input[first_t + local_t];
                for ((y, w), b) in row.iter_mut().zip(weight_rows).zip(&wave.bias) {
                    *y = w.iter().zip(v).fold(*b, |sum, (w, x)| sum + w * x);
                }
            }
        });
        let mut done: usize = 0;
        self.spec.clear();
        self.spec.reserve(input.len() * 4 * BINS);
        let features = &self.features;
        while done < input.len() {
            let start = done.saturating_sub(24);
            let max_frame = (input.len() - 1) as f32;
            pool.parallel_chunks_mut(&mut self.x, 896 * 8, |chunk_idx, sub| {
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
            for (i, stage) in wave.stages.iter().enumerate() {
                if i < 5 {
                    stage.run_guarded(
                        "ming.wave",
                        &[TensorIn::new(c"input", &self.x, 2, [160, 896, 0, 0])],
                        &mut [TensorOut::new(
                            c"output",
                            &mut self.mid,
                            2,
                            [160, 896, 0, 0],
                        )],
                        &self.params,
                        cancel,
                    )?;
                    std::mem::swap(&mut self.x, &mut self.mid);
                } else {
                    stage.run_guarded(
                        "ming.wave",
                        &[TensorIn::new(c"input", &self.x, 2, [160, 896, 0, 0])],
                        &mut [TensorOut::new(
                            c"output",
                            &mut self.y,
                            2,
                            [160, BINS as u32, 0, 0],
                        )],
                        &self.params,
                        cancel,
                    )?;
                }
            }
            let end = (start + 40).min(input.len());
            self.spec
                .extend_from_slice(&self.y[(done - start) * 4 * BINS..(end - start) * 4 * BINS]);
            done = end;
        }
        wave.fft
            .decode_parallel(pool, &self.spec, 100.)
            .ok_or_else(|| TtsError::Internal("invalid Ming spectrum".into()))
    }
}
