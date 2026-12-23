use super::*;
use voice_hal::ClusterThreadPool;
use voice_dsp::{InverseStft, StreamingIstft};
use voice_runtime::{SlidingWindow, SlidingWindowSchedule, StreamingDecoder, WeightPackage};

const HOPS: usize = 160;
const BINS: usize = 3530;
const WINDOW_FRAMES: usize = 40;
const CONTEXT_FRAMES: usize = 24;
const LOOKAHEAD_FRAMES: usize = 1;
const COLD_START_FIRST_EMIT_FRAMES: usize = 10;

const STEADY_SCHEDULE: SlidingWindowSchedule =
    match SlidingWindowSchedule::full_window(WINDOW_FRAMES, CONTEXT_FRAMES, LOOKAHEAD_FRAMES) {
        Some(s) => s,
        None => panic!("invalid steady Ming wave schedule"),
    };
const COLD_START_SCHEDULE: SlidingWindowSchedule =
    match STEADY_SCHEDULE.with_first_emit(COLD_START_FIRST_EMIT_FRAMES) {
        Some(s) => s,
        None => panic!("invalid cold-start Ming wave schedule"),
    };

/// Batch-size-invariant 4-lane unrolled f32 dot product over 64-element latent vectors so
/// streaming `fc1` projection produces bit-exact features regardless of chunk size or ISA.
#[inline]
fn dot64_fixed(w: &[f32; 64], v: &[f32; 64]) -> f32 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    for chunk in 0..16 {
        let i = chunk * 4;
        s0 += w[i] * v[i];
        s1 += w[i + 1] * v[i + 1];
        s2 += w[i + 2] * v[i + 2];
        s3 += w[i + 3] * v[i + 3];
    }
    (s0 + s1) + (s2 + s3)
}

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
                let _sg = voice_runtime::observation::enter_subgraph(
                    voice_runtime::observation::Subgraph::ming_wave(i),
                );
                let g = backend.open_subgraph(
                    &format!("ming.wave{i}"),
                    dir,
                    pkg.model_fingerprint,
                    hint,
                )?;
                voice_runtime::observation::set_graphs_progress((3 + i) as u8, 20);
                Ok(g)
            })
            .collect::<Result<Vec<_>, TtsError>>()?;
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

/// Incremental sliding-window acoustic fragment decoder with 24-frame overlap context.
///
/// Uses a shared [`SlidingWindowSchedule`] to fire either full 40-frame steady windows
/// (`latents.len() >= start + 41`) or an early 10-frame cold-start first window
/// (`latents.len() >= 11`, then capped at the 16-frame steady stride; up to 2 extra windows
/// on the cold-start chunk), preserving exact causal overlap-add equivalence for strictly
/// causal wave stages.
pub(super) struct Fragment {
    wave: Arc<Wave>,
    params: AccelRunParams,
    schedule: SlidingWindowSchedule,
    latents: Vec<Latent>,
    features: Vec<[f32; 896]>,
    done: usize,
    istft: StreamingIstft,
    x: Vec<f32>,
    mid: Vec<f32>,
    y: Vec<f32>,
}

impl Fragment {
    pub fn new(wave: Arc<Wave>, hint: PerfHint) -> Self {
        Self {
            wave,
            params: AccelRunParams::new(1, hint.to_abi()),
            schedule: STEADY_SCHEDULE,
            latents: Vec::new(),
            features: Vec::new(),
            done: 0,
            istft: StreamingIstft::new(),
            x: vec![0.; HOPS * 896],
            mid: vec![0.; HOPS * 896],
            y: vec![0.; HOPS * BINS],
        }
    }

    pub fn set_perf_hint(&mut self, hint: PerfHint) {
        self.params = AccelRunParams::new(1, hint.to_abi());
    }

    pub fn set_early_first_window(&mut self, enabled: bool) {
        self.schedule = if enabled {
            COLD_START_SCHEDULE
        } else {
            STEADY_SCHEDULE
        };
    }

    fn project_pending(&mut self, pool: &ClusterThreadPool) {
        let prev = self.features.len();
        let total = self.latents.len();
        if prev == total {
            return;
        }
        self.features.resize(total, [0.; 896]);
        let weight_rows = self.wave.weight.as_chunks::<64>().0;
        let bias = &self.wave.bias;
        let latents = &self.latents[prev..total];
        pool.parallel_chunks_mut(&mut self.features[prev..total], 4, |chunk_idx, chunk| {
            let first_t = chunk_idx * 4;
            for (local_t, row) in chunk.iter_mut().enumerate() {
                let v = &latents[first_t + local_t];
                for ((y, w), &b) in row.iter_mut().zip(weight_rows).zip(bias) {
                    *y = b + dot64_fixed(w, v);
                }
            }
        });
    }

    fn run_next_window(
        &mut self,
        window: SlidingWindow,
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        let wave = &self.wave;
        let total = self.features.len();
        let start = window.start;
        let max_frame = (total - 1) as f32;
        let features = &self.features;
        pool.parallel_chunks_mut(&mut self.x, 896 * 8, |chunk_idx, sub| {
            let first_j = chunk_idx * 8;
            for (local_j, row) in sub.as_chunks_mut::<896>().0.iter_mut().enumerate() {
                let j = first_j + local_j;
                let t = (start as f32 + (j as f32 + 0.5) * 0.25 - 0.5).clamp(0., max_frame);
                let left = t as usize;
                let right = (left + 1).min(total - 1);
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
        let end = window.end;
        let new_rows = &self.y[(window.emit_start - start) * 4 * BINS..(end - start) * 4 * BINS];
        let pcm = self
            .istft
            .push_rows(&wave.fft, Some(pool), new_rows, 100.)
            .ok_or_else(|| TtsError::Internal("invalid Ming spectrum".into()))?;
        self.done = end;
        Ok(pcm)
    }

    /// Append one acoustic latent frame and emit finalized 44.1 kHz PCM if the active
    /// [`SlidingWindowSchedule`] has enough lookahead frames to run the next window.
    pub fn push_frame(
        &mut self,
        latent: Latent,
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        if self.latents.len() >= 640 {
            return Err(TtsError::InvalidArgument("Ming frame count".into()));
        }
        self.latents.push(latent);
        if let Some(window) = self
            .schedule
            .next_streaming_window(self.done, self.latents.len())
        {
            self.project_pending(pool);
            return self.run_next_window(window, pool, cancel);
        }
        Ok(Vec::new())
    }

    /// Decode any remaining trailing frames and flush the final center-cropped ISTFT tail.
    pub fn finish(
        &mut self,
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        if self.latents.is_empty() {
            return Err(TtsError::InvalidArgument("Ming frame count".into()));
        }
        self.project_pending(pool);
        let mut out = Vec::new();
        while let Some(window) = self
            .schedule
            .next_finish_window(self.done, self.features.len())
        {
            let chunk = self.run_next_window(window, pool, cancel)?;
            out.extend_from_slice(&chunk);
        }
        let tail = self
            .istft
            .finish(&self.wave.fft)
            .ok_or_else(|| TtsError::Internal("invalid Ming spectrum".into()))?;
        out.extend_from_slice(&tail);
        Ok(out)
    }
}

impl StreamingDecoder<[Latent]> for Fragment {
    fn backend(&self) -> &'static str {
        "accelerator"
    }
    fn reset(&mut self) {
        self.latents.clear();
        self.features.clear();
        self.done = 0;
        self.istft.reset();
    }
    fn decode(
        &mut self,
        input: &[Latent],
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        if input.is_empty() || input.len() > 640 {
            return Err(TtsError::InvalidArgument("Ming frame count".into()));
        }
        self.reset();
        self.latents.extend_from_slice(input);
        self.finish(pool, cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use voice_hal::{plugin_abi::AccelInfo, ClusterRole};
    use voice_runtime::accel::AccelBackendHealth;

    struct MockStage {
        health: Arc<AccelBackendHealth>,
        is_last: bool,
        calls: Arc<AtomicUsize>,
    }

    impl CompiledSubgraph for MockStage {
        fn subgraph_id(&self) -> &str {
            "mock.wave"
        }
        fn backend_name(&self) -> &str {
            "mock"
        }
        fn info(&self) -> &AccelInfo {
            unreachable!()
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
            self.calls.fetch_add(1, Ordering::Relaxed);
            if !self.is_last {
                outputs[0].data.copy_from_slice(inputs[0].data);
            } else {
                // Deterministic spectrum per time hop from input features.
                for (t, dst_row) in outputs[0].data.as_chunks_mut::<BINS>().0.iter_mut().enumerate() {
                    let src_row = &inputs[0].data[t * 896..(t + 1) * 896];
                    for (b, out) in dst_row.iter_mut().enumerate() {
                        *out = src_row[b % 896] * 0.05;
                    }
                }
            }
            Ok(())
        }
    }

    #[test]
    fn streaming_push_frame_matches_batch_decode_bit_for_bit() {
        let health = Arc::new(AccelBackendHealth::new());
        let calls_stream = Arc::new(AtomicUsize::new(0));
        let calls_batch = Arc::new(AtomicUsize::new(0));
        let make_wave = |calls: Arc<AtomicUsize>| {
            let stages: Vec<Arc<dyn CompiledSubgraph>> = (0..6)
                .map(|i| {
                    Arc::new(MockStage {
                        health: health.clone(),
                        is_last: i == 5,
                        calls: calls.clone(),
                    }) as Arc<dyn CompiledSubgraph>
                })
                .collect();
            Arc::new(Wave {
                stages,
                weight: (0..896 * 64)
                    .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.01)
                    .collect(),
                bias: vec![0.02; 896],
                fft: InverseStft::new(3528, 882),
            })
        };

        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
        let cancel = CancelToken::new();
        let mut frag_stream = Fragment::new(make_wave(calls_stream.clone()), PerfHint::Balanced);
        let mut frag_batch = Fragment::new(make_wave(calls_batch.clone()), PerfHint::Balanced);

        let lengths = [1usize, 9, 10, 11, 20, 26, 27, 40, 41, 42, 43, 48, 56, 60, 75];
        for early in [false, true] {
            frag_stream.set_early_first_window(early);
            for n_frames in lengths {
                calls_stream.store(0, Ordering::Relaxed);
                calls_batch.store(0, Ordering::Relaxed);
                let latents: Vec<Latent> = (0..n_frames)
                    .map(|t| {
                        let mut z = [0.0_f32; 64];
                        for (k, v) in z.iter_mut().enumerate() {
                            *v = (((t * 31 + k * 7) % 19) as f32 - 9.0) * 0.08;
                        }
                        z
                    })
                    .collect();

                let expected = frag_batch.decode(&latents, &pool, &cancel).unwrap();

                frag_stream.reset();
                let mut streamed = Vec::new();
                let mut emit_frames = Vec::new();
                for (idx, &z) in latents.iter().enumerate() {
                    let part = frag_stream.push_frame(z, &pool, &cancel).unwrap();
                    if !part.is_empty() {
                        emit_frames.push(idx);
                    }
                    streamed.extend_from_slice(&part);
                }
                streamed.extend_from_slice(&frag_stream.finish(&pool, &cancel).unwrap());

                assert_eq!(streamed.len(), expected.len());
                for (i, (a, e)) in streamed.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        e.to_bits(),
                        "bit mismatch at sample {i}, early={early}, n_frames={n_frames}"
                    );
                }
                let stream_calls = calls_stream.load(Ordering::Relaxed);
                let batch_calls = calls_batch.load(Ordering::Relaxed);
                if !early {
                    assert_eq!(
                        stream_calls, batch_calls,
                        "extra NPU calls at early=false, n_frames={n_frames}"
                    );
                    if n_frames >= 41 {
                        assert_eq!(
                            emit_frames.first().copied(),
                            Some(40),
                            "expected first steady streaming PCM at frame index 40"
                        );
                    } else {
                        assert!(emit_frames.is_empty());
                    }
                } else {
                    // Early first_emit=10 trails full_window=40 by 30 frames; stepping by
                    // steady_stride=16 takes at most ceil(30 / 16) = 2 extra windows (12 calls).
                    assert!(
                        stream_calls <= batch_calls + 2 * 6,
                        "too many extra NPU calls at early=true, n_frames={n_frames}: stream={stream_calls} batch={batch_calls}"
                    );
                    if n_frames >= 43 {
                        assert_eq!(&emit_frames[..3], &[10, 26, 42]);
                    } else if n_frames >= 27 {
                        assert_eq!(&emit_frames[..2], &[10, 26]);
                    } else if n_frames >= 11 {
                        assert_eq!(&emit_frames[..1], &[10]);
                    } else {
                        assert!(emit_frames.is_empty());
                    }
                }
            }
        }

        // Mid-stream cancel leaves Fragment cleanly reusable after reset() in both modes.
        let latents_48: Vec<Latent> = (0..48)
            .map(|t| {
                let mut z = [0.0_f32; 64];
                z[0] = (t as f32 + 1.0) * 0.05;
                z
            })
            .collect();
        let expected_48 = frag_batch.decode(&latents_48, &pool, &cancel).unwrap();
        for (early, cancel_idx) in [(false, 40usize), (true, 10usize)] {
            frag_stream.set_early_first_window(early);
            let cancel_mid = CancelToken::new();
            frag_stream.reset();
            for &z in &latents_48[..cancel_idx] {
                assert!(frag_stream.push_frame(z, &pool, &cancel_mid).unwrap().is_empty());
            }
            cancel_mid.cancel();
            assert!(matches!(
                frag_stream.push_frame(latents_48[cancel_idx], &pool, &cancel_mid),
                Err(TtsError::Cancelled)
            ));
            frag_stream.reset();
            let mut recovered = Vec::new();
            for &z in &latents_48 {
                recovered.extend_from_slice(&frag_stream.push_frame(z, &pool, &cancel).unwrap());
            }
            recovered.extend_from_slice(&frag_stream.finish(&pool, &cancel).unwrap());
            assert_eq!(recovered.len(), expected_48.len());
            for (a, e) in recovered.iter().zip(&expected_48) {
                assert_eq!(a.to_bits(), e.to_bits());
            }
        }
    }
}
