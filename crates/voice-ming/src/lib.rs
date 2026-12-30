//! Ming dense acoustic recurrence. The backend only sees static named tensors.
use std::{path::Path, sync::Arc};
use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::{AccelRunParams, TensorIn, TensorOut};
use voice_runtime::accel::{AccelBackend, AccelBackendHealth, CompiledSubgraph, PerfHint};

pub(crate) fn run_lm_shard_isolated(
    graph: &dyn CompiledSubgraph,
    lm_health: &AccelBackendHealth,
    stage: &str,
    inputs: &[TensorIn],
    outputs: &mut [TensorOut],
    params: &AccelRunParams,
    cancel: &CancelToken,
) -> Result<(), TtsError> {
    if graph.health().is_poisoned() {
        return Err(TtsError::Internal(format!(
            "{stage} plugin `{}` disabled after prior backend failure",
            graph.backend_name()
        )));
    }
    lm_health.execute_guarded(stage, graph.backend_name(), cancel, || {
        for out in outputs.iter_mut() {
            out.data.fill(f32::NAN);
        }
        graph.run_raw(inputs, outputs, params)?;
        Ok(outputs
            .iter()
            .all(|out| voice_hal::f16_kernels::all_f32_finite(out.data)))
    })
}

pub mod backbone;
mod decode;
mod pipeline;
mod prefill;
mod wave;
pub use pipeline::{MingFactory, MingPipeline};
pub type Latent = [f32; 64];
pub type Hidden = [f32; 896];

/// Default linear Euler integration steps for the Ming DiT flow matcher.
pub const DEFAULT_FLOW_STEPS: usize = 3;
/// Maximum supported linear Euler integration steps for the Ming DiT flow matcher.
pub const MAX_FLOW_STEPS: usize = 16;

pub(crate) fn validate_flow_steps(steps: usize) -> Result<usize, TtsError> {
    if (1..=MAX_FLOW_STEPS).contains(&steps) {
        Ok(steps)
    } else {
        Err(TtsError::InvalidArgument(format!(
            "Ming flow_steps must be in 1..={MAX_FLOW_STEPS}, got {steps}"
        )))
    }
}

pub struct AcousticStep {
    flow: Arc<dyn CompiledSubgraph>,
    feedback: Arc<dyn CompiledSubgraph>,
    params: AccelRunParams,
    flow_steps: usize,
}

impl AcousticStep {
    pub fn open(
        backend: &dyn AccelBackend,
        dir: &Path,
        fingerprint: [u8; 16],
        hint: PerfHint,
    ) -> Result<Self, TtsError> {
        Self::open_with_flow_steps(backend, dir, fingerprint, hint, DEFAULT_FLOW_STEPS)
    }

    pub fn open_with_flow_steps(
        backend: &dyn AccelBackend,
        dir: &Path,
        fingerprint: [u8; 16],
        hint: PerfHint,
        flow_steps: usize,
    ) -> Result<Self, TtsError> {
        let flow_steps = validate_flow_steps(flow_steps)?;
        Ok(Self {
            flow: backend.open_subgraph("ming.dit", dir, fingerprint, hint)?,
            feedback: backend.open_subgraph("ming.feedback", dir, fingerprint, hint)?,
            params: AccelRunParams::new(1, hint.to_abi()),
            flow_steps,
        })
    }

    /// Number of linear Euler steps executed by each DiT flow call.
    pub fn flow_steps(&self) -> usize {
        self.flow_steps
    }

    /// Linear Euler grid with guidance 1. Commit both history paths together.
    pub fn advance(
        &self,
        condition: &Hidden,
        previous: &Latent,
        noise: Latent,
        cancel: &CancelToken,
    ) -> Result<(Latent, Hidden), TtsError> {
        let z = self.advance_flow_with_params(condition, previous, noise, &self.params, cancel)?;
        let embedding = self.advance_feedback_with_params(&z, &self.params, cancel)?;
        Ok((z, embedding))
    }

    /// Run only the configured linear Euler DiT flow without feedback projection.
    pub fn advance_flow(
        &self,
        condition: &Hidden,
        previous: &Latent,
        noise: Latent,
        cancel: &CancelToken,
    ) -> Result<Latent, TtsError> {
        self.advance_flow_with_params(condition, previous, noise, &self.params, cancel)
    }

    pub(crate) fn advance_flow_with_params(
        &self,
        condition: &Hidden,
        previous: &Latent,
        noise: Latent,
        params: &AccelRunParams,
        cancel: &CancelToken,
    ) -> Result<Latent, TtsError> {
        let mut z = noise;
        let mut velocity = [0.; 64];
        let shape = [1, 1, 64, 0];
        let steps = self.flow_steps;
        for step in 0..steps {
            let t = step as f32 / steps as f32;
            let dt = (step + 1) as f32 / steps as f32 - t;
            self.flow.run_guarded(
                "ming.dit",
                &[
                    TensorIn::new(c"latent", &z, 3, shape),
                    TensorIn::new(c"time", &[t], 1, [1, 0, 0, 0]),
                    TensorIn::new(c"condition", condition, 3, [1, 1, 896, 0]),
                    TensorIn::new(c"previous", previous, 3, shape),
                    TensorIn::new(c"guidance", &[1.], 1, [1, 0, 0, 0]),
                ],
                &mut [TensorOut::new(c"velocity", &mut velocity, 3, shape)],
                params,
                cancel,
            )?;
            for (value, d) in z.iter_mut().zip(velocity) {
                *value += dt * d;
                if !value.is_finite() {
                    return Err(TtsError::Internal("non-finite Ming latent".into()));
                }
            }
        }
        Ok(z)
    }

    /// Project a generated acoustic latent back into the LM hidden space for the next step.
    pub fn advance_feedback(
        &self,
        latent: &Latent,
        cancel: &CancelToken,
    ) -> Result<Hidden, TtsError> {
        self.advance_feedback_with_params(latent, &self.params, cancel)
    }

    pub(crate) fn advance_feedback_with_params(
        &self,
        latent: &Latent,
        params: &AccelRunParams,
        cancel: &CancelToken,
    ) -> Result<Hidden, TtsError> {
        let mut embedding = [0.; 896];
        self.feedback.run_guarded(
            "ming.feedback",
            &[TensorIn::new(c"latent", latent, 3, [1, 1, 64, 0])],
            &mut [TensorOut::new(
                c"embedding",
                &mut embedding,
                3,
                [1, 1, 896, 0],
            )],
            params,
            cancel,
        )?;
        Ok(embedding)
    }
}

/// Compact linguistic reading budget for Ming 0.5B dense acoustic recurrence:
/// preserves whole natural sentences up to 48 linguistic units (180 raw chars, keeping CJK
/// capped at 48 chars while giving English full sentence headroom within decode KV capacity),
/// packing short sentences only when the entire next sentence fits `<= 34` units.
pub const READING_BUDGET: voice_models::text_frontend::ChunkBudget =
    voice_models::text_frontend::ChunkBudget::Window(
        voice_models::text_frontend::SynthesisWindow::COMPACT,
    );

#[cfg(test)]
mod tests {
    use super::*;
    use voice_models::text_frontend::{
        plan_alignment_for_spoken_with_budget, split_with_ranges_budget, SynthesisWindow,
        WeightMode,
    };

    #[test]
    fn reading_matches_the_phone_reference() {
        let raw = include_str!("../tests/fixtures/book.txt").trim();
        let expected = include_str!("../tests/fixtures/reading_policy.txt");
        let chunks = split_with_ranges_budget(raw, READING_BUDGET);
        let actual: Vec<_> = chunks.iter().map(|s| s.spoken.as_str()).collect();
        assert_eq!(actual, expected.lines().collect::<Vec<_>>());
        for c in chunks {
            assert_eq!(raw[c.source].trim(), c.spoken);
            assert!(
                plan_alignment_for_spoken_with_budget(&c.spoken, 0, false, READING_BUDGET).reliable
            );
        }
    }

    #[test]
    fn compact_budget_keeps_tokens_and_validates_limits() {
        assert!(SynthesisWindow::new(0, 1, 2, 3, 4, WeightMode::Linguistic).is_none());
        assert!(SynthesisWindow::new(8, 25, 24, 32, 48, WeightMode::Linguistic).is_none());
        assert!(SynthesisWindow::new(14, 18, 34, 48, 0, WeightMode::Linguistic).is_none());
        let s = format!("{}AndroidStudio。", "甲".repeat(65));
        assert!(split_with_ranges_budget(&s, READING_BUDGET)
            .iter()
            .any(|c| c.spoken.contains("AndroidStudio")));
    }
}

#[cfg(test)]
mod graph_tests {
    use super::*;
    use std::sync::Mutex;
    use voice_hal::plugin_abi::AccelInfo;
    use voice_runtime::accel::AccelBackendHealth;

    struct Probe {
        health: Arc<AccelBackendHealth>,
        calls: Mutex<Vec<f32>>,
        expected_steps: usize,
        cancel: Option<CancelToken>,
    }

    impl CompiledSubgraph for Probe {
        fn subgraph_id(&self) -> &str {
            "probe"
        }
        fn backend_name(&self) -> &str {
            "host"
        }
        fn info(&self) -> &AccelInfo {
            unreachable!("metadata is not needed during execution")
        }
        fn health(&self) -> &Arc<AccelBackendHealth> {
            &self.health
        }
        fn run_raw(
            &self,
            inputs: &[TensorIn],
            outputs: &mut [TensorOut],
            params: &AccelRunParams,
        ) -> Result<(), String> {
            assert_eq!(params.batch_size, 1);
            assert_eq!(inputs[0].name, c"latent");
            let mut calls = self.calls.lock().unwrap();
            if outputs[0].name == c"velocity" {
                assert_eq!(inputs.len(), 5);
                assert_eq!(inputs[1].name, c"time");
                assert_eq!(inputs[1].rank, 1);
                assert_eq!(inputs[2].data, &[2.; 896]);
                assert_eq!(inputs[3].data, &[3.; 64]);
                assert_eq!(inputs[4].data, &[1.]);
                calls.push(inputs[1].data[0]);
                outputs[0].data.fill(3.);
                if let Some(token) = &self.cancel {
                    token.cancel();
                }
            } else {
                assert_eq!(outputs[0].name, c"embedding");
                assert_eq!(calls.len(), self.expected_steps);
                assert_eq!(inputs.len(), 1);
                outputs[0].data.fill(inputs[0].data[0]);
            }
            Ok(())
        }
    }

    struct RejectingBackend {
        health: Arc<AccelBackendHealth>,
        opened: Mutex<usize>,
    }

    impl AccelBackend for RejectingBackend {
        fn backend_id(&self) -> &str {
            "mock"
        }
        fn target(&self) -> voice_runtime::accel::AccelTarget {
            voice_runtime::accel::AccelTarget::from_tag("mock:test").unwrap()
        }
        fn health(&self) -> &Arc<AccelBackendHealth> {
            &self.health
        }
        fn open_subgraph(
            &self,
            _subgraph_id: &str,
            _graph_dir: &Path,
            _model_fp: [u8; 16],
            _initial_perf_hint: PerfHint,
        ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            *self.opened.lock().unwrap() += 1;
            unreachable!("invalid flow_steps must fail before opening subgraphs")
        }
    }

    #[test]
    fn three_euler_steps_and_cancellation_are_transactional() {
        for stop in [true, false] {
            let token = CancelToken::new();
            let probe = Arc::new(Probe {
                health: Arc::new(AccelBackendHealth::new()),
                calls: Mutex::default(),
                expected_steps: DEFAULT_FLOW_STEPS,
                cancel: stop.then(|| token.clone()),
            });
            let model = AcousticStep {
                flow: probe.clone(),
                feedback: probe.clone(),
                params: AccelRunParams::new(1, PerfHint::Balanced.to_abi()),
                flow_steps: DEFAULT_FLOW_STEPS,
            };
            assert_eq!(model.flow_steps(), DEFAULT_FLOW_STEPS);
            let result = model.advance(&[2.; 896], &[3.; 64], [1.; 64], &token);
            let calls = probe.calls.lock().unwrap();
            if stop {
                assert!(matches!(result, Err(TtsError::Cancelled)));
                assert_eq!(*calls, [0.]);
                assert!(!probe.health.is_poisoned());
            } else {
                assert_eq!(*calls, [0., 1. / 3., 2. / 3.]);
                assert_eq!(result.unwrap(), ([4.; 64], [4.; 896]));
            }
        }
    }

    #[test]
    fn six_euler_steps_and_invalid_flow_step_bounds() {
        let token = CancelToken::new();
        let probe = Arc::new(Probe {
            health: Arc::new(AccelBackendHealth::new()),
            calls: Mutex::default(),
            expected_steps: 6,
            cancel: None,
        });
        let model = AcousticStep {
            flow: probe.clone(),
            feedback: probe.clone(),
            params: AccelRunParams::new(1, PerfHint::Balanced.to_abi()),
            flow_steps: 6,
        };
        assert_eq!(model.flow_steps(), 6);
        let (latent, embedding) = model.advance(&[2.; 896], &[3.; 64], [1.; 64], &token).unwrap();
        let calls = probe.calls.lock().unwrap();
        let expected_t: Vec<f32> = (0..6).map(|s| s as f32 / 6.0).collect();
        assert_eq!(*calls, expected_t);
        assert!(latent.iter().all(|&v| (v - 4.0).abs() < 1e-6));
        assert!(embedding.iter().all(|&v| (v - latent[0]).abs() == 0.0));

        let backend = RejectingBackend {
            health: Arc::new(AccelBackendHealth::new()),
            opened: Mutex::new(0),
        };
        for invalid in [0, MAX_FLOW_STEPS + 1] {
            assert!(matches!(
                AcousticStep::open_with_flow_steps(
                    &backend,
                    Path::new("."),
                    [0; 16],
                    PerfHint::Balanced,
                    invalid,
                ),
                Err(TtsError::InvalidArgument(_))
            ));
        }
        assert_eq!(*backend.opened.lock().unwrap(), 0);
    }
}
