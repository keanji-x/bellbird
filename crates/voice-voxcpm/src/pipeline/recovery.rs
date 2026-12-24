//! Classify streaming failures without treating every internal error as an accelerator fault.

use voice_contract::{CancelToken, TtsError};
use voice_runtime::accel::AccelBackendHealth;
use voice_runtime::observation::{Fault, FaultKind, Observation};
use voice_runtime::package::QttsContainer;

use super::vocoder_worker::VocoderError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FailureStage {
    Anchor,
    Generation,
    Decoder,
    Output,
}

pub(super) fn join_stages(
    generation: Result<(), TtsError>,
    vocoder: Result<(), VocoderError>,
) -> Result<(), (FailureStage, TtsError)> {
    // Dropping a failed decoder's receiver also cancels the producer. Keep
    // the real fault, and send just one terminal event after joining both.
    match (generation, vocoder) {
        (Err(TtsError::Cancelled) | Ok(()), Err(VocoderError::InvalidOutput(detail))) => {
            Err((FailureStage::Output, TtsError::Internal(detail.into())))
        }
        (Err(TtsError::Cancelled) | Ok(()), Err(VocoderError::Worker(e))) => {
            Err((FailureStage::Decoder, e))
        }
        (ar, _) => ar.map_err(|e| (FailureStage::Generation, e)),
    }
}

// Detect stripped CPU modules even on legacy packages missing npu_only.
// The CPU loader still validates all tensors before publishing a replacement.
pub(super) fn has_cpu_modules(model: &QttsContainer) -> bool {
    [
        "base_lm.norm.weight",
        "residual_lm.norm.weight",
        "feat_encoder.special_token",
        "feat_decoder.estimator.in_proj.weight",
    ]
    .iter()
    .all(|name| model.tensor_bytes(name).is_some())
}

pub(super) fn can_retry_cpu(
    stage: FailureStage,
    err: &TtsError,
    health: &AccelBackendHealth,
    cancel: &CancelToken,
    trace: &Observation,
    emitted: bool,
    cpu_available: bool,
) -> bool {
    if cancel.is_cancelled() || !matches!(err, TtsError::Internal(_)) {
        return false;
    }
    match stage {
        FailureStage::Decoder => return false,
        FailureStage::Output => health.poison(),
        FailureStage::Anchor | FailureStage::Generation => {
            // The latch is shared by simultaneous streams. Require this
            // stream's graph probe or a specific backend fault as evidence.
            if !health.is_poisoned()
                || !(trace.update(|s| s.fault.op.is_some())
                    || matches!(
                        Fault::from_tts_error(None, err).kind,
                        FaultKind::BackendPoisoned | FaultKind::NonFinite
                    ))
            {
                return false;
            }
        }
    }
    // Never rewind even one already queued sample, including digital silence.
    cpu_available && !emitted && !cancel.is_cancelled()
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_runtime::observation::{Op, Probe};

    #[test]
    fn plugin_fault_needs_cpu_weights_and_zero_delivered_samples() {
        let trace = Observation::default();
        let _scope = trace.attach();
        let health = AccelBackendHealth::new();
        let cancel = CancelToken::new();
        let err = health
            .execute_guarded("LM", "test", &cancel, || {
                let detail = "voice_accel_run_v3 failed (rc=-4): error_code=1007";
                Probe::start(Op::P1).failed_with_error(detail);
                Err(detail.into())
            })
            .unwrap_err();
        for stage in [FailureStage::Generation, FailureStage::Anchor] {
            for emitted in [false, true] {
                for cpu in [false, true] {
                    assert_eq!(
                        can_retry_cpu(stage, &err, &health, &cancel, &trace, emitted, cpu),
                        cpu && !emitted
                    );
                }
            }
        }
        let fault = trace.update(|s| s.fault);
        assert_eq!(
            (fault.op, fault.kind, fault.vendor_code),
            (Some(Op::P1), FaultKind::NpuSsr, 1007)
        );
        cancel.cancel();
        assert!(!can_retry_cpu(
            FailureStage::Generation,
            &err,
            &health,
            &cancel,
            &trace,
            false,
            true
        ));
    }

    #[test]
    fn decoder_failure_busy_and_cancel_are_not_driver_faults() {
        let trace = Observation::default();
        let health = AccelBackendHealth::new();
        let cancel = CancelToken::new();
        let (stage, err) = join_stages(
            Err(TtsError::Cancelled),
            Err(VocoderError::Worker(TtsError::Internal(
                "worker panicked".into(),
            ))),
        )
        .unwrap_err();
        assert_eq!(stage, FailureStage::Decoder);
        for origin in [stage, FailureStage::Anchor, FailureStage::Generation] {
            assert!(!can_retry_cpu(
                origin, &err, &health, &cancel, &trace, false, true
            ));
        }
        cancel.cancel();
        assert!(!can_retry_cpu(
            FailureStage::Output,
            &err,
            &health,
            &cancel,
            &trace,
            false,
            true
        ));
        assert!(!health.is_poisoned());
        // Another stream can poison the same backend concurrently.
        health.poison();
        assert!(!can_retry_cpu(
            stage,
            &err,
            &health,
            &CancelToken::new(),
            &trace,
            false,
            true
        ));
        assert!(!can_retry_cpu(
            FailureStage::Generation,
            &TtsError::Internal("busy".into()),
            &health,
            &CancelToken::new(),
            &trace,
            false,
            true,
        ));
    }

    #[test]
    fn invalid_pcm_only_retries_before_delivery_and_never_on_slim() {
        let (stage, err) = join_stages(
            Err(TtsError::Cancelled),
            Err(VocoderError::InvalidOutput("non-finite PCM")),
        )
        .unwrap_err();
        assert_eq!(stage, FailureStage::Output);
        for (cpu, emitted) in [(true, true), (true, false), (false, false)] {
            let health = AccelBackendHealth::new();
            assert_eq!(
                can_retry_cpu(
                    stage,
                    &err,
                    &health,
                    &CancelToken::new(),
                    &Observation::default(),
                    emitted,
                    cpu
                ),
                cpu && !emitted
            );
            assert!(health.is_poisoned());
        }
        let (stage, _) = join_stages(
            Err(TtsError::Internal("plugin failed".into())),
            Err(VocoderError::Worker(TtsError::Cancelled)),
        )
        .unwrap_err();
        assert_eq!(stage, FailureStage::Generation);
    }
}
