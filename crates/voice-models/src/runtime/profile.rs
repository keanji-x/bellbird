//! Per-session counters. No per-block allocation, global collector or request text.
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(crate) enum Stage {
    Frontend,
    AudioVae,
    LocDit,
    Resample,
    Sonic,
    PcmSend,
}

impl Stage {
    fn key(self) -> &'static str {
        match self {
            Self::Frontend => "frontend",
            Self::AudioVae => "audiovae",
            Self::LocDit => "locdit",
            Self::Resample => "resample",
            Self::Sonic => "sonic",
            Self::PcmSend => "pcm_send",
        }
    }
}

/// Inclusive elapsed time. A send can block on a consumer, and separate
/// worker threads can overlap. These durations must not be summed as wall time.
pub(crate) struct StageTimer {
    stage: Stage,
    backend: &'static str,
    enabled: bool,
    calls: u64,
    total: Duration,
    max: Duration,
}

impl StageTimer {
    pub(crate) fn new(stage: Stage, backend: &'static str) -> Self {
        Self {
            stage,
            backend,
            enabled: crate::diagnostics::enabled(),
            calls: 0,
            total: Duration::ZERO,
            max: Duration::ZERO,
        }
    }

    pub(crate) fn measure<T>(&mut self, run: impl FnOnce() -> T) -> T {
        if !self.enabled {
            return run();
        }
        let start = Instant::now();
        let result = run();
        let elapsed = start.elapsed();
        self.calls += 1;
        self.total += elapsed;
        self.max = self.max.max(elapsed);
        result
    }
}

impl Drop for StageTimer {
    fn drop(&mut self) {
        if self.calls == 0 {
            return;
        }
        // Only allow a short machine label, never arbitrary plugin-supplied log content.
        let name = self.backend;
        let label = if !name.is_empty()
            && name.len() <= 32
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            name
        } else {
            "custom"
        };
        crate::diagnostics::log(|| {
            format!(
                "stage={} backend={} calls={} total_us={} max_us={}",
                self.stage.key(),
                label,
                self.calls,
                self.total.as_micros(),
                self.max.as_micros()
            )
        });
    }
}
