//! Per-session counters. No per-block allocation, global collector or request text.
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub enum Stage {
    Frontend,
    AudioVae,
    LocDit,
    Resample,
    Sonic,
    PcmSend,
}

impl Stage {
    pub fn key(self) -> &'static str {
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
pub struct StageTimer {
    stage: Stage,
    backend: &'static str,
    enabled: bool,
    calls: u64,
    total: Duration,
    max: Duration,
}

impl StageTimer {
    pub fn new(stage: Stage, backend: &'static str) -> Self {
        Self {
            stage,
            backend,
            enabled: voice_runtime::diagnostics::enabled(),
            calls: 0,
            total: Duration::ZERO,
            max: Duration::ZERO,
        }
    }

    pub fn measure<T>(&mut self, run: impl FnOnce() -> T) -> T {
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
        voice_runtime::diagnostics::log_stage(
            self.stage.key(),
            self.backend,
            self.calls,
            self.total,
            self.max,
        );
    }
}
