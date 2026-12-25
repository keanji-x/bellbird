//! Stateful decoder boundary. A factory creates one session per utterance.
//! Implementations must complete device work before returning owned mono PCM.
//! No borrowed input or CPU pool may be retained after a call.
use std::sync::Arc;
use std::time::{Duration, Instant};
use voice_contract::{CancelToken, TtsError};
use voice_hal::ClusterThreadPool;

/// Stateful streaming decoder boundary (e.g. flattened time-major latent vectors).
/// Reset clears all causal history at a sentence boundary.
pub trait StreamingDecoder<I: ?Sized>: Send {
    fn backend(&self) -> &'static str;
    fn reset(&mut self);
    fn decode(
        &mut self,
        input: &I,
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError>;
}

/// A backend may share prepared device weights in the captured environment.
/// Each call must return a fresh, independent session. Errors stop the stream.
pub type DecoderFactory<I> =
    Arc<dyn Fn() -> Result<Box<dyn StreamingDecoder<I>>, TtsError> + Send + Sync>;

/// Validate the contract before passing a block to the resampler or sink.
pub struct DecoderSession<'a, I: ?Sized> {
    inner: Box<dyn StreamingDecoder<I> + 'a>,
    samples_per_frame: usize,
    stage: &'static str,
    backend: &'static str,
    profile_enabled: bool,
    calls: u64,
    total: Duration,
    max: Duration,
}

impl<'a, I: ?Sized + 'static> DecoderSession<'a, I> {
    pub fn new(
        factory: Option<&DecoderFactory<I>>,
        cpu: impl FnOnce() -> Box<dyn StreamingDecoder<I> + 'a>,
        samples_per_frame: usize,
        stage: &'static str,
    ) -> Result<Self, TtsError> {
        let inner: Box<dyn StreamingDecoder<I> + 'a> = match factory {
            Some(create) => create()?,
            None => cpu(),
        };
        let backend = inner.backend();
        Ok(Self {
            inner,
            samples_per_frame,
            stage,
            backend,
            profile_enabled: crate::diagnostics::enabled(),
            calls: 0,
            total: Duration::ZERO,
            max: Duration::ZERO,
        })
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn decode(
        &mut self,
        input: &I,
        frames: usize,
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let expected = frames
            .checked_mul(self.samples_per_frame)
            .ok_or_else(|| TtsError::InvalidArgument("decoder sample count overflow".into()))?;
        let pcm = if self.profile_enabled {
            let start = Instant::now();
            let result = self.inner.decode(input, pool, cancel);
            let elapsed = start.elapsed();
            self.calls += 1;
            self.total += elapsed;
            self.max = self.max.max(elapsed);
            result?
        } else {
            self.inner.decode(input, pool, cancel)?
        };
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if pcm.len() != expected || !pcm.iter().all(|s| s.is_finite()) {
            return Err(TtsError::Internal(
                "invalid decoder PCM size or non-finite sample".into(),
            ));
        }
        Ok(pcm)
    }
}

impl<I: ?Sized> Drop for DecoderSession<'_, I> {
    fn drop(&mut self) {
        crate::diagnostics::log_stage(
            self.stage,
            self.backend,
            self.calls,
            self.total,
            self.max,
        );
    }
}

/// Half-open emitted frame range with overlap context start for a causal sliding-window decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlidingWindow {
    pub start: usize,
    pub emit_start: usize,
    pub end: usize,
}

impl SlidingWindow {
    pub const fn emit_len(self) -> usize {
        self.end - self.emit_start
    }
}

/// Model-agnostic window scheduler for fixed-shape causal sliding-window decoders.
///
/// Supports both full-window steady streaming (`first_emit_frames == window_frames`) and
/// early first-window streaming (`first_emit_frames < window_frames`) while bounding every
/// subsequent streaming step to `steady_stride` (`window_frames - context_frames`) frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlidingWindowSchedule {
    window_frames: usize,
    context_frames: usize,
    lookahead_frames: usize,
    first_emit_frames: usize,
}

impl SlidingWindowSchedule {
    pub const fn new(
        window_frames: usize,
        context_frames: usize,
        lookahead_frames: usize,
        first_emit_frames: usize,
    ) -> Option<Self> {
        if window_frames == 0
            || context_frames >= window_frames
            || first_emit_frames < 1
            || first_emit_frames > window_frames
        {
            return None;
        }
        Some(Self {
            window_frames,
            context_frames,
            lookahead_frames,
            first_emit_frames,
        })
    }

    pub const fn full_window(
        window_frames: usize,
        context_frames: usize,
        lookahead_frames: usize,
    ) -> Option<Self> {
        Self::new(
            window_frames,
            context_frames,
            lookahead_frames,
            window_frames,
        )
    }

    pub const fn window_frames(self) -> usize {
        self.window_frames
    }

    pub const fn context_frames(self) -> usize {
        self.context_frames
    }

    pub const fn lookahead_frames(self) -> usize {
        self.lookahead_frames
    }

    pub const fn first_emit_frames(self) -> usize {
        self.first_emit_frames
    }

    pub const fn steady_stride(self) -> usize {
        self.window_frames - self.context_frames
    }

    pub const fn with_first_emit(self, first_emit_frames: usize) -> Option<Self> {
        Self::new(
            self.window_frames,
            self.context_frames,
            self.lookahead_frames,
            first_emit_frames,
        )
    }

    pub const fn next_streaming_window(self, done: usize, available: usize) -> Option<SlidingWindow> {
        let start = done.saturating_sub(self.context_frames);
        let max_end = start.saturating_add(self.window_frames);
        let target_end = if done == 0 {
            self.first_emit_frames
        } else {
            let stepped = done.saturating_add(self.steady_stride());
            if stepped < max_end {
                stepped
            } else {
                max_end
            }
        };
        if target_end <= done {
            return None;
        }
        let Some(needed) = target_end.checked_add(self.lookahead_frames) else {
            return None;
        };
        if available < needed {
            return None;
        }
        Some(SlidingWindow {
            start,
            emit_start: done,
            end: target_end,
        })
    }

    pub const fn next_finish_window(self, done: usize, total: usize) -> Option<SlidingWindow> {
        if done >= total {
            return None;
        }
        let start = done.saturating_sub(self.context_frames);
        let max_end = start.saturating_add(self.window_frames);
        let end = if max_end < total { max_end } else { total };
        Some(SlidingWindow {
            start,
            emit_start: done,
            end,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_hal::ClusterRole;

    struct TestSession(f32);
    impl StreamingDecoder<[f32]> for TestSession {
        fn backend(&self) -> &'static str {
            "test"
        }
        fn reset(&mut self) {
            self.0 = 0.0;
        }
        fn decode(
            &mut self,
            input: &[f32],
            _: &ClusterThreadPool,
            _: &CancelToken,
        ) -> Result<Vec<f32>, TtsError> {
            self.0 += 1.0;
            Ok(input.iter().map(|v| v + self.0).collect())
        }
    }

    #[test]
    fn independent_sessions_reset_and_reject_bad_pcm() {
        let _serial = crate::diagnostics::test_capture_lock();
        let factory: DecoderFactory<[f32]> = Arc::new(|| Ok(Box::new(TestSession(0.0))));
        let make = || {
            DecoderSession::new(
                Some(&factory),
                || panic!("unexpected CPU bind"),
                1,
                "decoder_test",
            )
            .unwrap()
        };
        let pool = ClusterThreadPool::with_cores(ClusterRole::AllNonLittle, vec![0]);
        let token = CancelToken::new();
        let mut a = make();
        let mut b = make();
        assert_eq!(a.decode(&[1.0], 1, &pool, &token).unwrap(), [2.0]);
        assert_eq!(a.decode(&[1.0], 1, &pool, &token).unwrap(), [3.0]);
        assert_eq!(b.decode(&[1.0], 1, &pool, &token).unwrap(), [2.0]);
        a.reset();
        assert_eq!(a.decode(&[1.0], 1, &pool, &token).unwrap(), [2.0]);
        assert!(a.decode(&[f32::NAN], 1, &pool, &token).is_err());
        assert!(b.decode(&[1.0], 2, &pool, &token).is_err());
        token.cancel();
        assert_eq!(b.decode(&[1.0], 1, &pool, &token), Err(TtsError::Cancelled));
    }

    #[test]
    fn sliding_window_schedule_rejects_invalid_args() {
        assert!(SlidingWindowSchedule::new(0, 0, 1, 1).is_none());
        assert!(SlidingWindowSchedule::new(40, 40, 1, 10).is_none());
        assert!(SlidingWindowSchedule::new(40, 41, 1, 10).is_none());
        assert!(SlidingWindowSchedule::new(40, 24, 1, 0).is_none());
        assert!(SlidingWindowSchedule::new(40, 24, 1, 41).is_none());
        assert!(SlidingWindowSchedule::full_window(0, 0, 0).is_none());
        assert!(SlidingWindowSchedule::full_window(40, 40, 1).is_none());
        let sched = SlidingWindowSchedule::full_window(40, 24, 1).unwrap();
        assert_eq!(sched.window_frames(), 40);
        assert_eq!(sched.context_frames(), 24);
        assert_eq!(sched.lookahead_frames(), 1);
        assert_eq!(sched.first_emit_frames(), 40);
        assert_eq!(sched.steady_stride(), 16);
        assert!(sched.with_first_emit(0).is_none());
        assert!(sched.with_first_emit(41).is_none());
    }

    #[test]
    fn full_window_schedule_emits_expected_boundaries() {
        let sched = SlidingWindowSchedule::new(40, 24, 1, 40).unwrap();
        assert_eq!(sched.next_streaming_window(0, 40), None);
        let w0 = sched.next_streaming_window(0, 41).unwrap();
        assert_eq!(
            w0,
            SlidingWindow {
                start: 0,
                emit_start: 0,
                end: 40,
            }
        );
        assert_eq!(w0.emit_len(), 40);

        assert_eq!(sched.next_streaming_window(40, 56), None);
        let w1 = sched.next_streaming_window(40, 57).unwrap();
        assert_eq!(
            w1,
            SlidingWindow {
                start: 16,
                emit_start: 40,
                end: 56,
            }
        );
        assert_eq!(w1.emit_len(), 16);

        assert_eq!(sched.next_streaming_window(56, 72), None);
        let w2 = sched.next_streaming_window(56, 73).unwrap();
        assert_eq!(
            w2,
            SlidingWindow {
                start: 32,
                emit_start: 56,
                end: 72,
            }
        );
        assert_eq!(w2.emit_len(), 16);
    }

    #[test]
    fn progressive_schedule_caps_steps_and_covers_contiguously() {
        let sched = SlidingWindowSchedule::new(40, 24, 1, 10).unwrap();
        let expected = [
            (0, 11, SlidingWindow { start: 0, emit_start: 0, end: 10 }),
            (10, 27, SlidingWindow { start: 0, emit_start: 10, end: 26 }),
            (26, 43, SlidingWindow { start: 2, emit_start: 26, end: 42 }),
            (42, 59, SlidingWindow { start: 18, emit_start: 42, end: 58 }),
        ];
        let mut cursor = 0;
        for (done, avail, want) in expected {
            assert_eq!(done, cursor);
            assert_eq!(sched.next_streaming_window(done, avail - 1), None);
            let got = sched.next_streaming_window(done, avail).unwrap();
            assert_eq!(got, want);
            assert!(got.emit_len() <= sched.steady_stride());
            assert_eq!(got.emit_start, cursor);
            assert!(got.end - got.start <= sched.window_frames());
            cursor = got.end;
        }
    }

    #[test]
    fn finish_window_handles_partial_tails() {
        let sched = SlidingWindowSchedule::new(40, 24, 1, 10).unwrap();
        assert_eq!(
            sched.next_finish_window(0, 7),
            Some(SlidingWindow {
                start: 0,
                emit_start: 0,
                end: 7,
            })
        );
        assert_eq!(sched.next_finish_window(7, 7), None);
        assert_eq!(
            sched.next_finish_window(10, 25),
            Some(SlidingWindow {
                start: 0,
                emit_start: 10,
                end: 25,
            })
        );
        assert_eq!(
            sched.next_finish_window(26, 40),
            Some(SlidingWindow {
                start: 2,
                emit_start: 26,
                end: 40,
            })
        );
        assert_eq!(
            sched.next_finish_window(0, 48),
            Some(SlidingWindow {
                start: 0,
                emit_start: 0,
                end: 40,
            })
        );
        assert_eq!(
            sched.next_finish_window(40, 48),
            Some(SlidingWindow {
                start: 16,
                emit_start: 40,
                end: 48,
            })
        );
    }

    #[test]
    fn sliding_window_schedule_is_overflow_safe() {
        let sched = SlidingWindowSchedule::new(40, 24, 1, 10).unwrap();
        assert_eq!(sched.next_streaming_window(usize::MAX, usize::MAX), None);
        assert_eq!(sched.next_streaming_window(usize::MAX - 1, usize::MAX), None);
        assert_eq!(sched.next_finish_window(usize::MAX, usize::MAX), None);
        assert_eq!(
            sched.next_finish_window(usize::MAX - 5, usize::MAX),
            Some(SlidingWindow {
                start: usize::MAX - 29,
                emit_start: usize::MAX - 5,
                end: usize::MAX,
            })
        );

        let max_first = SlidingWindowSchedule::new(usize::MAX, 0, 1, usize::MAX).unwrap();
        assert_eq!(max_first.next_streaming_window(0, usize::MAX), None);
    }
}
