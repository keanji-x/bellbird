//! Stateful decoder boundary. A factory creates one session per utterance.
//! Implementations must complete device work before returning owned mono PCM.
//! No borrowed input or CPU pool may be retained after a call.
use crate::voxcpm15::{AudioVaeDecoder, AudioVaeStreamState};
use std::sync::Arc;
use voice_contract::{CancelToken, TtsError};
use voice_hal::ClusterThreadPool;

/// Stateful streaming decoder boundary (e.g. flattened time-major Vox latent vectors).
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

pub struct AudioVaeStage<'a> {
    model: &'a AudioVaeDecoder<'a>,
    state: AudioVaeStreamState,
}

impl<'a> AudioVaeStage<'a> {
    pub fn new(model: &'a AudioVaeDecoder<'a>) -> Self {
        Self {
            model,
            state: model.new_stream_state(),
        }
    }
}

impl StreamingDecoder<[f32]> for AudioVaeStage<'_> {
    fn backend(&self) -> &'static str {
        "cpu"
    }
    fn reset(&mut self) {
        self.state.reset();
    }
    fn decode(
        &mut self,
        input: &[f32],
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        let width = self.model.latent_dim;
        if width == 0 || !input.len().is_multiple_of(width) {
            return Err(TtsError::InvalidArgument(
                "incomplete AudioVAE latent frame".into(),
            ));
        }
        self.model
            .decode_chunk_stateful(pool, &mut self.state, input, input.len() / width, cancel)
    }
}

/// Validate the contract before passing a block to the resampler or sink.
pub(crate) struct DecoderSession<'a, I: ?Sized> {
    inner: Box<dyn StreamingDecoder<I> + 'a>,
    samples_per_frame: usize,
    timer: super::profile::StageTimer,
}

impl<'a, I: ?Sized + 'static> DecoderSession<'a, I> {
    pub(crate) fn new(
        factory: Option<&DecoderFactory<I>>,
        cpu: impl FnOnce() -> Box<dyn StreamingDecoder<I> + 'a>,
        samples_per_frame: usize,
        stage: super::profile::Stage,
    ) -> Result<Self, TtsError> {
        let inner: Box<dyn StreamingDecoder<I> + 'a> = match factory {
            Some(create) => create()?,
            None => cpu(),
        };
        let timer = super::profile::StageTimer::new(stage, inner.backend());
        Ok(Self {
            inner,
            samples_per_frame,
            timer,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.inner.reset();
    }

    pub(crate) fn decode(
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
        let pcm = self
            .timer
            .measure(|| self.inner.decode(input, pool, cancel))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::profile::Stage;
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
        let factory: DecoderFactory<[f32]> = Arc::new(|| Ok(Box::new(TestSession(0.0))));
        let make = || {
            DecoderSession::new(
                Some(&factory),
                || panic!("unexpected CPU bind"),
                1,
                Stage::AudioVae,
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
}
