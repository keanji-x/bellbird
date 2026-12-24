//! One reader supplies wall-time feedback. Only the producer decides the next width.
pub(crate) mod stream;
use std::sync::Mutex;
use std::time::Instant;

#[derive(Default)]
pub(super) struct PlaybackRunway(Mutex<Option<(Instant, f64)>>);

impl PlaybackRunway {
    pub(super) fn report(&self, seconds: f64) {
        // A paused client reports infinity. Don't speculate beyond the bounded output queues.
        let seconds = if seconds.is_finite() {
            seconds.max(0.0)
        } else {
            0.0
        };
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), seconds));
    }

    pub(super) fn remaining(&self) -> Option<f64> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .map(|(at, secs)| (secs - at.elapsed().as_secs_f64()).max(0.0))
    }
}

/// The longest lane sets the completion time. Budget the entire wave without
/// counting any latent patches that haven't yet reached the playback pipe.
pub(super) struct WavePlanner {
    seconds_per_char: f64,
}

impl Default for WavePlanner {
    fn default() -> Self {
        // Conservative initial estimate for 18-20 character sentences on v79.
        Self {
            seconds_per_char: 0.75,
        }
    }
}

impl WavePlanner {
    pub(super) fn choose(&self, text: &[String], limit: usize, runway: Option<f64>) -> usize {
        let available = limit.min(text.len());
        let Some(seconds) = runway else {
            return available;
        };
        if available < limit || limit <= 1 {
            return 1;
        }
        let longest = Self::longest(&text[..available]);
        // Leave two seconds for prefill, delivery jitter and imperfect length estimates.
        let required = (2.0 + self.seconds_per_char * longest as f64).max(12.0);
        if seconds >= required {
            available
        } else {
            1
        }
    }

    pub(super) fn observe(&mut self, text: &[String], elapsed: f64) {
        if text.len() < 2 {
            return;
        }
        let measured = elapsed / Self::longest(text) as f64;
        // React immediately to slower waves, decay conservatively after faster ones.
        self.seconds_per_char = measured
            .max(0.8 * self.seconds_per_char + 0.2 * measured)
            .max(0.5);
    }

    fn longest(text: &[String]) -> usize {
        text.iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(1)
            .max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choose_each_wave_from_playable_audio_only() {
        let mut planner = WavePlanner::default();
        let mut texts = vec!["音".repeat(20); 12];
        assert_eq!(planner.choose(&texts, 4, Some(7.2)), 1);
        assert_eq!(planner.choose(&texts, 4, Some(18.0)), 4);
        assert_eq!(planner.choose(&texts[4..], 4, Some(19.0)), 4);
        assert_eq!(planner.choose(&texts[8..], 4, Some(3.0)), 1);
        assert_eq!(planner.choose(&texts[9..], 4, Some(40.0)), 1);
        assert_eq!(planner.choose(&texts[9..], 4, None), 3);
        planner.observe(&texts[..4], 24.0);
        assert_eq!(planner.choose(&texts, 4, Some(18.0)), 1);
        texts[2] = "长".repeat(90);
        assert_eq!(planner.choose(&texts, 4, Some(40.0)), 1);
    }

    #[test]
    fn feedback_expires_and_pause_does_not_enable_speculation() {
        let fb = PlaybackRunway::default();
        assert_eq!(fb.remaining(), None);
        fb.report(f64::INFINITY);
        assert_eq!(fb.remaining(), Some(0.0));
        fb.0.lock()
            .unwrap()
            .replace((Instant::now() - std::time::Duration::from_secs(20), 18.0));
        assert_eq!(fb.remaining(), Some(0.0));
    }
}
