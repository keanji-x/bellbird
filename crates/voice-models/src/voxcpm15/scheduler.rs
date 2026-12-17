//! One reader supplies wall-time feedback. Only the producer decides the next width.
use std::sync::Mutex;
use std::time::Instant;

pub(super) const MAX_WINDOW: usize = 8;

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

pub(super) fn free_slot(width: usize, active: &[usize]) -> Result<usize, voice_contract::TtsError> {
    (0..width)
        .find(|slot| !active.contains(slot))
        .ok_or_else(|| voice_contract::TtsError::Internal("no free batch slot".into()))
}

impl WavePlanner {
    /// Fill only vacant lanes of an already running B4. Bound the distance
    /// from the oldest live segment, not the size of the reader request.
    pub(super) fn can_refill(
        &self,
        width: usize,
        distance: usize,
        candidate: &str,
        runway: Option<f64>,
    ) -> bool {
        width == 4
            && distance < MAX_WINDOW
            && runway.is_some_and(|seconds| self.fits(candidate.chars().count(), seconds))
    }

    fn fits(&self, chars: usize, seconds: f64) -> bool {
        // Leave two seconds for prefill, delivery jitter and imperfect length estimates.
        seconds >= (2.0 + self.seconds_per_char * chars as f64).max(12.0)
    }

    pub(super) fn choose(&self, text: &[String], limit: usize, runway: Option<f64>) -> usize {
        let available = limit.min(text.len());
        let Some(seconds) = runway else {
            return available;
        };
        if available < limit || limit <= 1 {
            return 1;
        }
        let longest = Self::longest(&text[..available]);
        if self.fits(longest, seconds) {
            available
        } else {
            1
        }
    }

    pub(super) fn observe(&mut self, text: &[String], elapsed: f64) {
        if text.len() < 2 {
            return;
        }
        // Account for each admission group once, including a partial tail.
        let chars: usize = text.chunks(4).map(Self::longest).sum();
        let measured = elapsed / chars as f64;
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

    #[test]
    fn refill_requires_a_free_lane_and_live_headroom() {
        let planner = WavePlanner::default();
        assert!(planner.can_refill(4, 7, "正常", Some(35.)));
        assert!(!planner.can_refill(4, 8, "正常", Some(35.)));
        assert!(!planner.can_refill(4, 4, "正常", None));
        assert!(!planner.can_refill(4, 4, "正常", Some(1.)));
        assert!(!planner.can_refill(4, 4, &"长".repeat(80), Some(35.)));
        assert!(!planner.can_refill(1, 1, "正常", Some(35.)));
        assert_eq!(free_slot(4, &[0, 2, 3]), Ok(1));
        assert_eq!(free_slot(4, &[3, 1, 2]), Ok(0));
        assert!(free_slot(4, &[0, 1, 2, 3]).is_err());
    }

    // Recorded per-segment lengths from the v79 nine- and eighteen-item runs.
    // Count graph calls, not elapsed time. Fresh rows run nine evaluations,
    // steady rows five, even when they share a language-model step.
    #[test]
    fn replay_onset_and_steady_rows_on_existing_graphs() {
        let lengths = [
            9, 15, 8, 22, 10, 13, 22, 10, 11, 8, 12, 11, 22, 11, 12, 11, 11, 10,
        ];
        for (count, expected) in [(9, (37, 274)), (18, (62, 534))] {
            let planner = WavePlanner::default();
            let mut owners = [0; 4];
            let mut active: Vec<usize> = Vec::new();
            let mut progress = [0; 18];
            let (mut next, mut rounds, mut calls) = (0, 0, 0);
            while next < count || !active.is_empty() {
                while next < count && active.len() < 4 {
                    if let Some(&first) = active.first() {
                        if !planner.can_refill(4, next - owners[first], "测试", Some(35.)) {
                            break;
                        }
                    }
                    let slot = free_slot(4, &active).unwrap();
                    owners[slot] = next;
                    active.push(slot);
                    next += 1;
                }
                rounds += 1;
                let mut previous = None;
                active.retain(|&slot| {
                    let id = owners[slot];
                    let steps =
                        super::super::effective_patch_diffusion_steps(progress[id], 6, false);
                    if previous != Some(steps) {
                        calls += steps - 1;
                        previous = Some(steps);
                    }
                    progress[id] += 1;
                    progress[id] < lengths[id]
                });
            }
            assert_eq!(progress[..count], lengths[..count]);
            assert_eq!((rounds, calls), expected);
        }
    }
}
