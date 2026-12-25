//! Shared thermal thread limits. The model owns its current per-request KV state.
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use crate::accel::PerfHint;
use voice_contract::ThermalLevel;
use voice_hal::adpf::{self, ThermalHeadroom};
use voice_hal::{pin_current_thread_to_mask, ClusterRole, ClusterThreadPool, DeviceProfile};

pub const THERMAL_COOLDOWN: Duration = Duration::from_secs(10);
pub const THERMAL_RECOVERY_HEADROOM: f32 = 0.90;

/// Fuse host-reported thermal status with Android's native `AThermal_getCurrentThermalStatus`
/// (taking `max`) so CLI/standalone runs without a Java listener still observe thermal pressure.
pub fn effective_thermal_level(status: &AtomicU8) -> ThermalLevel {
    let host = ThermalLevel::from(status.load(Ordering::Acquire));
    adpf::query_thermal_status()
        .map(ThermalLevel::from)
        .map_or(host, |native| host.max(native))
}

/// Thermal policy decision produced by [`ThermalGovernor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThermalDecision {
    pub level: ThermalLevel,
    /// Raw ADPF headroom severe flag (`headroom >= 0.95`, without hysteresis).
    pub headroom_hot: bool,
    /// Active thermal protection with 10 s cooling hysteresis (for `PerfHint::Eco`).
    pub hot_eco: bool,
    /// Proactive Eco hint (`hot_eco || headroom >= 0.80`).
    pub prefer_eco: bool,
}

/// Stateful thermal hysteresis governor shared across model pipelines.
#[derive(Debug, Default, Clone)]
pub struct ThermalGovernor {
    hot_eco: bool,
    last_hot: Option<Instant>,
}

impl ThermalGovernor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Deterministically advance the hysteresis state machine.
    pub fn update(
        &mut self,
        level: ThermalLevel,
        headroom: Option<ThermalHeadroom>,
        now: Instant,
    ) -> ThermalDecision {
        let headroom_hot = headroom.is_some_and(|h| h.is_hot());
        let raw_hot = level >= ThermalLevel::Moderate || headroom_hot;
        if raw_hot {
            self.hot_eco = true;
            self.last_hot = Some(self.last_hot.map_or(now, |prev| prev.max(now)));
        } else if self.hot_eco {
            let cooled = self
                .last_hot
                .is_some_and(|hot| now.saturating_duration_since(hot) >= THERMAL_COOLDOWN);
            let headroom_ok = headroom.is_none_or(|h| h.value < THERMAL_RECOVERY_HEADROOM);
            if cooled && headroom_ok {
                self.hot_eco = false;
            }
        }
        let prefer_eco = self.hot_eco || headroom.is_some_and(|h| h.should_prefer_eco());
        ThermalDecision {
            level,
            headroom_hot,
            hot_eco: self.hot_eco,
            prefer_eco,
        }
    }

    /// Deterministically resolve a per-frame [`PerfHint`] using the hysteresis state machine.
    pub fn resolve_perf_hint(
        &mut self,
        base: PerfHint,
        level: ThermalLevel,
        headroom: Option<ThermalHeadroom>,
        now: Instant,
    ) -> PerfHint {
        apply_perf_hint(base, self.update(level, headroom, now))
    }

    /// Sample host + native thermal status and ADPF headroom at `Instant::now()` for a [`PerfHint`].
    pub fn sample_perf_hint(&mut self, status: &AtomicU8, base: PerfHint) -> PerfHint {
        apply_perf_hint(base, self.sample(status))
    }

    /// Sample host + native thermal status and ADPF headroom at `Instant::now()`.
    pub fn sample(&mut self, status: &AtomicU8) -> ThermalDecision {
        self.sample_with_floor(status, ThermalLevel::None)
    }

    /// Sample thermal signals while enforcing a request-level floor (`min_level`).
    pub fn sample_with_floor(
        &mut self,
        status: &AtomicU8,
        min_level: ThermalLevel,
    ) -> ThermalDecision {
        let level = effective_thermal_level(status).max(min_level);
        let headroom = adpf::query_thermal_headroom(10);
        self.update(level, headroom, Instant::now())
    }
}

/// Select dedicated non-overlapping cores from `perf_mask` outside `busy_cores`.
///
/// When cool (`< Severe`), assigns up to `max_override.unwrap_or(2).clamp(1, 2)` idle cores;
/// scales down to 1 core on `Severe`/`Critical`, falling back to the first core in `perf_mask`
/// if all cores are busy (never stealing cores outside `perf_mask`).
pub fn plan_non_overlapping_cores(
    perf_mask: &[usize],
    busy_cores: &[usize],
    level: ThermalLevel,
    max_override: Option<usize>,
) -> Vec<usize> {
    let target = if level >= ThermalLevel::Severe {
        1
    } else {
        max_override.unwrap_or(2).clamp(1, 2)
    };
    let idle: Vec<usize> = perf_mask
        .iter()
        .copied()
        .filter(|core| !busy_cores.contains(core))
        .take(target)
        .collect();
    if !idle.is_empty() {
        idle
    } else {
        perf_mask.iter().copied().take(1).collect()
    }
}

/// Convert native-rate sample count into duration in milliseconds (`0.0` for zero sample rate).
pub fn native_audio_ms(native_samples: u64, native_sample_rate_hz: u32) -> f64 {
    if native_sample_rate_hz == 0 {
        0.0
    } else {
        (native_samples as f64) * 1000.0 / (native_sample_rate_hz as f64)
    }
}

/// Compute real-time factor `wall_ms / audio_ms`, returning `0.0` for non-positive/non-finite inputs.
pub fn compute_rtf(wall_ms: f64, audio_ms: f64) -> f64 {
    if wall_ms.is_finite() && audio_ms.is_finite() && wall_ms >= 0.0 && audio_ms > 0.0 {
        wall_ms / audio_ms
    } else {
        0.0
    }
}

/// Maximum worker threads permitted for a thermal state (and optional ADPF hot headroom signal).
pub fn thermal_max_threads(level: ThermalLevel, hot: bool) -> usize {
    if hot || level >= ThermalLevel::Severe {
        2
    } else if level == ThermalLevel::Moderate {
        4
    } else {
        8
    }
}

/// Select thermal-adaptive AR thread count for a specific batch size.
///
/// On SM8750 (2×Prime + 6×Perf):
/// - `batch_size == 1`: up to 6 Perf cores (fastest GEMV for S1 low-TTFA streaming).
/// - `batch_size >= 2`: capped at **4 Perf cores** (empirical M2 L2 sweet spot for `i8mm` TinyGEMM).
pub fn select_ar_threads_for_batch(
    profile: &DeviceProfile,
    thermal: ThermalLevel,
    batch_size: usize,
) -> usize {
    let avail = profile.ar_worker_cores_for_batch(batch_size).len().max(1);
    let batch_cap = if batch_size >= 2 { 4 } else { 6 };
    avail.clamp(1, batch_cap.min(thermal_max_threads(thermal, false)))
}

/// Select thermal-adaptive thread counts `(ar_threads, vocoder_threads)` for the current device.
pub fn select_thermal_threads(profile: &DeviceProfile, thermal: ThermalLevel) -> (usize, usize) {
    let ar = select_ar_threads_for_batch(profile, thermal, 1);
    let voc_avail = profile.vocoder_worker_cores().len().max(1);
    let voc_cap = match thermal {
        ThermalLevel::None | ThermalLevel::Light => 4,
        ThermalLevel::Moderate => 2,
        ThermalLevel::Severe | ThermalLevel::Critical => 1,
    };
    (ar, voc_avail.clamp(1, voc_cap))
}

/// Apply hysteresis thermal protection to a base [`PerfHint`].
#[inline]
pub fn apply_perf_hint(base: PerfHint, decision: ThermalDecision) -> PerfHint {
    if decision.hot_eco {
        PerfHint::Eco
    } else {
        base
    }
}

/// Sample host + native thermal status and ADPF headroom outside any governor mutex,
/// then briefly lock `governor` (if provided) solely to run [`ThermalGovernor::update`].
pub fn sample_shared_with_floor(
    governor: Option<&Mutex<ThermalGovernor>>,
    status: Option<&AtomicU8>,
    min_level: ThermalLevel,
) -> Option<ThermalDecision> {
    let s = status?;
    let level = effective_thermal_level(s).max(min_level);
    let headroom = adpf::query_thermal_headroom(10);
    let now = Instant::now();
    let decision = match governor {
        Some(g) => g
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .update(level, headroom, now),
        None => ThermalGovernor::new().update(level, headroom, now),
    };
    Some(decision)
}

/// Sample thermal policy for a per-frame [`PerfHint`], reusing a shared governor when provided.
pub fn sample_perf_hint_shared(
    governor: Option<&Mutex<ThermalGovernor>>,
    status: Option<&AtomicU8>,
    base: PerfHint,
) -> PerfHint {
    sample_shared_with_floor(governor, status, ThermalLevel::None)
        .map_or(base, |d| apply_perf_hint(base, d))
}

/// Select a cooler pool for an already-sampled thermal `level` without discarding KV state.
pub fn frame_pool_for_level<'p>(
    original: &'p ClusterThreadPool,
    limited: &'p mut Option<ClusterThreadPool>,
    level: Option<ThermalLevel>,
) -> &'p ClusterThreadPool {
    let Some(level) = level else {
        return original;
    };
    if level < ThermalLevel::Moderate {
        return original;
    }
    let limit = thermal_max_threads(level, false);
    let active_cores = original.active_core_ids();
    let effective_threads = original.num_threads().min(active_cores.len().max(1));
    if effective_threads <= limit {
        return original;
    }
    let target_cores: Vec<usize> = active_cores.into_iter().take(limit).collect();
    if target_cores.is_empty() {
        return original;
    }
    if limited
        .as_ref()
        .is_none_or(|p| p.core_ids() != target_cores.as_slice())
    {
        *limited = Some(ClusterThreadPool::with_cores(original.role(), target_cores));
    }
    limited.as_ref().unwrap()
}

/// A cooler pool can replace the frame computation without discarding the current KV cache.
/// The original pool remains idle until the sentence/batch ends or pressure subsides.
pub fn frame_pool<'p>(
    original: &'p ClusterThreadPool,
    limited: &'p mut Option<ClusterThreadPool>,
    status: Option<&AtomicU8>,
) -> &'p ClusterThreadPool {
    frame_pool_for_level(original, limited, status.map(effective_thermal_level))
}

/// Re-evaluate both role and budget for every chunk, including chunks after takeover.
pub fn refresh_vocoder_pool(
    pool: &mut ClusterThreadPool,
    profile: &DeviceProfile,
    level: ThermalLevel,
    ar_done: bool,
    eco: bool,
    requested: Option<usize>,
) {
    let (_, voc_limit) = select_thermal_threads(profile, level);
    let (role, threads) = if ar_done && requested.is_none() && level < ThermalLevel::Moderate {
        let role = if eco || level >= ThermalLevel::Light {
            ClusterRole::PerfSteady
        } else {
            ClusterRole::AllNonLittle
        };
        let n = if role == ClusterRole::PerfSteady {
            profile.steady_perf_cores().len()
        } else {
            profile.all_non_little_cores().len()
        };
        if n > voc_limit {
            (role, n)
        } else {
            (ClusterRole::VocoderAsync, voc_limit)
        }
    } else {
        (
            ClusterRole::VocoderAsync,
            requested.unwrap_or(voc_limit).clamp(1, voc_limit),
        )
    };
    if pool.role() != role || pool.num_threads() != threads {
        *pool = ClusterThreadPool::for_role(profile, role, Some(threads));
        let _ = pin_current_thread_to_mask(pool.core_ids());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_pool_respects_live_affinity_mask_after_update() {
        let orig = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3, 4, 5]);
        // Shift live cooperative mask away from cores 0..1 (e.g. core_ctl / cpuset change).
        orig.update_affinity_mask(&[2, 3, 4, 5]);
        assert_eq!(orig.active_core_ids(), vec![2, 3, 4, 5]);

        let mut limited = None;
        let severe = AtomicU8::new(ThermalLevel::Severe as u8);
        let active = frame_pool(&orig, &mut limited, Some(&severe));
        assert_eq!(active.core_ids(), &[2, 3]);

        // Shrinking live mask down to 2 cores means original already satisfies Severe (limit=2).
        orig.update_affinity_mask(&[4, 5]);
        let mut limited2 = None;
        let reused = frame_pool(&orig, &mut limited2, Some(&severe));
        assert_eq!(reused.active_core_ids(), vec![4, 5]);
        assert!(limited2.is_none());
    }

    #[test]
    fn effective_thermal_level_reads_host_status() {
        let s = AtomicU8::new(ThermalLevel::Light as u8);
        assert!(effective_thermal_level(&s) >= ThermalLevel::Light);
        s.store(ThermalLevel::Severe as u8, Ordering::Release);
        assert!(effective_thermal_level(&s) >= ThermalLevel::Severe);
    }

    #[test]
    fn thermal_governor_hysteresis_and_missing_signal_safety() {
        let t0 = Instant::now();
        let mut gov = ThermalGovernor::new();

        // Missing native signals while cool must never lock Eco.
        assert_eq!(
            gov.update(ThermalLevel::None, None, t0),
            ThermalDecision {
                level: ThermalLevel::None,
                headroom_hot: false,
                hot_eco: false,
                prefer_eco: false,
            }
        );

        // Early warning (0.80) sets prefer_eco without latching hot_eco.
        let warn = Some(ThermalHeadroom { value: 0.80 });
        assert_eq!(
            gov.update(ThermalLevel::Light, warn, t0 + Duration::from_secs(1)),
            ThermalDecision {
                level: ThermalLevel::Light,
                headroom_hot: false,
                hot_eco: false,
                prefer_eco: true,
            }
        );

        // Moderate level immediately latches hot_eco without setting headroom_hot.
        let hot_at = t0 + Duration::from_secs(2);
        assert_eq!(
            gov.update(ThermalLevel::Moderate, None, hot_at),
            ThermalDecision {
                level: ThermalLevel::Moderate,
                headroom_hot: false,
                hot_eco: true,
                prefer_eco: true,
            }
        );

        // Within 10s cooldown, hot_eco remains latched even when cool and headroom is None.
        assert!(gov.update(ThermalLevel::None, None, hot_at + Duration::from_secs(9)).hot_eco);

        // After 10s, headroom 0.92 (>= 0.90) keeps hot_eco latched.
        let at_10s = hot_at + THERMAL_COOLDOWN;
        assert!(gov.update(ThermalLevel::None, Some(ThermalHeadroom { value: 0.92 }), at_10s).hot_eco);

        // Headroom 0.89 (< 0.90) after 10s clears hot_eco while keeping prefer_eco (>= 0.80).
        let cooling = gov.update(ThermalLevel::None, Some(ThermalHeadroom { value: 0.89 }), at_10s);
        assert!(!cooling.hot_eco);
        assert!(cooling.prefer_eco);

        // Headroom None after clearing keeps both false.
        let cool = gov.update(ThermalLevel::None, None, at_10s + Duration::from_secs(1));
        assert!(!cool.hot_eco && !cool.prefer_eco);

        // Re-entering hot via headroom >= 0.95 sets headroom_hot and resets cooldown timer.
        let h_at = at_10s + Duration::from_secs(2);
        let h_dec = gov.update(ThermalLevel::None, Some(ThermalHeadroom { value: 0.95 }), h_at);
        assert!(h_dec.headroom_hot && h_dec.hot_eco && h_dec.prefer_eco);
        let rehit = h_at + Duration::from_secs(5);
        assert!(gov.update(ThermalLevel::None, Some(ThermalHeadroom { value: 0.96 }), rehit).hot_eco);
        assert!(gov.update(ThermalLevel::None, None, h_at + THERMAL_COOLDOWN).hot_eco);
        let cleared = gov.update(ThermalLevel::None, None, rehit + THERMAL_COOLDOWN);
        assert!(!cleared.hot_eco && !cleared.prefer_eco);

        // Non-finite headroom cannot clear an active hot_eco latch.
        let n_at = rehit + THERMAL_COOLDOWN + Duration::from_secs(1);
        assert!(gov.update(ThermalLevel::Severe, None, n_at).hot_eco);
        assert!(gov.update(ThermalLevel::None, Some(ThermalHeadroom { value: f32::NAN }), n_at + THERMAL_COOLDOWN).hot_eco);
    }

    #[test]
    fn plan_non_overlapping_cores_and_audio_rtf_helpers() {
        assert_eq!(plan_non_overlapping_cores(&[0, 1, 2, 3, 4, 5], &[0], ThermalLevel::None, None), vec![1, 2]);
        assert_eq!(plan_non_overlapping_cores(&[0, 1, 2, 3, 4, 5], &[0], ThermalLevel::Severe, None), vec![1]);
        assert_eq!(plan_non_overlapping_cores(&[0, 1, 2, 3, 4, 5], &[0], ThermalLevel::None, Some(1)), vec![1]);
        assert_eq!(plan_non_overlapping_cores(&[2, 3], &[2, 3], ThermalLevel::None, None), vec![2]);
        assert!(plan_non_overlapping_cores(&[], &[], ThermalLevel::None, None).is_empty());

        assert_eq!(native_audio_ms(44_100, 44_100), 1000.0);
        assert_eq!(native_audio_ms(24_000, 0), 0.0);
        assert_eq!(compute_rtf(500.0, 1000.0), 0.5);
        for (w, a) in [(500.0, 0.0), (f64::NAN, 100.0), (100.0, f64::INFINITY), (-1.0, 100.0)] {
            assert_eq!(compute_rtf(w, a), 0.0);
        }
    }

    #[test]
    fn resolve_perf_hint_and_shared_governor_preserve_cooldown_across_calls() {
        let t0 = Instant::now();
        let mut gov = ThermalGovernor::new();
        assert_eq!(gov.resolve_perf_hint(PerfHint::Sustained, ThermalLevel::None, None, t0), PerfHint::Sustained);
        assert_eq!(gov.resolve_perf_hint(PerfHint::Sustained, ThermalLevel::Moderate, None, t0 + Duration::from_secs(1)), PerfHint::Eco);
        assert_eq!(gov.resolve_perf_hint(PerfHint::Sustained, ThermalLevel::Light, None, t0 + Duration::from_secs(2)), PerfHint::Eco);
        assert_eq!(gov.resolve_perf_hint(PerfHint::Sustained, ThermalLevel::Light, None, t0 + Duration::from_secs(11)), PerfHint::Sustained);

        let shared = Mutex::new(ThermalGovernor::new());
        assert_eq!(sample_perf_hint_shared(Some(&shared), None, PerfHint::Sustained), PerfHint::Sustained);
        let status = AtomicU8::new(ThermalLevel::Moderate as u8);
        assert_eq!(sample_perf_hint_shared(Some(&shared), Some(&status), PerfHint::Sustained), PerfHint::Eco);
        // Immediate second request on the same pipeline sees Light but stays Eco within 10s cooldown.
        status.store(ThermalLevel::Light as u8, Ordering::Release);
        assert_eq!(sample_perf_hint_shared(Some(&shared), Some(&status), PerfHint::Sustained), PerfHint::Eco);

        // Out-of-order older hot timestamp must not rewind an existing newer last_hot.
        let mut ooo = ThermalGovernor::new();
        let t1 = t0 + Duration::from_secs(4);
        assert!(ooo.update(ThermalLevel::Moderate, None, t1).hot_eco);
        assert!(ooo.update(ThermalLevel::Moderate, None, t0).hot_eco);
        assert!(ooo.update(ThermalLevel::Light, None, t0 + THERMAL_COOLDOWN).hot_eco);
        assert!(!ooo.update(ThermalLevel::Light, None, t1 + THERMAL_COOLDOWN).hot_eco);
    }
}
