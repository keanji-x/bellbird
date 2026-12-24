//! Streaming policy shared by single-sentence and batch workers.
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use voice_contract::ThermalLevel;
use voice_hal::{
    pin_current_thread_to_mask, thread_pool::current_thread_affinity, ClusterKind, ClusterRole,
    ClusterThreadPool, DeviceProfile, ThermalHeadroom,
};
use voice_runtime::accel::{ExecutionProfile, PerfHint};
use voice_runtime::{diagnostics, thermal};

fn parse_bool_env(name: &str) -> bool {
    voice_runtime::parse_bool_flag(std::env::var(name).ok().as_deref()).unwrap_or(false)
}

fn htp_vocoder_threads_override() -> Option<usize> {
    std::env::var("VOICE_VOX_HTP_VOC_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 2))
}

/// Select dedicated non-overlapping Perf-cluster cores for AudioVAE under HTP offload.
///
/// - When cool (`< Severe`) and at least 2 idle Perf cores remain outside `ar_core_ids`,
///   assigns up to 2 idle Perf cores (measured -33% to -37% AudioVAE time on SM8950/V85).
/// - Scales down to 1 core on `ThermalLevel::Severe`/`Critical` or smaller Perf clusters,
///   sharing one slot only when the entire candidate set is busy.
pub(crate) fn select_htp_vocoder_cores(
    perf_mask: &[usize],
    ar_core_ids: &[usize],
    lvl: ThermalLevel,
    max_override: Option<usize>,
) -> Vec<usize> {
    let target = if lvl >= ThermalLevel::Severe {
        1
    } else {
        max_override.unwrap_or(2).clamp(1, 2)
    };
    let idle: Vec<usize> = perf_mask
        .iter()
        .copied()
        .filter(|core| !ar_core_ids.contains(core))
        .take(target)
        .collect();
    if !idle.is_empty() {
        idle
    } else {
        perf_mask.iter().copied().take(1).collect()
    }
}

/// Elevate `Balanced` to `Sustained` when cool (`< Moderate`, `!headroom_hot`) and playback
/// speed exceeds `1.15x` to eliminate underruns without incurring unnecessary heat at `1.0x`.
/// Under warm thermal (`>= Moderate`) or hot ADPF headroom (`>= 0.95`), always step down to
/// `PerfHint::Eco` so hot devices never get upgraded to `Sustained`.
pub(crate) fn select_stream_perf_hint(
    uses_accel: bool,
    base_hint: PerfHint,
    speech_rate: f32,
    lvl: ThermalLevel,
    headroom_hot: bool,
    rate_adapt_enabled: bool,
) -> PerfHint {
    if !uses_accel {
        return PerfHint::from_thermal(lvl);
    }
    if lvl >= ThermalLevel::Moderate || headroom_hot {
        return PerfHint::Eco;
    }
    if rate_adapt_enabled && speech_rate > 1.15 && base_hint == PerfHint::Balanced {
        PerfHint::Sustained
    } else {
        base_hint
    }
}

/// First cold sentence only. The steady hint is restored after startup.
pub(crate) fn select_prefill_perf_hint(
    uses_accel: bool,
    decode_hint: PerfHint,
    lvl: ThermalLevel,
    headroom_hot: bool,
    pulse_enabled: bool,
) -> Option<PerfHint> {
    if uses_accel
        && pulse_enabled
        && lvl == ThermalLevel::None
        && !headroom_hot
        && decode_hint == PerfHint::Balanced
    {
        Some(PerfHint::Sustained)
    } else {
        None
    }
}

/// QNN and LiteRT both use the PCM watchdog. Only an authorized SM8950
/// running the VoxCPM2 FullAccel path has been timed for the two boosts.
#[derive(Clone, Copy)]
pub(crate) struct StreamPolicy {
    exec: ExecutionProfile,
    pub(crate) tuned: bool,
    voc_limit: usize,
}

impl StreamPolicy {
    pub(crate) fn new(profile: &DeviceProfile, exec: ExecutionProfile, is_v2: bool) -> Self {
        let qnn = exec.target().is_some_and(|t| {
            t.backend_id() == "qnn"
                && profile
                    .npu
                    .auth_policy
                    .authorize_backend("qnn", profile.npu.fast_rpc_accessible, Some(t.as_str()))
                    .is_ok()
        });
        let tuned = is_v2
            && exec.offloads_lm()
            && exec
                .target()
                .is_some_and(|t| profile.npu.supports_sm8950_tuning(t.as_str()));
        Self {
            exec,
            tuned,
            voc_limit: if qnn {
                htp_vocoder_threads_override().unwrap_or(2)
            } else {
                1
            },
        }
    }

    pub(crate) fn requested_hint(&self, base: PerfHint, rate: f32) -> PerfHint {
        select_stream_perf_hint(
            self.exec.uses_accel(),
            base,
            rate,
            ThermalLevel::None,
            false,
            self.tuned && !parse_bool_env("VOICE_VOX_DISABLE_RATE_ADAPT"),
        )
    }

    pub(crate) fn hints(
        self,
        base: PerfHint,
        rate: f32,
        level: ThermalLevel,
        first: bool,
        heat: &mut ThermalBackoff,
    ) -> (PerfHint, Option<PerfHint>) {
        let hot = self.exec.uses_accel() && heat.sample(level);
        let decode = if !self.exec.uses_accel() {
            PerfHint::from_thermal(level)
        } else if hot {
            PerfHint::Eco
        } else {
            self.requested_hint(base, rate)
        };
        let prefill = select_prefill_perf_hint(
            self.tuned,
            base,
            level,
            hot,
            first && !parse_bool_env("VOICE_VOX_DISABLE_PREFILL_PULSE"),
        )
        .map(|pulse| {
            // On the automatic fast path, pay for the short Sonic startup
            // buffer with a first-prefill-only boost. Never raise manual hints.
            if decode == PerfHint::Sustained {
                PerfHint::Burst
            } else {
                pulse
            }
        });
        heat.startup = prefill;
        (decode, prefill)
    }
}

/// The CLI has no Java thermal listener and supplies a zero initial status.
/// Keep any stricter battery/OS warning sent by the host.
pub(crate) fn current_level(status: &AtomicU8) -> ThermalLevel {
    let level = ThermalLevel::from(status.load(Ordering::Acquire));
    #[cfg(target_os = "android")]
    let level = level.max(
        voice_hal::adpf::query_thermal_status()
            .map(ThermalLevel::from)
            .unwrap_or(ThermalLevel::None),
    );
    level
}

/// Require one ADPF sampling interval of cooling before leaving Eco. A valid
/// system level remains sufficient when ADPF returns no fresh prediction.
#[derive(Default)]
pub(crate) struct ThermalBackoff {
    last_hot: Option<Instant>,
    startup: Option<PerfHint>,
}

impl ThermalBackoff {
    fn update(
        &mut self,
        level: Option<ThermalLevel>,
        headroom: Option<ThermalHeadroom>,
        now: Instant,
    ) -> bool {
        if level.is_some_and(|l| l >= ThermalLevel::Moderate)
            || headroom.is_some_and(|h| h.is_hot())
            || (level.is_none() && headroom.is_none())
        {
            self.last_hot = Some(now);
        } else if self
            .last_hot
            .is_some_and(|hot| now.duration_since(hot) >= Duration::from_secs(10))
            && headroom.is_none_or(|h| h.value < 0.90)
        {
            self.last_hot = None;
        }
        self.last_hot.is_some()
    }

    fn sample(&mut self, level: ThermalLevel) -> bool {
        // On Android, a zero without either native reading may be an
        // uninitialized listener. Use Eco until an actual sample arrives.
        #[cfg(target_os = "android")]
        let known =
            level != ThermalLevel::None || voice_hal::adpf::query_thermal_status().is_some();
        #[cfg(not(target_os = "android"))]
        let known = true;
        self.update(
            known.then_some(level),
            voice_hal::query_thermal_headroom(10),
            Instant::now(),
        )
    }

    // The first two patches determine the initial PCM reserve. Recheck
    // heat at each step and use the steady hint for the rest of the stream.
    pub(crate) fn decode_hint(
        &mut self,
        steady: PerfHint,
        step: usize,
        status: Option<&AtomicU8>,
    ) -> PerfHint {
        let hint = match (step, steady, self.startup) {
            (0..=1, PerfHint::Balanced, Some(PerfHint::Sustained)) => PerfHint::Sustained,
            (0..=1, PerfHint::Sustained, Some(PerfHint::Burst)) => PerfHint::Burst,
            _ => steady,
        };
        self.limit(hint, status)
    }

    pub(crate) fn limit(&mut self, hint: PerfHint, status: Option<&AtomicU8>) -> PerfHint {
        if status.is_some_and(|s| self.sample(current_level(s))) {
            PerfHint::Eco
        } else {
            hint
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct CorePlan {
    ar: Vec<usize>,
    voc: Vec<usize>,
}

impl CorePlan {
    fn for_mask(
        profile: &DeviceProfile,
        policy: StreamPolicy,
        mask: &[usize],
        level: ThermalLevel,
        batch: bool,
    ) -> Self {
        let count = if policy.exec.offloads_lm() && !batch {
            1
        } else {
            thermal::select_ar_threads_for_batch(profile, level, if batch { 4 } else { 2 })
        };
        // Prefer sharing one slot over dropping an AR worker when the mask is
        // saturated. Keep spare Prime/Little slots single-threaded.
        let ar: Vec<_> = mask.iter().copied().take(count).collect();
        let mut plan = Self {
            ar,
            voc: Vec::new(),
        };
        plan.select_vocoder(profile, policy, mask, level);
        plan
    }

    fn select_vocoder(
        &mut self,
        profile: &DeviceProfile,
        policy: StreamPolicy,
        mask: &[usize],
        level: ThermalLevel,
    ) {
        let perf: Vec<_> = mask
            .iter()
            .copied()
            .filter(|id| {
                profile.clusters.iter().any(|cluster| {
                    matches!(cluster.kind, ClusterKind::Perf | ClusterKind::Uniform)
                        && cluster.core_ids.contains(id)
                })
            })
            .collect();
        let idle_perf = perf.iter().any(|c| !self.ar.contains(c));
        let idle_other = mask.iter().any(|c| !self.ar.contains(c));
        let (candidates, cap) = if idle_perf || (!idle_other && !perf.is_empty()) {
            (perf.as_slice(), policy.voc_limit)
        } else {
            (mask, 1)
        };
        self.voc = select_htp_vocoder_cores(candidates, &self.ar, level, Some(cap));
    }
}

fn pool_for(cores: &[usize]) -> ClusterThreadPool {
    if cores.is_empty() {
        ClusterThreadPool::unbound(ClusterRole::PerfSteady)
    } else {
        ClusterThreadPool::with_cores(ClusterRole::PerfSteady, cores.to_vec())
    }
}

fn bind(pool: &ClusterThreadPool, inherited: &[usize]) {
    if !pool.pin_caller_slot() {
        // A caller might still be pinned to the previous sentence. Restore
        // its original mask, subject to the current kernel cpuset.
        let restored = pin_current_thread_to_mask(inherited);
        diagnostics::log(|| {
            format!(
                "stage=vox_affinity reason={} scheduler_restored={restored}",
                if pool.active_core_ids().is_empty() {
                    "no_allowed_cpus"
                } else {
                    "pin_failed"
                }
            )
        });
    }
}

pub(crate) struct VocoderPool {
    pool: ClusterThreadPool,
    needs_pin: bool,
    inherited: Vec<usize>,
}

impl VocoderPool {
    /// Called by the audio worker, never by the AR worker.
    pub(crate) fn acquire(&mut self) -> &mut ClusterThreadPool {
        if self.needs_pin {
            bind(&self.pool, &self.inherited);
            self.needs_pin = false;
        }
        &mut self.pool
    }
}

/// Only the audio decode holds the mutex. In particular, channel sends and
/// backpressure must never hold it. AR takes it only for an actual plan change.
pub(crate) struct StreamPools {
    pub(crate) ar: ClusterThreadPool,
    pub(crate) voc: Arc<Mutex<VocoderPool>>,
    pub(crate) policy: StreamPolicy,
    batch: bool,
    requested: CorePlan,
}

impl StreamPools {
    pub(crate) fn new(
        profile: &DeviceProfile,
        policy: StreamPolicy,
        level: ThermalLevel,
        batch: bool,
    ) -> Self {
        let inherited = current_thread_affinity();
        let (ar, voc, requested) = if policy.exec.uses_accel() {
            let mask = profile.schedulable_steady_cores();
            let requested = CorePlan::for_mask(profile, policy, &mask, level, batch);
            let ar = pool_for(&requested.ar);
            let mut actual = CorePlan {
                ar: ar.active_core_ids(),
                voc: vec![],
            };
            actual.ar.truncate(ar.num_threads());
            actual.select_vocoder(profile, policy, &mask, level);
            (ar, pool_for(&actual.voc), requested)
        } else {
            let (ar, voc) = thermal::select_thermal_threads(profile, level);
            (
                ClusterThreadPool::for_role(profile, ClusterRole::PerfSteady, Some(ar)),
                ClusterThreadPool::for_role(profile, ClusterRole::VocoderAsync, Some(voc)),
                CorePlan {
                    ar: vec![],
                    voc: vec![],
                },
            )
        };
        bind(&ar, &inherited);
        Self {
            ar,
            voc: Arc::new(Mutex::new(VocoderPool {
                pool: voc,
                needs_pin: true,
                inherited,
            })),
            policy,
            batch,
            requested,
        }
    }

    pub(crate) fn voc_threads(&self) -> usize {
        self.voc
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pool
            .num_threads()
    }

    pub(crate) fn refresh(&mut self, profile: &DeviceProfile, level: ThermalLevel) {
        if self.policy.exec.uses_accel() {
            let mask = profile.schedulable_steady_cores();
            self.refresh_for_mask(profile, level, &mask);
        } else {
            let count = thermal::select_thermal_threads(profile, level).0;
            if count != self.ar.num_threads() {
                self.ar =
                    ClusterThreadPool::for_role(profile, ClusterRole::PerfSteady, Some(count));
                bind(
                    &self.ar,
                    &self.voc.lock().unwrap_or_else(|e| e.into_inner()).inherited,
                );
            }
        }
    }

    fn refresh_for_mask(&mut self, profile: &DeviceProfile, level: ThermalLevel, mask: &[usize]) {
        let next = CorePlan::for_mask(profile, self.policy, mask, level, self.batch);
        if next == self.requested {
            return;
        }
        let mut voc = self.voc.lock().unwrap_or_else(|e| e.into_inner());
        if next.ar != self.requested.ar {
            self.ar = pool_for(&next.ar);
            bind(&self.ar, &voc.inherited);
        }
        self.requested = next;
        let mut actual = CorePlan {
            ar: self.ar.active_core_ids(),
            voc: vec![],
        };
        actual.ar.truncate(self.ar.num_threads());
        actual.select_vocoder(profile, self.policy, mask, level);
        if actual.voc != voc.pool.active_core_ids() {
            voc.pool = pool_for(&actual.voc);
            voc.needs_pin = true;
        }
        diagnostics::log(|| {
            format!(
                "stage=vox_replan batch={} thermal={level:?} ar={:?} voc={:?}",
                self.batch, actual.ar, actual.voc
            )
        });
    }
}

pub(crate) enum BatchPools<'a> {
    Offline(&'a ClusterThreadPool),
    Streaming(&'a mut StreamPools, &'a DeviceProfile),
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_hal::{authorize_accel, resolve_soc_identity, CpuCluster, NpuCapability, SocSignals};
    use voice_runtime::accel::AccelTarget;

    fn profile(model: &str) -> DeviceProfile {
        let mut profile = DeviceProfile::from_classified(
            "aarch64",
            Default::default(),
            8,
            vec![CpuCluster {
                kind: ClusterKind::Perf,
                core_ids: (0..8).collect(),
                l2_cache_kb: 0,
                max_freq_khz: 2_000_000,
            }],
        );
        profile.npu = NpuCapability::qualcomm(85, true);
        profile.npu.auth_policy = authorize_accel(&resolve_soc_identity(&SocSignals {
            soc_manufacturer: Some("QTI"),
            soc_model: Some(model),
            ..Default::default()
        }));
        profile
    }

    #[test]
    fn accelerated_is_not_equivalent_to_authorized_v85_full_offload() {
        let full = ExecutionProfile::FullAccel(AccelTarget::from_tag("qnn:v85").unwrap());
        let mut p = profile("SM8950");
        assert!(StreamPolicy::new(&p, full, true).tuned);
        assert!(!StreamPolicy::new(&p, full, false).tuned);
        assert!(!StreamPolicy::new(&p, ExecutionProfile::CpuOnly, true).tuned);
        let hybrid = ExecutionProfile::HybridAccel(full.target().unwrap());
        assert!(!StreamPolicy::new(&p, hybrid, true).tuned);
        let other = profile("SM8975");
        let conservative = StreamPolicy::new(&other, full, true);
        assert!(!conservative.tuned);
        assert_eq!(
            conservative.hints(
                PerfHint::Balanced,
                1.5,
                ThermalLevel::None,
                true,
                &mut Default::default()
            ),
            (PerfHint::Balanced, None)
        );
        let lite = ExecutionProfile::HybridAccel(AccelTarget::from_tag("litert:npu").unwrap());
        let policy = StreamPolicy::new(&p, lite, true);
        assert!(policy.exec.uses_accel());
        assert!(!policy.tuned);
        assert_eq!(policy.voc_limit, 1);
        for tag in ["qnn:v73", "qnn:v75", "qnn:v79", "qnn:v81"] {
            let exec = ExecutionProfile::FullAccel(AccelTarget::from_tag(tag).unwrap());
            assert!(!StreamPolicy::new(&p, exec, true).tuned);
        }
        p.npu.fast_rpc_accessible = false;
        assert!(!StreamPolicy::new(&p, full, true).tuned);
        assert!(!StreamPolicy::new(&profile("SM7675"), full, true).tuned);
    }

    #[test]
    fn fast_prefill_is_bounded_to_first_cool_automatic_sentence() {
        use PerfHint::{Balanced, Burst, Eco, Sustained};
        let full = ExecutionProfile::FullAccel(AccelTarget::from_tag("qnn:v85").unwrap());
        let policy = StreamPolicy::new(&profile("SM8950"), full, true);
        let hints = |base, first, level| {
            policy.hints(base, 1.5, level, first, &mut ThermalBackoff::default())
        };
        assert_eq!(
            hints(Balanced, true, ThermalLevel::None),
            (Sustained, Some(Burst))
        );
        assert_eq!(
            hints(Balanced, false, ThermalLevel::None),
            (Sustained, None)
        );
        assert_eq!(
            hints(Balanced, true, ThermalLevel::Light),
            (Sustained, None)
        );
        assert_eq!(hints(Balanced, true, ThermalLevel::Moderate), (Eco, None));
        assert_eq!(
            hints(Sustained, true, ThermalLevel::None),
            (Sustained, None)
        );
        assert_eq!(hints(Eco, true, ThermalLevel::None), (Eco, None));
        let mut heat = ThermalBackoff::default();
        policy.hints(Balanced, 1.0, ThermalLevel::None, true, &mut heat);
        assert_eq!(heat.decode_hint(Balanced, 0, None), Sustained);
        assert_eq!(heat.decode_hint(Balanced, 1, None), Sustained);
        assert_eq!(heat.decode_hint(Balanced, 2, None), Balanced);
        policy.hints(Balanced, 1.0, ThermalLevel::None, false, &mut heat);
        assert_eq!(heat.decode_hint(Balanced, 0, None), Balanced);
        policy.hints(Balanced, 1.5, ThermalLevel::None, true, &mut heat);
        for step in 0..4 {
            assert_eq!(
                heat.decode_hint(Sustained, step, None),
                if step < 2 { Burst } else { Sustained }
            );
        }
        assert_eq!(heat.decode_hint(Eco, 0, None), Eco);
        let hot = AtomicU8::new(ThermalLevel::Moderate as u8);
        assert_eq!(heat.decode_hint(Sustained, 0, Some(&hot)), Eco);
    }

    #[test]
    fn rate_boundaries_respect_eco_and_backoff() {
        for rate in [1.14, 1.15, 1.16, 1.5, 2.0] {
            let hint =
                |base, thermal| select_stream_perf_hint(true, base, rate, thermal, false, true);
            assert_eq!(
                hint(PerfHint::Balanced, ThermalLevel::None),
                if rate > 1.15 {
                    PerfHint::Sustained
                } else {
                    PerfHint::Balanced
                }
            );
            assert_eq!(hint(PerfHint::Eco, ThermalLevel::None), PerfHint::Eco);
            assert_eq!(
                hint(PerfHint::Balanced, ThermalLevel::Moderate),
                PerfHint::Eco
            );
        }
        let mut heat = ThermalBackoff::default();
        let now = Instant::now();
        let cool = Some(ThermalLevel::None);
        let hr = |value| Some(ThermalHeadroom { value });
        assert!(!heat.update(cool, None, now));
        assert!(heat.update(cool, hr(0.95), now));
        assert!(heat.update(cool, hr(0.94), now + Duration::from_secs(10)));
        assert!(!heat.update(cool, hr(0.89), now + Duration::from_secs(20)));
        assert!(heat.update(
            Some(ThermalLevel::Moderate),
            None,
            now + Duration::from_secs(21)
        ));
        assert!(heat.update(cool, None, now + Duration::from_secs(22)));
        assert!(!heat.update(cool, None, now + Duration::from_secs(31)));
        assert!(heat.update(None, None, now + Duration::from_secs(32)));
    }

    #[test]
    fn plans_obey_exact_masks_across_thermal_and_background_transitions() {
        let mut p = profile("SM8950");
        let qnn = AccelTarget::from_tag("qnn:v85").unwrap();
        let mut policy = StreamPolicy::new(&p, ExecutionProfile::HybridAccel(qnn), true);
        policy.voc_limit = 2;
        for batch in [false, true] {
            let plan = |mask: &[usize], level| CorePlan::for_mask(&p, policy, mask, level, batch);
            for (mask, expect) in [
                (&[][..], vec![]),
                (&[3], vec![3]),
                (&[1, 4], vec![1]),
                (&[0, 2, 4, 5, 7], vec![7]),
                (&[0, 1, 2, 3, 4, 5], vec![4, 5]),
                (&[0, 2, 3, 4, 6, 7], vec![6, 7]),
            ] {
                let cool = plan(mask, ThermalLevel::None);
                assert_eq!(cool.voc, expect);
                let hot = plan(mask, ThermalLevel::Severe);
                assert!(hot.voc.len() <= 1 && hot.ar.len() <= 2);
                assert_eq!(cool, plan(mask, ThermalLevel::None));
                for item in [cool, hot] {
                    assert!(item.voc.iter().chain(&item.ar).all(|c| mask.contains(c)));
                    if item.ar.len() < mask.len() {
                        assert!(item.voc.iter().all(|c| !item.ar.contains(c)));
                    }
                }
            }
        }
        p.clusters[0].core_ids = vec![5, 6];
        p.clusters.insert(
            0,
            CpuCluster {
                kind: ClusterKind::Prime,
                core_ids: vec![7],
                l2_cache_kb: 0,
                max_freq_khz: 3_000_000,
            },
        );
        let plan = CorePlan::for_mask(&p, policy, &[7, 5, 6], ThermalLevel::None, false);
        assert_eq!(plan.voc, vec![5]);
    }

    #[test]
    fn batch_and_single_replan_both_pools_only_at_changes() {
        let p = profile("SM8950");
        let mut policy = StreamPolicy::new(
            &p,
            ExecutionProfile::HybridAccel(AccelTarget::from_tag("qnn:v85").unwrap()),
            true,
        );
        policy.voc_limit = 2;
        let inherited = current_thread_affinity();
        for batch in [false, true] {
            let mut pools = StreamPools::new(&p, policy, ThermalLevel::None, batch);
            for _ in 0..3 {
                for (mask, level, ar, voc) in [
                    (
                        &[0, 1, 2, 3, 4, 5][..],
                        ThermalLevel::Severe,
                        &[0, 1][..],
                        &[2][..],
                    ),
                    (
                        &[0, 1, 2, 3, 4, 5],
                        ThermalLevel::None,
                        &[0, 1, 2, 3],
                        &[4, 5],
                    ),
                    (
                        &[1, 2, 3, 4, 5, 6],
                        ThermalLevel::None,
                        &[1, 2, 3, 4],
                        &[5, 6],
                    ),
                    (&[1, 4], ThermalLevel::None, &[1, 4], &[1]),
                    (&[], ThermalLevel::None, &[], &[]),
                ] {
                    pools.refresh_for_mask(&p, level, mask);
                    assert_eq!(pools.ar.active_core_ids(), ar);
                    {
                        let mut audio = pools.voc.lock().unwrap();
                        assert_eq!(audio.acquire().active_core_ids(), voc);
                    }
                    pools.refresh_for_mask(&p, level, mask);
                    assert!(!pools.voc.lock().unwrap().needs_pin);
                }
            }
        }
        pin_current_thread_to_mask(&inherited);
    }
}
