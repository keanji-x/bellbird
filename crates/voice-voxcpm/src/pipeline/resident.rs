//! Resident engine lifecycle, cancellable anchor gates, and prompt embedding cache hydration.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use voice_contract::{CancelToken, TtsError};
use voice_hal::{ClusterThreadPool, DeviceProfile, RepackCache};

use super::super::accel::{resolve_voxcpm_accel_bundle_with_publish, VoxCpmHtpBundle};
use super::super::{VoxCpm15Engine, VoxCpmSharedCache, VoxCpmVoicePrompt};
use voice_runtime::accel::{AccelBackendHealth, AccelOffloadConfig, PerfHint};
use voice_runtime::diagnostics;
use voice_runtime::observation::{self, enter, Phase};
use voice_runtime::package::QttsContainer;
use voice_runtime::stream::SignalEpoch;
use voice_runtime::VocoderPrecision;

const BUILTIN_ANCHOR_WAIT_POLL_MS: u64 = 10;


/// Cancellable mutual-exclusion gate for built-in voice anchor cold-start and directory reload.
///
/// Strict lock ordering across `VoxCpm15Pipeline`:
/// `custom_voice_lock -> builtin_anchor_lock -> custom_voices -> voices_dir -> shared.prompts`.
pub(super) struct BuiltinAnchorGate {
    locked: std::sync::Mutex<bool>,
    cv: std::sync::Condvar,
}

pub(super) struct BuiltinAnchorGuard<'a> {
    gate: &'a BuiltinAnchorGate,
}

impl BuiltinAnchorGate {
    pub(super) fn new() -> Self {
        Self {
            locked: std::sync::Mutex::new(false),
            cv: std::sync::Condvar::new(),
        }
    }

    pub(super) fn lock_blocking(&self) -> BuiltinAnchorGuard<'_> {
        let mut locked = self.locked.lock().unwrap_or_else(|e| e.into_inner());
        while *locked {
            locked = self.cv.wait(locked).unwrap_or_else(|e| e.into_inner());
        }
        *locked = true;
        BuiltinAnchorGuard { gate: self }
    }

    pub(super) fn lock_cancellable(&self, cancel: &CancelToken) -> Result<BuiltinAnchorGuard<'_>, TtsError> {
        let mut locked = self.locked.lock().unwrap_or_else(|e| e.into_inner());
        while *locked {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let (guard, _) = self
                .cv
                .wait_timeout(
                    locked,
                    std::time::Duration::from_millis(BUILTIN_ANCHOR_WAIT_POLL_MS),
                )
                .unwrap_or_else(|e| e.into_inner());
            locked = guard;
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        *locked = true;
        Ok(BuiltinAnchorGuard { gate: self })
    }
}

impl Drop for BuiltinAnchorGuard<'_> {
    fn drop(&mut self) {
        let mut locked = self.gate.locked.lock().unwrap_or_else(|e| e.into_inner());
        *locked = false;
        // Wake all waiters so a concurrently cancelled `lock_cancellable` waiter cannot consume a
        // `notify_one` signal and leave an indefinite `lock_blocking` waiter deadlocked.
        self.gate.cv.notify_all();
    }
}

/// Maximum bounded Full-NPU session re-initializations for `npu_only` slim bundles
/// (which strip CPU fallback weights and therefore cannot degrade to `CpuOnly`).
const MAX_NPU_ONLY_REINITS: usize = 2;
pub(super) const BLOCKED_SHARED_GROUP: usize = usize::MAX;

pub(super) fn shared_group_error() -> TtsError {
    TtsError::InvalidModel(format!(
        "{} shared EP context group is dangling; restart the engine process",
        voice_hal::plugin_abi::DANGLING_CTX_PREFIX
    ))
}

/// Terminal fail-closed guard persisted across requests and `park_npu`/`activate_npu`.
pub(super) fn check_shared_group(attempts: &AtomicUsize) -> Result<(), TtsError> {
    if attempts.load(Ordering::Acquire) == BLOCKED_SHARED_GROUP {
        return Err(shared_group_error());
    }
    Ok(())
}

/// Latch `BLOCKED_SHARED_GROUP` if `bundle` hit `[E_DANGLING_CTX]`.
pub(super) fn record_bundle_dangling(
    attempts: &AtomicUsize,
    bundle: &VoxCpmHtpBundle,
) -> Result<(), TtsError> {
    if bundle.dangling_ctx {
        attempts.store(BLOCKED_SHARED_GROUP, Ordering::Release);
        return Err(shared_group_error());
    }
    check_shared_group(attempts)
}

pub(super) fn reserve_npu_reinit(attempts: &AtomicUsize) -> Result<usize, TtsError> {
    // Keep `fetch_update` for compatibility with older stable Rust toolchains.
    #[allow(deprecated)]
    let updated = attempts.fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
        (used < MAX_NPU_ONLY_REINITS).then(|| used + 1)
    });
    updated.map_err(|used| {
            if used == BLOCKED_SHARED_GROUP {
                shared_group_error()
            } else {
                TtsError::InvalidModel(format!(
                    "NPU-only slim VoxCPM2 exceeded bounded NPU recovery attempts ({MAX_NPU_ONLY_REINITS})"
                ))
            }
        })
}

// Keep validated views tied to the lifetime of both mappings plus the resident's
// matched accelerator health latch (atomically swapped together on recovery).
self_cell::self_cell! {
    pub(super) struct PreparedVox {
        owner: (Arc<QttsContainer>, Arc<RepackCache>, Arc<AccelBackendHealth>),
        #[covariant]
        dependent: VoxCpm15Engine,
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PreparedVox>();
};


/// Maximum wait time when acquiring a `WorkerPermit` during cold-path Voice Design creation
/// (gives a stopping UI preview stream time to unwind and drop its permit on Full-NPU devices).
pub(super) const STYLE_ANCHOR_PERMIT_WAIT_MS: u64 = 3_000;
pub(super) const STYLE_ANCHOR_PERMIT_POLL_MS: u64 = 15;

/// Context for [`recover_prepared_resident`].
pub(super) struct ResidentRecoveryCtx<'a> {
    pub(super) prepared: &'a std::sync::RwLock<Option<Arc<PreparedVox>>>,
    pub(super) residency_lock: &'a std::sync::Mutex<()>,
    pub(super) npu_only: bool,
    pub(super) cache_dir: &'a Path,
    pub(super) accel_cfg: &'a AccelOffloadConfig,
    pub(super) staged_backends: Option<&'a [(String, PathBuf)]>,
    pub(super) npu_reinit_attempts: &'a std::sync::atomic::AtomicUsize,
    pub(super) profile: &'a DeviceProfile,
    pub(super) shared: &'a Arc<VoxCpmSharedCache>,
    pub(super) vocoder_precision: VocoderPrecision,
}

/// Recover a poisoned resident `PreparedVox` using either bounded Full-NPU re-initialization
/// (for `npu_only` slim bundles) or clean `CpuOnly` fallback (for full hybrid bundles).
/// Fails fast when the pipeline is currently parked (`None`), builds the replacement strictly
/// outside `prepared` and `residency_lock`, and drops any superseded/losing `PreparedVox`
/// strictly outside both locks.
pub(super) fn recover_prepared_resident(
    ctx: &ResidentRecoveryCtx<'_>,
) -> Result<(Arc<PreparedVox>, bool), TtsError> {
    let parked_err = || TtsError::Internal("VoxCPM model is parked; activate before synthesis".into());
    let needs_recovery = |cur: &PreparedVox| {
        let (_, _, health) = cur.borrow_owner();
        health.is_poisoned()
            && (ctx.npu_only || cur.borrow_dependent().execution_profile().uses_accel())
    };
    check_shared_group(ctx.npu_reinit_attempts)?;
    let (container, repack, dit_mean_mode) = {
        let guard = ctx.prepared.read().unwrap_or_else(|e| e.into_inner());
        let cur = guard.as_ref().ok_or_else(parked_err)?;
        if !needs_recovery(cur) {
            return Ok((Arc::clone(cur), true));
        }
        let (c, r, _) = cur.borrow_owner();
        (Arc::clone(c), Arc::clone(r), cur.borrow_dependent().dims.dit_mean_mode)
    };
    let recovered = if ctx.npu_only {
        let attempt = reserve_npu_reinit(ctx.npu_reinit_attempts)?;
        diagnostics::log(|| {
            format!(
                "[voice-hetero] NPU-only slim bundle poisoned; attempting bounded Full-NPU re-init ({}/{MAX_NPU_ONLY_REINITS})",
                attempt + 1
            )
        });
        let fresh_bundle = resolve_voxcpm_accel_bundle_with_publish(
            ctx.profile,
            ctx.cache_dir,
            container.model_fingerprint,
            dit_mean_mode,
            ctx.accel_cfg,
            ctx.staged_backends,
            false,
        );
        if fresh_bundle.dangling_ctx {
            let _guard = ctx.residency_lock.lock().unwrap_or_else(|e| e.into_inner());
            return record_bundle_dangling(ctx.npu_reinit_attempts, &fresh_bundle)
                .map(|_| unreachable!());
        }
        let fresh_health = Arc::clone(&fresh_bundle.health);
        PreparedVox::try_new(
            (container, repack, fresh_health),
            |(model, cache, _)| {
                VoxCpm15Engine::load_with_bundle_and_precision(
                    model,
                    cache,
                    ctx.profile.isa_tier,
                    ctx.shared,
                    &fresh_bundle,
                    ctx.vocoder_precision,
                )
            },
        )?
    } else {
        diagnostics::log(|| {
            "[voice-hetero] accelerator backend poisoned on prior request; recovering resident engine onto CpuOnly"
                .into()
        });
        let cpu_bundle = VoxCpmHtpBundle::cpu_only();
        let cpu_health = Arc::clone(&cpu_bundle.health);
        PreparedVox::try_new(
            (container, repack, cpu_health),
            |(model, cache, _)| {
                VoxCpm15Engine::load_with_bundle_and_precision(
                    model,
                    cache,
                    ctx.profile.isa_tier,
                    ctx.shared,
                    &cpu_bundle,
                    ctx.vocoder_precision,
                )
            },
        )?
    };
    let mut dropped_old: Option<Arc<PreparedVox>> = None;
    let mut dropped_new: Option<PreparedVox> = None;
    let result = {
        let _guard = ctx.residency_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(err) = check_shared_group(ctx.npu_reinit_attempts) {
            dropped_new = Some(recovered);
            Err(err)
        } else {
            let mut slot = ctx.prepared.write().unwrap_or_else(|e| e.into_inner());
            match slot.as_ref() {
                None => {
                    dropped_new = Some(recovered);
                    Err(parked_err())
                }
                Some(cur) if !needs_recovery(cur) => {
                    dropped_new = Some(recovered);
                    Ok((Arc::clone(cur), true))
                }
                Some(_) => {
                    let fresh = Arc::new(recovered);
                    dropped_old = slot.replace(Arc::clone(&fresh));
                    Ok((fresh, false))
                }
            }
        }
    };
    drop(dropped_new);
    drop(dropped_old);
    result
}

/// Acquire a synthesis worker permit using a bounded `Condvar` wait on `signal` so tapping Save
/// right after stopping Preview on Full-NPU (`max_concurrent == 1`) wakes immediately when the
/// active permit drops while still reacting promptly to external cancellation.
pub(super) fn acquire_style_anchor_permit<P, A>(
    cancel: &CancelToken,
    deadline: Instant,
    max_wait_step: std::time::Duration,
    signal: &SignalEpoch,
    mut try_acquire: A,
) -> Result<P, TtsError>
where
    A: FnMut() -> Result<P, TtsError>,
{
    loop {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let seen = signal.epoch();
        match try_acquire() {
            Ok(permit) => return Ok(permit),
            Err(err) => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(err);
                }
                let rem = deadline.saturating_duration_since(now).min(max_wait_step);
                let _ = signal.wait_timeout_since(seen, rem);
            }
        }
    }
}

/// Context for [`ensure_prompt_embeds_cached`].
pub(super) struct EmbedCacheCtx<'a, 'b> {
    pub(super) eng: &'a VoxCpm15Engine<'b>,
    pub(super) ar_pool: &'a ClusterThreadPool,
    pub(super) shared: &'a VoxCpmSharedCache,
    pub(super) perf_hint: PerfHint,
}

pub(super) fn ensure_prompt_embeds_cached(
    voice_id: &str,
    version: u64,
    prompt: &mut VoxCpmVoicePrompt,
    ctx: &EmbedCacheCtx<'_, '_>,
    cancel: &CancelToken,
) -> Result<(), TtsError> {
    if prompt.cached_feat_embeds.is_none() && !prompt.prompt_patches.is_empty() {
        let _phase = enter(Phase::AnchorInit);
        let start = Instant::now();
        let result = ctx.eng.preencode_prompt_patches(
            ctx.ar_pool,
            &prompt.prompt_patches,
            ctx.perf_hint,
            cancel,
        );
        observation::record(|s| {
            s.anchor_ms += start.elapsed().as_secs_f64() * 1000.;
            s.anchor_failed |= result.is_err();
        });
        let embeds = result?;
        let _ = ctx
            .shared
            .set_prompt_embeds_if_present(voice_id, version, embeds.clone());
        prompt.cached_feat_embeds = Some(embeds);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slim_budget_is_shared_and_dangling_context_blocks_all_later_reopens() {
        let attempts = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| reserve_npu_reinit(&attempts).is_ok()))
                .collect();
            assert_eq!(
                jobs.into_iter()
                    .map(|j| j.join().unwrap())
                    .filter(|ok| *ok)
                    .count(),
                MAX_NPU_ONLY_REINITS
            );
        });
        assert!(reserve_npu_reinit(&attempts).is_err());

        let fresh = AtomicUsize::new(0);
        assert_eq!(reserve_npu_reinit(&fresh).unwrap(), 0);
        let partial = VoxCpmHtpBundle {
            dangling_ctx: true,
            ..Default::default()
        };
        assert!(record_bundle_dangling(&fresh, &partial).is_err());
        assert!(check_shared_group(&fresh).is_err());
        let err = reserve_npu_reinit(&fresh).unwrap_err();
        assert!(err
            .to_string()
            .contains(voice_hal::plugin_abi::DANGLING_CTX_PREFIX));
        assert!(record_bundle_dangling(&fresh, &VoxCpmHtpBundle::cpu_only()).is_err());
    }
}
