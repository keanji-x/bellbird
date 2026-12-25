//! Multi-plugin accelerator bundle discovery and graph wiring for VoxCPM.

use std::path::Path;
use std::sync::Arc;

use voice_hal::plugin_abi::{is_dangling_ctx_error, AccelPluginLibrary};
use voice_hal::DeviceProfile;
use voice_runtime::accel::{
    bundle_has_graph_file, read_bundle_manifest_catalog, select_execution_profile,
    AccelBackendHealth, AccelOffloadConfig, AccelPolicy, BundleManifestStatus, CompiledSubgraph,
    ExecutionProfile, PluginAccelBackend, PluginCompiledSubgraph,
};
use voice_runtime::diagnostics;
use voice_runtime::observation::{enter, Catalog, Op, Phase};

use super::super::{
    LmBackboneAccel, PatchDiffusionSolver, PatchEncoder, VoxCpmHtpBundle, VOXCPM2_OBSERVATION_OPS,
};
use super::{PluginLmBackbone, PluginLocDiTSolver, PluginPatchEncoder};

/// Resolve optional accelerator subgraph handles for VoxCPM (`locdit.b1`, plus optional
/// `locdit.b4`, `locenc.b1`, `locenc.b4`, and Full-Accel `base_lm`/`res_lm`) using ordered
/// multi-plugin discovery (`libvoice_plugin_<backend>.so`), keeping `ExecutionProfile` strictly
/// closed and HAL-policy-governed.
///
/// When `android_staged_backends` is `Some(backends)`:
/// - Only backends in `backends` are eligible;
/// - Each backend's asset/cache directory is strictly scoped to `cache_dir/accel/<backend>/<gen>`
///   (never scanning flat `cache_dir` or `runtime_dir` for stale graphs).
pub fn resolve_voxcpm_accel_bundle(
    profile: &DeviceProfile,
    cache_dir: &Path,
    model_fp: [u8; 16],
    dit_mean_mode: bool,
    config: &AccelOffloadConfig,
    android_staged_backends: Option<&[(String, std::path::PathBuf)]>,
) -> VoxCpmHtpBundle {
    resolve_voxcpm_accel_bundle_with_publish(
        profile,
        cache_dir,
        model_fp,
        dit_mean_mode,
        config,
        android_staged_backends,
        true,
    )
}

/// Internal variant allowing speculative recovery/re-activation paths to resolve a bundle
/// without wiping global `observation::LATEST` before the new resident commits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_voxcpm_accel_bundle_with_publish(
    profile: &DeviceProfile,
    cache_dir: &Path,
    model_fp: [u8; 16],
    dit_mean_mode: bool,
    config: &AccelOffloadConfig,
    android_staged_backends: Option<&[(String, std::path::PathBuf)]>,
    publish_progress: bool,
) -> VoxCpmHtpBundle {
    use voice_hal::plugin_abi::{discover_plugin_candidates, DEFAULT_PLUGIN_BACKENDS};
    use voice_hal::soc_registry::AccelAuthPolicy;

    let _init = enter(Phase::InitPlugin);
    let mut catalog = Catalog::default();
    if publish_progress {
        catalog.publish();
    }
    if config.policy == AccelPolicy::CpuOnly {
        return VoxCpmHtpBundle::cpu_only();
    }

    let Some(dir) = config.plugin_dir.as_deref() else {
        return VoxCpmHtpBundle::cpu_only();
    };

    if let AccelAuthPolicy::Denied { reason } = profile.npu.auth_policy {
        diagnostics::log(|| {
            format!("[voice-hetero] HAL denied accelerator offload ({reason}); staying on CpuOnly")
        });
        return VoxCpmHtpBundle::cpu_only();
    }

    let candidates = discover_plugin_candidates(dir, DEFAULT_PLUGIN_BACKENDS);
    if candidates.is_empty() {
        diagnostics::log(|| {
            format!(
                "[voice-hetero] no libvoice_plugin_<backend>.so found in {}; staying on CpuOnly",
                dir.display()
            )
        });
        return VoxCpmHtpBundle::cpu_only();
    }

    let init_perf = config.initial_perf_hint;
    const PREFIX: &str = "voxcpm2";
    let locdit_b1_id = format!("{PREFIX}.locdit.b1");

    struct CommittedPlugin {
        backend: PluginAccelBackend,
        loc_dit_b1_sg: PluginCompiledSubgraph,
        ep: ExecutionProfile,
        backend_cache_dir: std::path::PathBuf,
        manifest_subgraphs: Option<Vec<String>>,
        manifest_lm_max_seq: Option<usize>,
    }

    // Candidate discovery loop: try plugins in priority order and commit ONLY after BOTH
    // `voice_accel_probe_v3` AND required `locdit.b1` `voice_accel_open_v3` succeed.
    let mut committed: Option<CommittedPlugin> = None;

    for (backend_id, so_path) in candidates {
        let staged_gen_dir: Option<&std::path::PathBuf> =
            if let Some(staged) = android_staged_backends {
                match staged.iter().find(|(b, _)| b == &backend_id) {
                    Some((_, gdir)) => Some(gdir),
                    None => continue,
                }
            } else {
                None
            };

        let requested_tag: Option<&str> = match profile.npu.auth_policy.authorize_backend(
            &backend_id,
            profile.npu.fast_rpc_accessible,
            None,
        ) {
            Ok(tag) => tag,
            Err(reason) => {
                diagnostics::log(|| {
                    format!(
                        "[voice-hetero] skipping candidate plugin `{backend_id}` before dlopen ({reason})"
                    )
                });
                continue;
            }
        };

        let lib = match AccelPluginLibrary::load_plugin_file(
            &so_path,
            dir,
            Some(&backend_id),
            requested_tag,
        ) {
            Ok(lib) => Arc::new(lib),
            Err(err) => {
                if is_dangling_ctx_error(&err) {
                    diagnostics::log(|| {
                        format!(
                            "[voice-hetero] candidate plugin `{backend_id}` reported dangling context ({err}); failing closed"
                        )
                    });
                    return VoxCpmHtpBundle {
                        catalog,
                        dangling_ctx: true,
                        ..Default::default()
                    };
                }
                diagnostics::log(|| {
                    format!(
                        "[voice-hetero] candidate plugin `{backend_id}` probe failed ({err}); trying next"
                    )
                });
                continue;
            }
        };

        let (ep, reason) = select_execution_profile(
            profile.npu,
            Ok((lib.info().backend_id.as_str(), lib.info().target_tag.as_str())),
            true,
            false,
        );
        let Some(target) = ep.target() else {
            diagnostics::log(|| {
                format!(
                    "[voice-hetero] profile selection declined `{backend_id}` ({reason}); trying next"
                )
            });
            continue;
        };

        // Android staged discovery passes the per-backend immutable generation directory (`gen_dir`);
        // explicit CLI (`--plugin-dir`) passes the unique bundle directory (`config.graph_dir` or
        // `plugin_dir` by default, NEVER CPU `repack_dir`), failing closed if `graph_dir` is empty.
        let backend_cache_dir = if let Some(gdir) = staged_gen_dir {
            gdir.clone()
        } else {
            let _ = cache_dir;
            match config.graph_dir.as_deref() {
                Some(p) if p.as_os_str().is_empty() => {
                    diagnostics::log(|| {
                        "[voice-hetero] empty explicit graph_dir rejected; staying on CpuOnly"
                            .into()
                    });
                    return VoxCpmHtpBundle::cpu_only();
                }
                Some(p) => p.to_path_buf(),
                None => dir.to_path_buf(),
            }
        };

        // Single authoritative manifest inspection scoped strictly to `backend_cache_dir`.
        // Fail closed on a present-but-invalid manifest (e.g. traversal subgraph ID, malformed
        // JSON, symlink, or oversized file), and skip candidates whose valid manifest omits
        // required `locdit.b1`, cleanly BEFORE calling `voice_accel_open_v3`.
        let manifest_status =
            read_bundle_manifest_catalog(&backend_cache_dir, &mut catalog, VOXCPM2_OBSERVATION_OPS);
        if publish_progress {
            catalog.publish();
        }
        let (manifest_subgraphs, manifest_lm_max_seq) = match manifest_status {
            BundleManifestStatus::Invalid => {
                diagnostics::log(|| {
                    format!(
                        "[voice-hetero] candidate `{backend_id}` has invalid accel_bundle_manifest.json in {}; trying next",
                        backend_cache_dir.display()
                    )
                });
                continue;
            }
            BundleManifestStatus::Absent => (None, None),
            BundleManifestStatus::Valid(meta) => {
                if let Err(cap_err) = meta.requirements.check_device(&profile.npu) {
                    diagnostics::log(|| {
                        format!(
                            "[voice-hetero] candidate `{backend_id}` bundle in {} incompatible with device ({cap_err}); trying next",
                            backend_cache_dir.display()
                        )
                    });
                    continue;
                }
                if !meta.subgraphs.iter().any(|s| s == &locdit_b1_id) {
                    diagnostics::log(|| {
                        format!(
                            "[voice-hetero] candidate `{backend_id}` manifest in {} does not declare required `{locdit_b1_id}`; trying next",
                            backend_cache_dir.display()
                        )
                    });
                    continue;
                }
                (Some(meta.subgraphs), meta.lm_max_seq)
            }
        };

        let health = Arc::new(AccelBackendHealth::new());
        let backend = PluginAccelBackend::new(lib, dir.to_path_buf(), target, health);
        let _phase = enter(Phase::OpenDit);
        let result =
            backend.open_plugin_subgraph(&locdit_b1_id, &backend_cache_dir, model_fp, init_perf);
        if publish_progress {
            catalog.opened(
                Op::Dit,
                result.is_ok(),
                backend.library().info().backend_id == "qnn",
            );
        } else {
            catalog.opened_local(
                Op::Dit,
                result.is_ok(),
                backend.library().info().backend_id == "qnn",
            );
        }
        match result {
            Ok(sg) => {
                committed = Some(CommittedPlugin {
                    backend,
                    loc_dit_b1_sg: sg,
                    ep,
                    backend_cache_dir,
                    manifest_subgraphs,
                    manifest_lm_max_seq,
                });
                break;
            }
            Err(err) => {
                if is_dangling_ctx_error(&err.to_string()) {
                    diagnostics::log(|| {
                        format!(
                            "[voice-hetero] candidate `{backend_id}` reported dangling context on `{locdit_b1_id}` ({err}); failing closed"
                        )
                    });
                    return VoxCpmHtpBundle {
                        catalog,
                        dangling_ctx: true,
                        ..Default::default()
                    };
                }
                diagnostics::log(|| {
                    format!(
                        "[voice-hetero] candidate `{backend_id}` failed to open required `{locdit_b1_id}` ({err}); trying next"
                    )
                });
            }
        }
    }

    let Some(CommittedPlugin {
        backend,
        loc_dit_b1_sg,
        ep,
        backend_cache_dir,
        manifest_subgraphs,
        manifest_lm_max_seq,
    }) = committed
    else {
        return VoxCpmHtpBundle {
            catalog,
            ..Default::default()
        };
    };

    let health = Arc::clone(loc_dit_b1_sg.health());
    let lib = backend.library();
    let catalog = std::cell::RefCell::new(catalog);
    let dangling_ctx = std::cell::Cell::new(false);
    let open = |subgraph_id: &str| {
        if dangling_ctx.get() {
            return Err(voice_contract::TtsError::InvalidModel(format!(
                "{} shared EP context group is dangling; aborting optional opens",
                voice_hal::plugin_abi::DANGLING_CTX_PREFIX
            )));
        }
        let op = Op::find_in(subgraph_id, VOXCPM2_OBSERVATION_OPS);
        let _phase = op.map(|op| enter(op.phase()));
        let result =
            backend.open_plugin_subgraph(subgraph_id, &backend_cache_dir, model_fp, init_perf);
        if let Err(ref err) = result {
            if is_dangling_ctx_error(&err.to_string()) {
                dangling_ctx.set(true);
            }
        }
        if let Some(op) = op {
            let mut cat = catalog.borrow_mut();
            if publish_progress {
                cat.opened(op, result.is_ok(), lib.info().backend_id == "qnn");
            } else {
                cat.opened_local(op, result.is_ok(), lib.info().backend_id == "qnn");
            }
        }
        result
    };
    let open_optional = |enabled: bool, subgraph_id: &str, fallback_note: &str| {
        if !enabled || dangling_ctx.get() {
            return None;
        }
        match open(subgraph_id) {
            Ok(sg) => Some(sg),
            Err(err) => {
                diagnostics::log(|| {
                    format!(
                        "[voice-hetero] optional subgraph `{subgraph_id}` unavailable ({err}); {fallback_note}"
                    )
                });
                None
            }
        }
    };

    let loc_dit_b1: Arc<dyn PatchDiffusionSolver> = Arc::new(PluginLocDiTSolver::from_subgraph(
        loc_dit_b1_sg,
        model_fp,
        1,
        dit_mean_mode,
    ));

    // Reuse the authoritative manifest read for `backend_cache_dir` from candidate selection.
    let has_onnx_graphs_on_disk = bundle_has_graph_file(&backend_cache_dir, &locdit_b1_id);
    let in_bundle = |sg_id: &str| -> bool {
        if let Some(ref declared) = manifest_subgraphs {
            declared.iter().any(|s| s == sg_id)
        } else {
            bundle_has_graph_file(&backend_cache_dir, sg_id)
        }
    };
    let in_bundle_or_unmanaged = |sg_id: &str| -> bool {
        if let Some(ref declared) = manifest_subgraphs {
            declared.iter().any(|s| s == sg_id)
        } else if has_onnx_graphs_on_disk {
            bundle_has_graph_file(&backend_cache_dir, sg_id)
        } else {
            // Non-ONNX backend or mock plugin without manifest/ONNX files: let explicit policy probe plugin.
            true
        }
    };

    let locdit_b4_id = format!("{PREFIX}.locdit.b4");
    let locenc_b1_id = format!("{PREFIX}.locenc.b1");
    let locenc_b4_id = format!("{PREFIX}.locenc.b4");

    let hal_allows_w4a16 = if lib.info().backend_id == "qnn" {
        profile
            .npu
            .hexagon_capabilities()
            .is_some_and(|c| c.native_w4a16)
    } else {
        true
    };
    let native_w4a16 = lib.info().supports_native_w4a16() && hal_allows_w4a16;
    let plugin_supports_b4 = lib.info().max_batch >= 4;

    let try_open_loc_enc_b1 = |enabled: bool| -> Option<Arc<dyn PatchEncoder>> {
        open_optional(enabled, &locenc_b1_id, "LocEnc stays on CPU").map(|sg| {
            Arc::new(PluginPatchEncoder::from_subgraph(sg, model_fp, 1)) as Arc<dyn PatchEncoder>
        })
    };
    type Batch4Handles = (
        Option<Arc<dyn PatchDiffusionSolver>>,
        Option<Arc<dyn PatchEncoder>>,
    );
    let try_open_b4 = |want_dit_b4: bool, want_enc_b4: bool, has_enc_b1: bool| -> Batch4Handles {
        if !plugin_supports_b4 {
            if want_dit_b4 || want_enc_b4 {
                diagnostics::log(|| {
                    format!(
                        "[voice-hetero] plugin `{}` reports max_batch={} (< 4); skipping B=4 subgraphs",
                        lib.info().backend_name,
                        lib.info().max_batch
                    )
                });
            }
            return (None, None);
        }
        let dit_b4 = open_optional(want_dit_b4, &locdit_b4_id, "B=4 will loop B=1").map(|sg| {
            Arc::new(PluginLocDiTSolver::from_subgraph(
                sg,
                model_fp,
                4,
                dit_mean_mode,
            )) as Arc<dyn PatchDiffusionSolver>
        });
        // Iron law: `locenc.b4` requires BOTH `locdit.b4` AND `locenc.b1`.
        let enc_b4 = open_optional(
            want_enc_b4 && dit_b4.is_some() && has_enc_b1,
            &locenc_b4_id,
            "B=4 LocEnc will fall back",
        )
        .map(|sg| {
            Arc::new(PluginPatchEncoder::from_subgraph(sg, model_fp, 4)) as Arc<dyn PatchEncoder>
        });
        (dit_b4, enc_b4)
    };
    let try_open_full_lm = |base_ep: ExecutionProfile| {
        let shards = open("voxcpm2.base_lm.p0").and_then(|p0| {
            open("voxcpm2.base_lm.p1")
                .and_then(|p1| open("voxcpm2.res_lm").map(|res| (p0, p1, res)))
        });
        match shards {
            Ok((p0, p1, res)) => {
                let target = base_ep.target().expect("committed HybridAccel has target");
                let lm_max_seq = manifest_lm_max_seq.unwrap_or(PluginLmBackbone::STATIC_MAX_SEQ);
                diagnostics::log(|| {
                    format!(
                        "[voice-hetero] Full-Accel VoxCPM2 active on {target} (base_lm.p0 + base_lm.p1 + res_lm + locdit.b1 + locenc.b1, kv_max_seq={lm_max_seq})"
                    )
                });
                let lm = PluginLmBackbone::from_subgraphs(p0, p1, res, lm_max_seq);
                (ExecutionProfile::FullAccel(target), Some(lm))
            }
            Err(first_err) => {
                diagnostics::log(|| {
                    format!(
                        "[voice-hetero] optional Full-Accel LM shards unavailable ({first_err}); staying on {base_ep}"
                    )
                });
                (base_ep, None)
            }
        }
    };

    // Both Auto and explicit FullAccel must agree on the complete usable graph set.
    let finish_full = |ep, enc_b1: Option<Arc<dyn PatchEncoder>>, lm: Option<PluginLmBackbone>| {
        let ready = plugin_supports_b4
            && [
                "voxcpm2.base_lm.p0.b4",
                "voxcpm2.base_lm.p1.b4",
                "voxcpm2.res_lm.b4",
                &locdit_b4_id,
                &locenc_b4_id,
            ]
            .iter()
            .all(|id| in_bundle(id))
            && lm.as_ref().is_some_and(PluginLmBackbone::batch4_ready);
        let (dit_b4, enc_b4) = try_open_b4(ready, ready, enc_b1.is_some());
        let lm = lm.map(|lm| Arc::new(lm) as Arc<dyn LmBackboneAccel>);
        (ep, dit_b4, enc_b1, enc_b4, lm)
    };
    let (ep, loc_dit_b4, loc_enc_b1, loc_enc_b4, lm_backbone) = match config.policy {
        AccelPolicy::CpuOnly => unreachable!("CpuOnly returned early"),
        AccelPolicy::Auto => {
            let has_enc_b1_in_bundle = in_bundle(&locenc_b1_id);
            let loc_enc_b1 = try_open_loc_enc_b1(has_enc_b1_in_bundle);

            let has_all_lm = native_w4a16
                && loc_enc_b1.is_some()
                && in_bundle("voxcpm2.base_lm.p0")
                && in_bundle("voxcpm2.base_lm.p1")
                && in_bundle("voxcpm2.res_lm");
            let (ep_after_lm, lm_backbone) = if has_all_lm {
                try_open_full_lm(ep)
            } else {
                (ep, None)
            };

            if lm_backbone.is_some() {
                finish_full(ep_after_lm, loc_enc_b1, lm_backbone)
            } else {
                // FullAccel not selected or failed -> fall back to Hybrid B4 if present in bundle, else Hybrid B1.
                let has_b4 = in_bundle(&locdit_b4_id);
                let has_enc_b4 = in_bundle(&locenc_b4_id);
                let (dit_b4, enc_b4) = try_open_b4(has_b4, has_enc_b4, loc_enc_b1.is_some());
                (ep_after_lm, dit_b4, loc_enc_b1, enc_b4, None)
            }
        }
        AccelPolicy::Hybrid {
            prefer_batch4,
            offload_encoder,
        } => {
            let loc_enc_b1 =
                try_open_loc_enc_b1(offload_encoder && in_bundle_or_unmanaged(&locenc_b1_id));
            let want_dit_b4 = prefer_batch4 && in_bundle_or_unmanaged(&locdit_b4_id);
            let want_enc_b4 =
                prefer_batch4 && offload_encoder && in_bundle_or_unmanaged(&locenc_b4_id);
            let (dit_b4, enc_b4) = try_open_b4(want_dit_b4, want_enc_b4, loc_enc_b1.is_some());
            (ep, dit_b4, loc_enc_b1, enc_b4, None)
        }
        AccelPolicy::FullAccel => {
            let loc_enc_b1 = try_open_loc_enc_b1(in_bundle_or_unmanaged(&locenc_b1_id));
            let lm_available = native_w4a16
                && loc_enc_b1.is_some()
                && in_bundle_or_unmanaged("voxcpm2.base_lm.p0")
                && in_bundle_or_unmanaged("voxcpm2.base_lm.p1")
                && in_bundle_or_unmanaged("voxcpm2.res_lm");
            let (ep_after_lm, lm_backbone) = if lm_available {
                try_open_full_lm(ep)
            } else {
                (ep, None)
            };
            finish_full(ep_after_lm, loc_enc_b1, lm_backbone)
        }
    };

    if dangling_ctx.get() {
        drop((loc_dit_b1, loc_dit_b4, loc_enc_b1, loc_enc_b4, lm_backbone));
        return VoxCpmHtpBundle {
            catalog: catalog.into_inner(),
            dangling_ctx: true,
            ..Default::default()
        };
    }

    VoxCpmHtpBundle {
        catalog: catalog.into_inner(),
        dangling_ctx: false,
        profile: ep,
        loc_dit_b1: Some(loc_dit_b1),
        loc_dit_b4,
        loc_enc_b1,
        loc_enc_b4,
        lm_backbone,
        health,
    }
}

/// Backward-compatible wrapper around [`resolve_voxcpm_accel_bundle`] for explicit `plugin_dir`
/// CLI/benchmark callers.
pub fn resolve_voxcpm_htp_bundle(
    profile: &DeviceProfile,
    cache_dir: &Path,
    model_fp: [u8; 16],
    dit_mean_mode: bool,
    config: &AccelOffloadConfig,
) -> VoxCpmHtpBundle {
    resolve_voxcpm_accel_bundle(
        profile,
        cache_dir,
        model_fp,
        dit_mean_mode,
        config,
        None,
    )
}
