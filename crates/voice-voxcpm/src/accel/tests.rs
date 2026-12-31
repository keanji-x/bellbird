use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use super::plugin::{LmSessionGate, LmSessionPermit};
use super::*;
use voice_hal::{ClusterRole, DeviceProfile, IsaFeatures, NpuCapability};
use voice_runtime::accel::{
    parse_android_staged_manifest, read_bundle_manifest_lm_max_seq,
    read_bundle_manifest_subgraphs, recover_resident_if_needed, select_execution_profile,
    AccelOffloadConfig, AccelPolicy, AccelTarget, ACCEL_STAGED_MANIFEST_FILENAME,
};

struct MockSolver {
    emit_nan: bool,
    batches: Vec<usize>,
}

impl PatchDiffusionSolver for MockSolver {
    fn backend_name(&self) -> &str {
        "mock-htp"
    }

    fn supported_batches(&self) -> &[usize] {
        &self.batches
    }

    fn solve_patches(
        &self,
        input: &PatchSolveInput<'_>,
        out_patches: &mut [f32],
        _pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        for (dst, &n) in out_patches.iter_mut().zip(input.init_noise.iter()) {
            *dst = if self.emit_nan { f32::NAN } else { n * 0.5 + 1.0 };
        }
        Ok(())
    }
}

#[test]
fn execution_profile_offload_flag_and_display() {
    let cpu = ExecutionProfile::CpuOnly;
    assert!(!cpu.uses_accel());
    assert!(!cpu.offloads_lm());
    assert_eq!(cpu.to_string(), "CpuOnly");

    let q69 = AccelTarget::from_tag("qnn:v69").unwrap();
    let htp = ExecutionProfile::HybridAccel(q69);
    assert!(htp.uses_accel());
    assert!(!htp.offloads_lm());
    assert_eq!(htp.to_string(), "HybridAccel(qnn:v69)");

    let q79 = AccelTarget::from_tag("qnn:v79").unwrap();
    let full = ExecutionProfile::FullAccel(q79);
    assert!(full.uses_accel());
    assert!(full.offloads_lm());
    assert_eq!(full.to_string(), "FullAccel(qnn:v79)");

    let vk = AccelTarget::from_tag("vulkan:adreno").unwrap();
    assert_eq!(ExecutionProfile::HybridAccel(vk).to_string(), "HybridAccel(vulkan:adreno)");
}

#[test]
fn checked_solver_validates_shapes_nan_and_cancellation() {
    let pool = ClusterThreadPool::with_cores(ClusterRole::AllNonLittle, vec![0]);
    let cancel = CancelToken::new();
    let mu = vec![0.1f32; 16];
    let cond = vec![0.2f32; 8]; // B=1, P=2, D=4
    let noise = vec![0.3f32; 8];
    let mut out = vec![0.0f32; 8];

    let good_solver = MockSolver {
        emit_nan: false,
        batches: vec![1],
    };
    let input = PatchSolveInput {
        batch_size: 1,
        patch_size: 2,
        feat_dim: 4,
        mu: &mu,
        prefix_cond: &cond,
        init_noise: &noise,
        steps: 6,
        cfg_scale: 2.0,
        use_cfg_zero_star: true,
        perf_hint: PerfHint::Balanced,
    };
    solve_patches_checked(&good_solver, &input, &mut out, &pool, &cancel).unwrap();
    assert!((out[0] - 1.15).abs() < 1e-6);

    // Shape mismatch rejected
    let mut short_out = vec![0.0f32; 4];
    assert!(matches!(
        solve_patches_checked(&good_solver, &input, &mut short_out, &pool, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));

    // Unsupported batch rejected
    let bad_batch = PatchSolveInput {
        batch_size: 2,
        ..input
    };
    assert!(matches!(
        solve_patches_checked(&good_solver, &bad_batch, &mut out, &pool, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));

    // NaN output rejected
    let nan_solver = MockSolver {
        emit_nan: true,
        batches: vec![1],
    };
    assert!(matches!(
        solve_patches_checked(&nan_solver, &input, &mut out, &pool, &cancel),
        Err(TtsError::Internal(_))
    ));

    // Cancelled token rejected
    cancel.cancel();
    assert_eq!(
        solve_patches_checked(&good_solver, &input, &mut out, &pool, &cancel),
        Err(TtsError::Cancelled)
    );
}

struct MockPatchEncoder {
    emit_nan: bool,
    max_b: usize,
}

impl PatchEncoder for MockPatchEncoder {
    fn backend_name(&self) -> &str {
        "mock-htp-locenc"
    }

    fn max_batch(&self) -> usize {
        self.max_b
    }

    fn encode_patches(
        &self,
        input: &PatchEncodeInput<'_>,
        out_lm_embed: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let h_lm = out_lm_embed.len() / input.batch_size;
        let pd = input.patch_size * input.feat_dim;
        for b in 0..input.batch_size {
            let sum: f32 = input.patch_feat[b * pd..(b + 1) * pd].iter().sum();
            for j in 0..h_lm {
                out_lm_embed[b * h_lm + j] = if self.emit_nan {
                    f32::NAN
                } else {
                    sum + j as f32
                };
            }
        }
        Ok(())
    }
}

#[test]
fn checked_patch_encoder_validates_shapes_batch_nan_and_cancellation() {
    let cancel = CancelToken::new();
    let good_enc = MockPatchEncoder {
        emit_nan: false,
        max_b: 4,
    };
    let feats = vec![1.0f32; 2 * 4 * 3]; // B=2, P=4, D=3 (sum per batch = 12.0)
    let mut out = vec![0.0f32; 2 * 8]; // B=2, H_lm=8
    let input = PatchEncodeInput {
        batch_size: 2,
        patch_size: 4,
        feat_dim: 3,
        patch_feat: &feats,
        perf_hint: PerfHint::Sustained,
    };
    encode_patches_checked(&good_enc, &input, &mut out, &cancel).unwrap();
    assert!((out[0] - 12.0).abs() < 1e-6);
    assert!((out[8 + 3] - 15.0).abs() < 1e-6);

    // Batch exceeding max_batch rejected
    let big_feats = vec![1.0f32; 5 * 4 * 3];
    let mut big_out = vec![0.0f32; 5 * 8];
    let bad_batch = PatchEncodeInput {
        batch_size: 5,
        patch_feat: &big_feats,
        ..input
    };
    assert!(matches!(
        encode_patches_checked(&good_enc, &bad_batch, &mut big_out, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));

    // Input length mismatch rejected
    let bad_in = PatchEncodeInput {
        patch_feat: &feats[..10],
        ..input
    };
    assert!(matches!(
        encode_patches_checked(&good_enc, &bad_in, &mut out, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));

    // Output length not multiple of batch_size rejected
    let mut bad_out = vec![0.0f32; 7];
    assert!(matches!(
        encode_patches_checked(&good_enc, &input, &mut bad_out, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));

    // NaN rejected
    let nan_enc = MockPatchEncoder {
        emit_nan: true,
        max_b: 4,
    };
    assert!(matches!(
        encode_patches_checked(&nan_enc, &input, &mut out, &cancel),
        Err(TtsError::Internal(_))
    ));

    // Cancelled token rejected
    cancel.cancel();
    assert_eq!(
        encode_patches_checked(&good_enc, &input, &mut out, &cancel),
        Err(TtsError::Cancelled)
    );
}

#[test]
fn resolve_htp_bundle_falls_back_gracefully_to_cpu_only() {
    let cache = Path::new("/tmp");
    let fp = [9u8; 16];
    let host_profile = DeviceProfile::from_classified("x86_64", IsaFeatures::default(), 4, vec![]);

    // 1. plugin_dir = None -> silent CpuOnly
    let b1 = resolve_voxcpm_accel_bundle(
        &host_profile,
        cache,
        fp,
        false,
        &AccelOffloadConfig {
            policy: AccelPolicy::Hybrid {
                prefer_batch4: true,
                offload_encoder: true,
            },
            plugin_dir: None,
            ..AccelOffloadConfig::default()
        },
        None,
    );
    assert_eq!(b1.profile, ExecutionProfile::CpuOnly);
    assert!(b1.loc_dit_b1.is_none());
    assert!(b1.loc_dit_b4.is_none());
    assert!(b1.loc_enc_b1.is_none());
    assert!(b1.loc_enc_b4.is_none());

    // 2. plugin_dir = Some(missing) on non-NPU host -> CpuOnly
    let missing = PathBuf::from("/tmp/voice-models-missing-plugin-9999");
    let b2 = resolve_voxcpm_accel_bundle(
        &host_profile,
        cache,
        fp,
        false,
        &AccelOffloadConfig {
            policy: AccelPolicy::Hybrid {
                prefer_batch4: false,
                offload_encoder: false,
            },
            plugin_dir: Some(missing.clone()),
            ..AccelOffloadConfig::default()
        },
        None,
    );
    assert_eq!(b2.profile, ExecutionProfile::CpuOnly);
    assert!(b2.loc_dit_b1.is_none());

    // 3. plugin_dir = Some(missing) on simulated Qualcomm NPU -> exercises dlopen path & falls back
    let qcom_profile = host_profile.with_npu(NpuCapability::qualcomm(69, true));
    let b3 = resolve_voxcpm_accel_bundle(
        &qcom_profile,
        cache,
        fp,
        false,
        &AccelOffloadConfig {
            policy: AccelPolicy::Auto,
            plugin_dir: Some(missing),
            ..AccelOffloadConfig::default()
        },
        None,
    );
    assert_eq!(b3.profile, ExecutionProfile::CpuOnly);
    assert!(b3.loc_dit_b1.is_none());
    assert!(b3.loc_enc_b1.is_none());
}

#[test]
fn accel_policy_parse_display_and_manifest_reader_bounds() {
    // 1. Canonical and alias parsing (case-insensitive, trimmed).
    assert_eq!(AccelPolicy::parse("auto").unwrap(), AccelPolicy::Auto);
    assert_eq!(AccelPolicy::parse("  AUTO ").unwrap(), AccelPolicy::Auto);
    assert_eq!(AccelPolicy::parse("cpu").unwrap(), AccelPolicy::CpuOnly);
    assert_eq!(AccelPolicy::parse("CPU-ONLY").unwrap(), AccelPolicy::CpuOnly);
    assert_eq!(
        AccelPolicy::parse("hybrid").unwrap(),
        AccelPolicy::Hybrid {
            prefer_batch4: false,
            offload_encoder: true,
        }
    );
    assert_eq!(
        AccelPolicy::parse("hybrid-b1").unwrap(),
        AccelPolicy::Hybrid {
            prefer_batch4: false,
            offload_encoder: true,
        }
    );
    assert_eq!(
        AccelPolicy::parse("hybrid-b4").unwrap(),
        AccelPolicy::Hybrid {
            prefer_batch4: true,
            offload_encoder: true,
        }
    );
    assert_eq!(AccelPolicy::parse("full").unwrap(), AccelPolicy::FullAccel);
    assert_eq!(
        AccelPolicy::parse("Full-Accel").unwrap(),
        AccelPolicy::FullAccel
    );

    // 2. Display formatting & canonical round-trips.
    for p in [
        AccelPolicy::Auto,
        AccelPolicy::CpuOnly,
        AccelPolicy::Hybrid {
            prefer_batch4: false,
            offload_encoder: true,
        },
        AccelPolicy::Hybrid {
            prefer_batch4: true,
            offload_encoder: true,
        },
        AccelPolicy::FullAccel,
    ] {
        assert_eq!(AccelPolicy::parse(&p.to_string()).unwrap(), p);
    }
    assert_eq!(
        AccelPolicy::Hybrid {
            prefer_batch4: false,
            offload_encoder: false,
        }
        .to_string(),
        "hybrid-b1(no-locenc)"
    );
    assert_eq!(
        AccelPolicy::Hybrid {
            prefer_batch4: true,
            offload_encoder: false,
        }
        .to_string(),
        "hybrid-b4(no-locenc)"
    );

    // 3. Invalid strings rejected cleanly.
    for bad in ["", "turbo", "npu", "hybrid-b2", "full_accel"] {
        assert!(matches!(
            AccelPolicy::parse(bad),
            Err(TtsError::InvalidArgument(_))
        ));
    }

    // 4. `read_bundle_manifest_subgraphs` supports both object and array forms and rejects malformed/oversized.
    let dir = std::env::temp_dir().join(format!(
        "bellbird_manifest_reader_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    // Missing -> None
    assert!(read_bundle_manifest_subgraphs(&dir, VOXCPM2_OBSERVATION_OPS).is_none());

    // Production object form
    std::fs::write(
        dir.join("accel_bundle_manifest.json"),
        r#"{"schema_version":1,"subgraphs":{"voxcpm2.locdit.b1":{"files":{}},"voxcpm2.locenc.b1":{"files":{}}}}"#,
    )
    .unwrap();
    let mut got_obj = read_bundle_manifest_subgraphs(&dir, VOXCPM2_OBSERVATION_OPS).unwrap();
    got_obj.sort();
    assert_eq!(got_obj, vec!["voxcpm2.locdit.b1", "voxcpm2.locenc.b1"]);

    // Flat string array form
    std::fs::write(
        dir.join("accel_bundle_manifest.json"),
        r#"{"schema_version":1,"subgraphs":["voxcpm2.locdit.b1","voxcpm2.locdit.b4"]}"#,
    )
    .unwrap();
    assert_eq!(
        read_bundle_manifest_subgraphs(&dir, VOXCPM2_OBSERVATION_OPS).unwrap(),
        vec!["voxcpm2.locdit.b1", "voxcpm2.locdit.b4"]
    );

    // Malformed / empty / non-string array / oversized (> 64 KiB) -> None
    for bad_json in [
        "{not json".to_string(),
        r#"{"subgraphs":[]}"#.to_string(),
        r#"{"subgraphs":{}}"#.to_string(),
        r#"{"subgraphs":[123]}"#.to_string(),
        format!(r#"{{"subgraphs":["a"],"pad":"{}"}}"#, "x".repeat(65 * 1024)),
    ] {
        std::fs::write(dir.join("accel_bundle_manifest.json"), bad_json).unwrap();
        assert!(read_bundle_manifest_subgraphs(&dir, VOXCPM2_OBSERVATION_OPS).is_none());
    }

    // 5. `read_bundle_manifest_lm_max_seq` parses valid compile_options.lm_max_seq and ignores invalid/legacy.
    std::fs::write(
        dir.join("accel_bundle_manifest.json"),
        r#"{"schema_version":1,"compile_options":{"htp_arch":"v79","lm_max_seq":512},"subgraphs":{"voxcpm2.base_lm.p0":{"files":{}}}}"#,
    )
    .unwrap();
    assert_eq!(read_bundle_manifest_lm_max_seq(&dir), Some(512));

    std::fs::write(
        dir.join("accel_bundle_manifest.json"),
        r#"{"schema_version":1,"compile_options":{"htp_arch":"v79"},"subgraphs":{"voxcpm2.base_lm.p0":{"files":{}}}}"#,
    )
    .unwrap();
    assert_eq!(read_bundle_manifest_lm_max_seq(&dir), None);

    for bad_kv in ["0", "32", "99999", "\"512\""] {
        std::fs::write(
            dir.join("accel_bundle_manifest.json"),
            format!(
                r#"{{"schema_version":1,"compile_options":{{"lm_max_seq":{bad_kv}}},"subgraphs":{{"voxcpm2.base_lm.p0":{{"files":{{}}}}}}}}"#
            ),
        )
        .unwrap();
        assert_eq!(read_bundle_manifest_lm_max_seq(&dir), None);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pr1_device_compatibility_and_poison_regression_matrix() {
    // Case 1: v69 device identified via Android SoC property (sysfs unreadable) + v69/v81 bundle -> selects qnn:v69, never qnn:v81.
    let hal_v69_arch = NpuCapability::resolve_qualcomm_arch(Some("SM8475"), None, None);
    assert_eq!(hal_v69_arch, Some(69));
    let hal_v69 = NpuCapability::qualcomm(69, true);
    let (ep, reason) = select_execution_profile(hal_v69, Ok(("qnn", "qnn:v69")), true, false);
    assert_eq!(ep, ExecutionProfile::HybridAccel(AccelTarget::from_tag("qnn:v69").unwrap()));
    assert_eq!(reason, "ok");

    // Case 2: v69 device + v81-only bundle -> probe mismatch / conflict -> CpuOnly.
    let (ep, reason) = select_execution_profile(hal_v69, Err("missing v69 pair"), true, false);
    assert_eq!(ep, ExecutionProfile::CpuOnly);
    assert_eq!(reason, "plugin_probe_failed");

    // Case 3: Conflicting probe results (HAL qnn:v69 vs plugin qnn:v81) -> CpuOnly.
    let (ep, reason) = select_execution_profile(hal_v69, Ok(("qnn", "qnn:v81")), true, false);
    assert_eq!(ep, ExecutionProfile::CpuOnly);
    assert_eq!(reason, "target_conflict");

    // Case 4a: Denied / unknown device -> CpuOnly.
    let unknown = NpuCapability::default();
    let (ep, reason) = select_execution_profile(unknown, Ok(("qnn", "qnn:v79")), true, false);
    assert_eq!(ep, ExecutionProfile::CpuOnly);
    assert_eq!(reason, "unclassified_soc");

    // Case 4b: Non-Qualcomm AllowSelfProbe rejects QNN, accepts Vulkan.
    let mtk = NpuCapability::allow_self_probe("mediatek");
    let (ep, reason) = select_execution_profile(mtk, Ok(("qnn", "qnn:v79")), true, false);
    assert_eq!(ep, ExecutionProfile::CpuOnly);
    assert_eq!(reason, "qnn_requires_hal_auth");
    let (ep, reason) = select_execution_profile(mtk, Ok(("vulkan", "vulkan:mali")), true, false);
    assert_eq!(
        ep,
        ExecutionProfile::HybridAccel(AccelTarget::from_tag("vulkan:mali").unwrap())
    );
    assert_eq!(reason, "ok");

    // Case 5: Failed graph initialization -> CpuOnly.
    let (ep, reason) = select_execution_profile(hal_v69, Ok(("qnn", "qnn:v69")), false, false);
    assert_eq!(ep, ExecutionProfile::CpuOnly);
    assert_eq!(reason, "graph_init_failed");

    // Case 6: Poisoned backend after runtime error -> CpuOnly on subsequent request.
    let health = AccelBackendHealth::new();
    assert!(!health.is_poisoned());
    health.poison();
    assert!(health.is_poisoned());
    let (ep, reason) =
        select_execution_profile(hal_v69, Ok(("qnn", "qnn:v69")), true, health.is_poisoned());
    assert_eq!(ep, ExecutionProfile::CpuOnly);
    assert_eq!(reason, "backend_poisoned");
}

#[test]
fn guarded_execution_serializes_poison_and_cancellation_for_queued_streams() {
    use std::sync::atomic::AtomicUsize;
    use std::sync::Barrier;

    let health = Arc::new(AccelBackendHealth::new());
    let calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));

    let h1 = Arc::clone(&health);
    let c1 = Arc::clone(&calls);
    let e1 = Arc::clone(&entered);
    let r1 = Arc::clone(&release);
    let tok1 = CancelToken::new();
    let t1 = std::thread::spawn(move || {
        h1.execute_guarded("LocDiT", "mock-htp", &tok1, || {
            c1.fetch_add(1, Ordering::SeqCst);
            e1.wait();
            r1.wait();
            Err("simulated device fault".into())
        })
    });

    // Wait until stream A holds exec_lock inside the failing device call.
    entered.wait();

    // Stream B queues behind exec_lock while health still looks healthy, then must see
    // poisoned immediately upon acquiring exec_lock without invoking the failing backend.
    let h2 = Arc::clone(&health);
    let c2 = Arc::clone(&calls);
    let tok2 = CancelToken::new();
    let t2 = std::thread::spawn(move || {
        h2.execute_guarded("LocDiT", "mock-htp", &tok2, || {
            c2.fetch_add(1, Ordering::SeqCst);
            Ok(true)
        })
    });

    // Give stream B a moment to block on exec_lock before releasing stream A.
    std::thread::sleep(std::time::Duration::from_millis(20));
    release.wait();

    let res1 = t1.join().unwrap();
    let res2 = t2.join().unwrap();
    assert!(matches!(res1, Err(TtsError::Internal(ref m)) if m.contains("simulated device fault")));
    assert!(matches!(res2, Err(TtsError::Internal(ref m)) if m.contains("disabled after prior backend failure")));
    assert!(health.is_poisoned());
    assert_eq!(calls.load(Ordering::SeqCst), 1, "queued stream B must never re-enter failing handle");

    // Also verify a cancelled caller waiting on a healthy backend does not invoke the device.
    let healthy = Arc::new(AccelBackendHealth::new());
    let calls2 = Arc::new(AtomicUsize::new(0));
    let entered2 = Arc::new(Barrier::new(2));
    let release2 = Arc::new(Barrier::new(2));
    let ha = Arc::clone(&healthy);
    let ca = Arc::clone(&calls2);
    let ea = Arc::clone(&entered2);
    let ra = Arc::clone(&release2);
    let toka = CancelToken::new();
    let ta = std::thread::spawn(move || {
        ha.execute_guarded("LocEnc", "mock-htp", &toka, || {
            ca.fetch_add(1, Ordering::SeqCst);
            ea.wait();
            ra.wait();
            Ok(true)
        })
    });
    entered2.wait();

    let hb = Arc::clone(&healthy);
    let cb = Arc::clone(&calls2);
    let tokb = CancelToken::new();
    let tokb_cancel = tokb.clone();
    let tb = std::thread::spawn(move || {
        hb.execute_guarded("LocEnc", "mock-htp", &tokb, || {
            cb.fetch_add(1, Ordering::SeqCst);
            Ok(true)
        })
    });
    std::thread::sleep(std::time::Duration::from_millis(20));
    tokb_cancel.cancel();
    release2.wait();

    assert!(ta.join().unwrap().is_ok());
    assert_eq!(tb.join().unwrap(), Err(TtsError::Cancelled));
    assert!(!healthy.is_poisoned());
    assert_eq!(calls2.load(Ordering::SeqCst), 1);
}

#[test]
fn lm_session_gate_rejects_contending_stream_and_recovers_after_drop() {
    use std::sync::Barrier;

    struct MockStatefulLm {
        gate: LmSessionGate,
        health: Arc<AccelBackendHealth>,
        trace: Arc<std::sync::Mutex<Vec<(char, usize)>>>,
    }

    struct MockStatefulSession<'a> {
        _permit: LmSessionPermit<'a>,
        trace: Arc<std::sync::Mutex<Vec<(char, usize)>>>,
        tag: char,
    }

    impl LmBackboneSession for MockStatefulSession<'_> {
        fn max_seq(&self) -> usize {
            16
        }

        fn step_base(
            &mut self,
            _x_in: &[f32],
            pos: usize,
            _cos_t: &[f32],
            _sin_t: &[f32],
            _perf_hint: PerfHint,
            x_out: &mut [f32],
            _cancel: &CancelToken,
        ) -> Result<(), TtsError> {
            self.trace.lock().unwrap().push((self.tag, pos));
            x_out.fill(pos as f32);
            Ok(())
        }

        fn step_res(
            &mut self,
            _x_in: &[f32],
            pos: usize,
            _perf_hint: PerfHint,
            x_out: &mut [f32],
            _cancel: &CancelToken,
        ) -> Result<(), TtsError> {
            x_out.fill(pos as f32);
            Ok(())
        }
    }

    let lm = Arc::new(MockStatefulLm {
        gate: LmSessionGate::default(),
        health: Arc::new(AccelBackendHealth::new()),
        trace: Arc::new(std::sync::Mutex::new(Vec::new())),
    });
    let acquired = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));

    // Stream A holds the stateful LM session while blocked in a slow downstream callback.
    let lm_a = Arc::clone(&lm);
    let acq_a = Arc::clone(&acquired);
    let rel_a = Arc::clone(&release);
    let tok_a = CancelToken::new();
    let t_a = std::thread::spawn(move || -> Result<(), TtsError> {
        let permit = lm_a.gate.try_acquire("mock-htp", &lm_a.health, &tok_a)?;
        let mut sess = MockStatefulSession {
            _permit: permit,
            trace: Arc::clone(&lm_a.trace),
            tag: 'A',
        };
        let mut out = [0.0f32; 4];
        sess.step_base(&[0.0; 4], 0, &[0.0; 2], &[0.0; 2], PerfHint::Balanced, &mut out, &tok_a)?;
        acq_a.wait();
        // Simulate slow consumer backpressure; re-entrant attempt from same thread also fails fast.
        assert!(matches!(
            lm_a.gate.try_acquire("mock-htp", &lm_a.health, &tok_a),
            Err(TtsError::Internal(ref m)) if m.contains("busy")
        ));
        rel_a.wait();
        sess.step_base(&[0.0; 4], 1, &[0.0; 2], &[0.0; 2], PerfHint::Balanced, &mut out, &tok_a)?;
        sess.step_res(&[0.0; 4], 1, PerfHint::Balanced, &mut out, &tok_a)?;
        Ok(())
    });

    // Wait deterministically until Stream A owns the lease (zero timing assumptions).
    acquired.wait();

    // Stream B requests synthesis while A is stalled -> immediate bounded busy rejection.
    let tok_b = CancelToken::new();
    assert!(matches!(
        lm.gate.try_acquire("mock-htp", &lm.health, &tok_b),
        Err(TtsError::Internal(ref m)) if m.contains("busy")
    ));

    // Pre-cancelled caller reports Cancelled rather than busy.
    let tok_c = CancelToken::new();
    tok_c.cancel();
    assert_eq!(
        lm.gate.try_acquire("mock-htp", &lm.health, &tok_c).err(),
        Some(TtsError::Cancelled)
    );

    // Release Stream A -> permit drops cleanly and subsequent Stream D acquires and runs.
    release.wait();
    t_a.join().unwrap().unwrap();

    let tok_d = CancelToken::new();
    {
        let permit = lm.gate.try_acquire("mock-htp", &lm.health, &tok_d).unwrap();
        let mut sess = MockStatefulSession {
            _permit: permit,
            trace: Arc::clone(&lm.trace),
            tag: 'D',
        };
        let mut out = [0.0f32; 4];
        sess.step_base(&[0.0; 4], 0, &[0.0; 2], &[0.0; 2], PerfHint::Balanced, &mut out, &tok_d)
            .unwrap();
    }

    assert_eq!(
        *lm.trace.lock().unwrap(),
        vec![('A', 0), ('A', 1), ('D', 0)],
        "stateful LM utterances must never interleave KV writes"
    );

    // Poisoned health must reject subsequent acquisition immediately.
    lm.health.poison();
    let tok_e = CancelToken::new();
    assert!(matches!(
        lm.gate.try_acquire("mock-htp", &lm.health, &tok_e),
        Err(TtsError::Internal(ref m)) if m.contains("disabled after prior backend failure")
    ));
}

#[test]
fn lm_backbone_default_prefill_validates_bounds_slices_and_partitions_tokens() {
    struct BaseStepRecord {
        pos: usize,
        x_in: Vec<f32>,
        cos_t: Vec<f32>,
        sin_t: Vec<f32>,
    }

    struct RecordingSession {
        max_seq: usize,
        base_calls: Vec<BaseStepRecord>,
        res_calls: Vec<(usize, Vec<f32>)>,
    }

    impl LmBackboneSession for RecordingSession {
        fn max_seq(&self) -> usize {
            self.max_seq
        }

        fn step_base(
            &mut self,
            x_in: &[f32],
            pos: usize,
            cos_t: &[f32],
            sin_t: &[f32],
            _perf_hint: PerfHint,
            x_out: &mut [f32],
            _cancel: &CancelToken,
        ) -> Result<(), TtsError> {
            self.base_calls.push(BaseStepRecord {
                pos,
                x_in: x_in.to_vec(),
                cos_t: cos_t.to_vec(),
                sin_t: sin_t.to_vec(),
            });
            for (dst, &src) in x_out.iter_mut().zip(x_in.iter()) {
                *dst = src + pos as f32 * 100.0 + cos_t[0] - sin_t[0];
            }
            Ok(())
        }

        fn step_res(
            &mut self,
            x_in: &[f32],
            pos: usize,
            _perf_hint: PerfHint,
            x_out: &mut [f32],
            _cancel: &CancelToken,
        ) -> Result<(), TtsError> {
            self.res_calls.push((pos, x_in.to_vec()));
            for (dst, &src) in x_out.iter_mut().zip(x_in.iter()) {
                *dst = src * 2.0 + pos as f32;
            }
            Ok(())
        }
    }

    let cancel = CancelToken::new();
    let mut sess = RecordingSession {
        max_seq: 8,
        base_calls: Vec::new(),
        res_calls: Vec::new(),
    };

    // Happy path: 3 tokens of H=4, HD=2 starting at pos=2.
    let x_in = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    ];
    let cos_t = vec![0.5, 0.25, 1.5, 1.25, 2.5, 2.25];
    let sin_t = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let mut out_base = vec![0.0f32; 12];
    sess.prefill_base(
        &x_in,
        2,
        3,
        &cos_t,
        &sin_t,
        PerfHint::Balanced,
        &mut out_base,
        &cancel,
    )
    .unwrap();
    assert_eq!(sess.base_calls.len(), 3);
    assert_eq!(sess.base_calls[0].pos, 2);
    assert_eq!(sess.base_calls[1].pos, 3);
    assert_eq!(sess.base_calls[2].pos, 4);
    assert_eq!(sess.base_calls[1].x_in, vec![5.0, 6.0, 7.0, 8.0]);
    assert_eq!(sess.base_calls[2].cos_t, vec![2.5, 2.25]);
    assert_eq!(sess.base_calls[2].sin_t, vec![0.5, 0.6]);
    assert!((out_base[0] - (1.0 + 200.0 + 0.5 - 0.1)).abs() < 1e-6);
    assert!((out_base[8] - (9.0 + 400.0 + 2.5 - 0.5)).abs() < 1e-6);

    let mut out_res = vec![0.0f32; 12];
    sess.prefill_res(&x_in, 2, 3, PerfHint::Balanced, &mut out_res, &cancel)
        .unwrap();
    assert_eq!(sess.res_calls.len(), 3);
    assert_eq!(sess.res_calls[2], (4, vec![9.0, 10.0, 11.0, 12.0]));
    assert!((out_res[8] - (18.0 + 4.0)).abs() < 1e-6);

    // seq_len == 0 is a no-op.
    sess.base_calls.clear();
    sess.res_calls.clear();
    sess.prefill_base(&[], 0, 0, &[], &[], PerfHint::Balanced, &mut [], &cancel)
        .unwrap();
    sess.prefill_res(&[], 0, 0, PerfHint::Balanced, &mut [], &cancel)
        .unwrap();
    assert!(sess.base_calls.is_empty() && sess.res_calls.is_empty());

    // Bounds exceed max_seq -> atomic failure with 0 calls to step_base/step_res.
    assert!(matches!(
        sess.prefill_base(&x_in, 6, 3, &cos_t, &sin_t, PerfHint::Balanced, &mut out_base, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));
    assert!(matches!(
        sess.prefill_res(&x_in, 6, 3, PerfHint::Balanced, &mut out_res, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));
    // usize::MAX overflow -> atomic failure with 0 calls.
    assert!(matches!(
        sess.prefill_base(&x_in, usize::MAX, 3, &cos_t, &sin_t, PerfHint::Balanced, &mut out_base, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));
    assert!(matches!(
        sess.prefill_res(&x_in, usize::MAX, 3, PerfHint::Balanced, &mut out_res, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));
    assert!(sess.base_calls.is_empty() && sess.res_calls.is_empty());

    // Non-multiple / mismatched / empty slices rejected upfront.
    let mut bad_out = vec![0.0f32; 10];
    assert!(matches!(
        sess.prefill_base(&x_in[..10], 0, 3, &cos_t, &sin_t, PerfHint::Balanced, &mut bad_out, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));
    assert!(matches!(
        sess.prefill_base(&x_in, 0, 3, &cos_t, &sin_t[..4], PerfHint::Balanced, &mut out_base, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));
    assert!(matches!(
        sess.prefill_base(&[], 0, 2, &[], &[], PerfHint::Balanced, &mut [], &cancel),
        Err(TtsError::InvalidArgument(_))
    ));
    assert!(matches!(
        sess.prefill_res(&x_in, 0, 3, PerfHint::Balanced, &mut bad_out, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));
    assert!(sess.base_calls.is_empty() && sess.res_calls.is_empty());

    // Pre-cancelled token returns Cancelled immediately.
    let cancelled = CancelToken::new();
    cancelled.cancel();
    assert_eq!(
        sess.prefill_base(&x_in, 0, 3, &cos_t, &sin_t, PerfHint::Balanced, &mut out_base, &cancelled),
        Err(TtsError::Cancelled)
    );
    assert_eq!(
        sess.prefill_res(&x_in, 0, 3, PerfHint::Balanced, &mut out_res, &cancelled),
        Err(TtsError::Cancelled)
    );
    assert!(sess.base_calls.is_empty() && sess.res_calls.is_empty());
}

#[test]
fn shared_cfm_euler_cfg_solver_step_boundaries_lane_isolation_and_cancel() {
    use crate::solve_cfm_euler_cfg;

    let cancel = CancelToken::new();
    let patch_elems = 8;
    let init = vec![0.25f32; patch_elems];
    let mut vel = vec![0.0f32; 2 * patch_elems];
    let mut out = vec![0.0f32; patch_elems];

    // 1. Out-of-range steps rejected upfront.
    assert!(matches!(
        solve_cfm_euler_cfg(1, patch_elems, &init, 0, 2.0, true, &mut vel, &mut out, &cancel, |_, _, _, _| Ok(())),
        Err(TtsError::InvalidArgument(_))
    ));
    assert!(matches!(
        solve_cfm_euler_cfg(1, patch_elems, &init, 101, 2.0, true, &mut vel, &mut out, &cancel, |_, _, _, _| Ok(())),
        Err(TtsError::InvalidArgument(_))
    ));

    // 2. Exact zero_init_steps boundaries for steps in {1, 2, 6, 48, 49, 100}.
    for &(steps, expected_zero_skip) in &[(1, 1), (2, 1), (6, 1), (48, 1), (49, 2), (100, 4)] {
        let mut calls_zero = 0usize;
        solve_cfm_euler_cfg(
            1,
            patch_elems,
            &init,
            steps,
            2.0,
            true,
            &mut vel,
            &mut out,
            &cancel,
            |_t, _dt, x, v| {
                calls_zero += 1;
                for i in 0..patch_elems {
                    v[i] = x[i] * 0.5 + 0.1;
                    v[patch_elems + i] = x[i] * 0.25 - 0.05;
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls_zero, steps - expected_zero_skip, "steps={steps} cfg_zero_star=true");

        let mut calls_plain = 0usize;
        solve_cfm_euler_cfg(
            1,
            patch_elems,
            &init,
            steps,
            2.0,
            false,
            &mut vel,
            &mut out,
            &cancel,
            |_t, _dt, x, v| {
                calls_plain += 1;
                for i in 0..patch_elems {
                    v[i] = x[i] * 0.5 + 0.1;
                    v[patch_elems + i] = x[i] * 0.25 - 0.05;
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls_plain, steps, "steps={steps} cfg_zero_star=false must never skip");
    }

    // 3. Per-lane B4 isolation: lane 0 matches B=1 bit-for-bit regardless of distinct lane 1..3 inputs.
    let mut b1_out = vec![0.0f32; patch_elems];
    let mut b1_vel = vec![0.0f32; 2 * patch_elems];
    let b1_init: Vec<f32> = (0..patch_elems).map(|i| 0.1 * (i as f32 + 1.0)).collect();
    solve_cfm_euler_cfg(
        1,
        patch_elems,
        &b1_init,
        6,
        2.0,
        true,
        &mut b1_vel,
        &mut b1_out,
        &cancel,
        |t, _dt, x, v| {
            for i in 0..patch_elems {
                v[i] = x[i] * 0.3 + t;
                v[patch_elems + i] = x[i] * 0.1 - 0.2 * t;
            }
            Ok(())
        },
    )
    .unwrap();

    let mut b4_init = vec![0.0f32; 4 * patch_elems];
    b4_init[..patch_elems].copy_from_slice(&b1_init);
    for lane in 1..4 {
        for i in 0..patch_elems {
            b4_init[lane * patch_elems + i] = -3.0 * (lane as f32) + 0.07 * (i as f32);
        }
    }
    let mut b4_vel = vec![0.0f32; 4 * 2 * patch_elems];
    let mut b4_out = vec![0.0f32; 4 * patch_elems];
    solve_cfm_euler_cfg(
        4,
        patch_elems,
        &b4_init,
        6,
        2.0,
        true,
        &mut b4_vel,
        &mut b4_out,
        &cancel,
        |t, _dt, x, v| {
            for lane in 0..4 {
                for i in 0..patch_elems {
                    let xv = x[lane * patch_elems + i];
                    v[lane * 2 * patch_elems + i] = xv * 0.3 + t;
                    v[lane * 2 * patch_elems + patch_elems + i] = xv * 0.1 - 0.2 * t;
                }
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(&b4_out[..patch_elems], b1_out.as_slice());

    // 4. Mid-loop cancellation stops subsequent steps cleanly without erroring as Internal.
    let cancel_mid = CancelToken::new();
    let mut executed = 0usize;
    let err = solve_cfm_euler_cfg(
        1,
        patch_elems,
        &b1_init,
        6,
        2.0,
        false,
        &mut b1_vel,
        &mut b1_out,
        &cancel_mid,
        |_t, _dt, _x, v| {
            executed += 1;
            v.fill(0.1);
            if executed == 2 {
                cancel_mid.cancel();
            }
            Ok(())
        },
    )
    .unwrap_err();
    assert_eq!(err, TtsError::Cancelled);
    assert_eq!(executed, 2);
}

#[cfg(all(unix, not(target_os = "android")))]
#[test]
fn plugin_locdit_v3_single_step_matches_rust_math_handles_b4_padding_cancel_and_poison() {
    use std::process::Command;
    use voice_hal::plugin_abi::{AccelPluginLibrary, AccelSubgraphHandle};

    let dir = std::env::temp_dir().join(format!(
        "voice_models_locdit_v3_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let src = dir.join("mock_v3.c");
    let so = dir.join("libvoice_plugin_mock.so");
    std::fs::write(
        &src,
        r#"
        #include "voice_accel_plugin.h"
        #include <math.h>
        #include <stdlib.h>
        #include <string.h>

        typedef struct {
            uint32_t static_batch;
            int inject_nan_on_step;
            int calls;
        } MockHandle;

        int32_t voice_accel_probe_v3(const char* rdir, const char* req, VoiceAccelInfo* out) {
            (void)rdir; (void)req;
            if (!out) return VOICE_ACCEL_ERR_INVALID;
            memset(out, 0, sizeof(*out));
            out->abi_version = VOICE_ACCEL_ABI_VERSION;
            out->max_batch = 4;
            out->flags = VOICE_ACCEL_FLAG_BALANCED;
            strcpy(out->backend_id, "mock");
            strcpy(out->target_tag, "mock:v1");
            strcpy(out->backend_name, "mock-v1");
            return VOICE_ACCEL_OK;
        }

        int32_t voice_accel_open_v3(
            const char* rdir, const char* cdir, const uint8_t fp[16],
            const char* sg, const VoiceAccelOpenConfig* cfg, void** out_h
        ) {
            (void)rdir; (void)cdir; (void)fp; (void)cfg;
            if (!sg || !out_h) return VOICE_ACCEL_ERR_INVALID;
            MockHandle* h = (MockHandle*)calloc(1, sizeof(MockHandle));
            if (strcmp(sg, "voxcpm2.locdit.b1") == 0) {
                h->static_batch = 1;
            } else if (strcmp(sg, "voxcpm2.locdit.b4") == 0) {
                h->static_batch = 4;
            } else if (strcmp(sg, "voxcpm2.locdit.nan") == 0) {
                h->static_batch = 1;
                h->inject_nan_on_step = 1;
            } else {
                free(h);
                *out_h = NULL;
                return VOICE_ACCEL_ERR_UNSUP;
            }
            *out_h = h;
            return VOICE_ACCEL_OK;
        }

        int32_t voice_accel_run_v3(
            void* handle, const VoiceAccelRunParams* params,
            const VoiceTensorIn* ins, uint32_t n_in,
            const VoiceTensorOut* outs, uint32_t n_out
        ) {
            MockHandle* h = (MockHandle*)handle;
            if (!h || !params || n_in != 5 || n_out != 1) return VOICE_ACCEL_ERR_INVALID;
            if (params->seq_pos != 0 || params->flags != 0) return VOICE_ACCEL_ERR_INVALID;
            const float* x = ins[0].data;
            const float* mu = ins[1].data;
            const float* cond = ins[2].data;
            const float* sin_t = ins[3].data;
            const float* sin_dt = ins[4].data;
            float* vel = outs[0].data;
            h->calls += 1;

            // Verify native rank layout!
            if (h->static_batch == 1) {
                if (ins[0].rank != 2 || ins[0].dims[0] != 4 || ins[0].dims[1] != 64) return VOICE_ACCEL_ERR_INVALID;
                if (ins[1].rank != 2 || ins[1].dims[0] != 2 || ins[1].dims[1] != 1024) return VOICE_ACCEL_ERR_INVALID;
                if (outs[0].rank != 2 || outs[0].dims[0] != 8 || outs[0].dims[1] != 64) return VOICE_ACCEL_ERR_INVALID;
            } else {
                if (ins[0].rank != 3 || ins[0].dims[0] != 4 || ins[0].dims[1] != 4 || ins[0].dims[2] != 64) return VOICE_ACCEL_ERR_INVALID;
                if (ins[1].rank != 3 || ins[1].dims[0] != 4 || ins[1].dims[1] != 2 || ins[1].dims[2] != 1024) return VOICE_ACCEL_ERR_INVALID;
                if (outs[0].rank != 3 || outs[0].dims[0] != 4 || outs[0].dims[1] != 8 || outs[0].dims[2] != 64) return VOICE_ACCEL_ERR_INVALID;
                // Verify inactive lanes [batch_size..4) are cleanly zero-padded!
                for (uint32_t b = params->batch_size; b < 4; ++b) {
                    for (uint32_t j = 0; j < 256; ++j) {
                        if (x[b * 256 + j] != 0.0f || cond[b * 256 + j] != 0.0f) return VOICE_ACCEL_ERR_INVALID;
                    }
                    for (uint32_t j = 0; j < 2048; ++j) {
                        if (mu[b * 2048 + j] != 0.0f) return VOICE_ACCEL_ERR_INVALID;
                    }
                }
            }
            if (ins[3].rank != 2 || ins[3].dims[0] != 1 || ins[3].dims[1] != 1024) return VOICE_ACCEL_ERR_INVALID;
            if (ins[4].rank != 2 || ins[4].dims[0] != 1 || ins[4].dims[1] != 1024) return VOICE_ACCEL_ERR_INVALID;

            if (h->inject_nan_on_step && h->calls == 1) {
                vel[0] = NAN;
                return VOICE_ACCEL_OK;
            }

            const float t_bias = 0.05f * sin_t[0] + 0.02f * sin_dt[512];
            for (uint32_t b = 0; b < h->static_batch; ++b) {
                for (uint32_t j = 0; j < 256; ++j) {
                    const float xv = x[b * 256 + j];
                    const float cv = cond[b * 256 + j];
                    const float mv = mu[b * 2048 + j];
                    vel[b * 512 + j] = 0.25f * xv + 0.1f * cv + 0.05f * mv + t_bias;
                    vel[b * 512 + 256 + j] = 0.15f * xv + 0.1f * cv + t_bias;
                }
            }
            return VOICE_ACCEL_OK;
        }

        void voice_accel_close_v3(void* handle) { free(handle); }
        const char* voice_accel_last_error_v3(void* handle) { (void)handle; return "mock_err"; }
        "#,
    )
    .unwrap();

    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("voice-hal")
        .join("include");
    let status = Command::new("cc")
        .args(["-shared", "-fPIC", "-I"])
        .arg(&include_dir)
        .arg(&src)
        .arg("-o")
        .arg(&so)
        .status()
        .expect("compile mock v3 plugin");
    assert!(status.success());

    let lib = Arc::new(AccelPluginLibrary::load_backend(&dir, "mock", None).unwrap());
    let fp = [0x42u8; 16];
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
    let cancel = CancelToken::new();

    // 1. B1 and B4 (with batch_size=2 padded to 4) must agree bit-for-bit on active lane 0!
    let h_b1 = AccelSubgraphHandle::open(Arc::clone(&lib), &dir, &dir, fp, "voxcpm2.locdit.b1").unwrap();
    let h_b4 = AccelSubgraphHandle::open(Arc::clone(&lib), &dir, &dir, fp, "voxcpm2.locdit.b4").unwrap();
    let solver_b1 = PluginLocDiTSolver::with_max_batch(h_b1, fp, 1);
    let solver_b4 = PluginLocDiTSolver::with_max_batch(h_b4, fp, 4);

    let mu1: Vec<f32> = (0..2048).map(|i| (i as f32) * 1e-4).collect();
    let cond1: Vec<f32> = (0..256).map(|i| (i as f32) * 1e-3).collect();
    let noise1: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 1e-2).collect();
    let mut out1 = vec![0.0f32; 256];
    solver_b1
        .solve_patches(
            &PatchSolveInput {
                batch_size: 1,
                patch_size: 4,
                feat_dim: 64,
                mu: &mu1,
                prefix_cond: &cond1,
                init_noise: &noise1,
                steps: 6,
                cfg_scale: 2.0,
                use_cfg_zero_star: true,
                perf_hint: PerfHint::Sustained,
            },
            &mut out1,
            &pool,
            &cancel,
        )
        .unwrap();

    let mut mu2 = vec![0.0f32; 2 * 2048];
    mu2[..2048].copy_from_slice(&mu1);
    mu2[2048..].fill(0.5);
    let mut cond2 = vec![0.0f32; 2 * 256];
    cond2[..256].copy_from_slice(&cond1);
    cond2[256..].fill(-0.3);
    let mut noise2 = vec![0.0f32; 2 * 256];
    noise2[..256].copy_from_slice(&noise1);
    noise2[256..].fill(0.7);
    let mut out2 = vec![0.0f32; 2 * 256];
    solver_b4
        .solve_patches(
            &PatchSolveInput {
                batch_size: 2,
                patch_size: 4,
                feat_dim: 64,
                mu: &mu2,
                prefix_cond: &cond2,
                init_noise: &noise2,
                steps: 6,
                cfg_scale: 2.0,
                use_cfg_zero_star: true,
                perf_hint: PerfHint::Sustained,
            },
            &mut out2,
            &pool,
            &cancel,
        )
        .unwrap();
    assert_eq!(&out2[..256], out1.as_slice());

    // 2. Cancellation returns Cancelled WITHOUT poisoning `health`.
    let cancelled = CancelToken::new();
    cancelled.cancel();
    let err = solver_b1
        .solve_patches(
            &PatchSolveInput {
                batch_size: 1,
                patch_size: 4,
                feat_dim: 64,
                mu: &mu1,
                prefix_cond: &cond1,
                init_noise: &noise1,
                steps: 6,
                cfg_scale: 2.0,
                use_cfg_zero_star: true,
                perf_hint: PerfHint::Sustained,
            },
            &mut out1,
            &pool,
            &cancelled,
        )
        .unwrap_err();
    assert_eq!(err, TtsError::Cancelled);
    assert!(!solver_b1.is_poisoned());

    // 3. NaN from plugin poisons `health` permanently.
    let h_nan = AccelSubgraphHandle::open(Arc::clone(&lib), &dir, &dir, fp, "voxcpm2.locdit.nan").unwrap();
    let solver_nan = PluginLocDiTSolver::with_max_batch(h_nan, fp, 1);
    let err = solver_nan
        .solve_patches(
            &PatchSolveInput {
                batch_size: 1,
                patch_size: 4,
                feat_dim: 64,
                mu: &mu1,
                prefix_cond: &cond1,
                init_noise: &noise1,
                steps: 6,
                cfg_scale: 2.0,
                use_cfg_zero_star: true,
                perf_hint: PerfHint::Sustained,
            },
            &mut out1,
            &pool,
            &cancel,
        )
        .unwrap_err();
    assert!(matches!(err, TtsError::Internal(_)));
    assert!(solver_nan.is_poisoned());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn android_staged_manifest_gates_auto_discovery_and_blocks_cpu_fallback() {
    let dir = std::env::temp_dir().join(format!(
        "voice_models_staged_manifest_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Missing manifest -> None (zero dlopen).
    assert!(parse_android_staged_manifest(&dir).is_none());

    // 2. cpu_fallback directory is ALWAYS rejected even if a manifest exists inside it.
    let fb = dir.join("cpu_fallback");
    std::fs::create_dir_all(fb.join("accel/qnn")).unwrap();
    std::fs::write(fb.join(ACCEL_STAGED_MANIFEST_FILENAME), "100:12345\nqnn\n").unwrap();
    std::fs::write(fb.join("accel/qnn/.accel_backend_manifest"), "100:12345\n").unwrap();
    assert!(parse_android_staged_manifest(&fb).is_none());

    // 3. INCOMPLETE top-level stamp -> None.
    std::fs::write(dir.join(ACCEL_STAGED_MANIFEST_FILENAME), "INCOMPLETE\nqnn\n").unwrap();
    assert!(parse_android_staged_manifest(&dir).is_none());

    // 4. Missing, mismatched, or empty (0 file entries) per-backend manifest -> None.
    std::fs::create_dir_all(dir.join("accel/qnn")).unwrap();
    std::fs::write(dir.join(ACCEL_STAGED_MANIFEST_FILENAME), "100:12345\nqnn\n").unwrap();
    assert!(parse_android_staged_manifest(&dir).is_none());
    std::fs::write(dir.join("accel/qnn/.accel_backend_manifest"), "99:OLD\n").unwrap();
    assert!(parse_android_staged_manifest(&dir).is_none());
    // Stamp matches, but 0 file entries -> MUST reject (fail-closed)!
    std::fs::write(dir.join("accel/qnn/.accel_backend_manifest"), "100:12345\n").unwrap();
    assert!(parse_android_staged_manifest(&dir).is_none());

    // 5. Valid generation-isolated directories with exact closed file sets -> Some([(qnn, gen), (vulkan, gen)]).
    let gen_name = "gen_0123456789abcdef";
    let qnn_gen = dir.join("accel/qnn").join(gen_name);
    let vk_gen = dir.join("accel/vulkan").join(gen_name);
    std::fs::create_dir_all(&qnn_gen).unwrap();
    std::fs::create_dir_all(&vk_gen).unwrap();
    let fake_sha = "a".repeat(64);
    std::fs::write(qnn_gen.join("voxcpm2.locdit.b1.ctx.onnx"), b"qnn-ctx").unwrap();
    std::fs::write(qnn_gen.join("accel_bundle_manifest.json"), b"{}").unwrap();
    std::fs::write(vk_gen.join("voxcpm2.locdit.b1.bin"), b"vk-bin").unwrap();
    std::fs::write(
        dir.join(ACCEL_STAGED_MANIFEST_FILENAME),
        "100:12345\nqnn\nvulkan\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("accel/qnn/.accel_backend_manifest"),
        format!(
            "100:12345\ngen={gen_name}\naccel_bundle_manifest.json\t2\t{fake_sha}\nvoxcpm2.locdit.b1.ctx.onnx\t7\t{fake_sha}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        dir.join("accel/vulkan/.accel_backend_manifest"),
        format!("100:12345\ngen={gen_name}\nvoxcpm2.locdit.b1.bin\t6\t{fake_sha}\n"),
    )
    .unwrap();
    assert_eq!(
        parse_android_staged_manifest(&dir),
        Some(vec![
            ("qnn".to_string(), qnn_gen.clone()),
            ("vulkan".to_string(), vk_gen.clone()),
        ])
    );

    // 5b. Extra undeclared/revoked file inside generation dir -> MUST reject (closed directory)!
    std::fs::write(qnn_gen.join("revoked_old.ctx.onnx"), b"stale").unwrap();
    assert!(parse_android_staged_manifest(&dir).is_none());
    std::fs::remove_file(qnn_gen.join("revoked_old.ctx.onnx")).unwrap();

    // 5c. QNN staged with only a plain JSON (no accel_bundle_manifest.json) -> MUST reject!
    std::fs::remove_file(qnn_gen.join("accel_bundle_manifest.json")).unwrap();
    std::fs::write(qnn_gen.join("plain.json"), b"{}").unwrap();
    std::fs::write(
        dir.join("accel/qnn/.accel_backend_manifest"),
        format!("100:12345\ngen={gen_name}\nplain.json\t2\t{fake_sha}\nvoxcpm2.locdit.b1.ctx.onnx\t7\t{fake_sha}\n"),
    )
    .unwrap();
    assert!(parse_android_staged_manifest(&dir).is_none());

    // 6. Byte-length mismatch on a declared file -> None!
    std::fs::remove_file(qnn_gen.join("plain.json")).unwrap();
    std::fs::write(qnn_gen.join("accel_bundle_manifest.json"), b"{}").unwrap();
    std::fs::write(
        dir.join("accel/qnn/.accel_backend_manifest"),
        format!("100:12345\ngen={gen_name}\naccel_bundle_manifest.json\t2\t{fake_sha}\nvoxcpm2.locdit.b1.ctx.onnx\t999\t{fake_sha}\n"),
    )
    .unwrap();
    assert!(parse_android_staged_manifest(&dir).is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(all(unix, not(target_os = "android")))]
#[test]
fn multi_plugin_discovery_falls_through_enforces_auth_and_four_iron_laws() {
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!(
        "voice_models_multi_plugin_s3_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("voice-hal")
        .join("include");
    let compile = |name: &str, so_name: &str, code: &str| {
        let src = dir.join(name);
        let so = dir.join(so_name);
        std::fs::write(&src, code).unwrap();
        let st = Command::new("cc")
            .args(["-shared", "-fPIC", "-I"])
            .arg(&include_dir)
            .arg(&src)
            .arg("-o")
            .arg(&so)
            .status()
            .expect("compile mock plugin");
        assert!(st.success(), "failed to compile {name}");
    };

    // Candidate 1 (higher priority `qnn`): aborts if ever probed on non-Qualcomm AllowSelfProbe!
    compile(
        "qnn_abort.c",
        "libvoice_plugin_qnn.so",
        r#"
        #include "voice_accel_plugin.h"
        #include <stdlib.h>
        int32_t voice_accel_probe_v3(const char* a, const char* b, VoiceAccelInfo* c) { (void)a;(void)b;(void)c; abort(); }
        int32_t voice_accel_open_v3(const char* a, const char* b, const uint8_t c[16], const char* d, const VoiceAccelOpenConfig* e, void** f) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f; abort(); }
        int32_t voice_accel_run_v3(void* a, const VoiceAccelRunParams* b, const VoiceTensorIn* c, uint32_t d, const VoiceTensorOut* e, uint32_t f) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f; abort(); }
        void voice_accel_close_v3(void* a) { (void)a; }
        const char* voice_accel_last_error_v3(void* a) { (void)a; return "qnn"; }
        "#,
    );

    // Candidate 2 (`litert`): probes OK, but fails to open required `voxcpm2.locdit.b1` -> MUST fall through!
    compile(
        "litert_open_fail.c",
        "libvoice_plugin_litert.so",
        r#"
        #include "voice_accel_plugin.h"
        #include <string.h>
        int32_t voice_accel_probe_v3(const char* a, const char* b, VoiceAccelInfo* out) {
            (void)a; (void)b; memset(out, 0, sizeof(*out));
            out->abi_version = VOICE_ACCEL_ABI_VERSION; out->max_batch = 1;
            strcpy(out->backend_id, "litert"); strcpy(out->target_tag, "litert:npu"); strcpy(out->backend_name, "litert-npu");
            return VOICE_ACCEL_OK;
        }
        int32_t voice_accel_open_v3(const char* a, const char* b, const uint8_t c[16], const char* d, const VoiceAccelOpenConfig* e, void** out_h) {
            (void)a;(void)b;(void)c;(void)d;(void)e; *out_h = NULL; return VOICE_ACCEL_ERR_IO;
        }
        int32_t voice_accel_run_v3(void* a, const VoiceAccelRunParams* b, const VoiceTensorIn* c, uint32_t d, const VoiceTensorOut* e, uint32_t f) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f; return VOICE_ACCEL_ERR_UNSUP; }
        void voice_accel_close_v3(void* a) { (void)a; }
        const char* voice_accel_last_error_v3(void* a) { (void)a; return "litert_open_fail"; }
        "#,
    );

    // Candidate 3 (`vulkan`): succeeds on `locdit.b1`, supports `locenc.b4` ONLY (missing `locenc.b1`!),
    // advertises NATIVE_W4A16, and fails on `res_lm` (partial LM shard failure -> must stay Hybrid!).
    compile(
        "vulkan_ok.c",
        "libvoice_plugin_vulkan.so",
        r#"
        #include "voice_accel_plugin.h"
        #include <stdlib.h>
        #include <string.h>
        int32_t voice_accel_probe_v3(const char* a, const char* b, VoiceAccelInfo* out) {
            (void)a; (void)b; memset(out, 0, sizeof(*out));
            out->abi_version = VOICE_ACCEL_ABI_VERSION; out->max_batch = 4;
            out->flags = VOICE_ACCEL_FLAG_BALANCED | VOICE_ACCEL_FLAG_NATIVE_W4A16;
            strcpy(out->backend_id, "vulkan"); strcpy(out->target_tag, "vulkan:mali"); strcpy(out->backend_name, "vulkan-mali");
            return VOICE_ACCEL_OK;
        }
        int32_t voice_accel_open_v3(const char* a, const char* b, const uint8_t c[16], const char* sg, const VoiceAccelOpenConfig* e, void** out_h) {
            (void)a;(void)b;(void)c;(void)e;
            if (strcmp(sg, "voxcpm2.locdit.b1") == 0 ||
                strcmp(sg, "voxcpm2.locenc.b4") == 0 ||
                strcmp(sg, "voxcpm2.base_lm.p0") == 0 ||
                strcmp(sg, "voxcpm2.base_lm.p1") == 0) {
                *out_h = malloc(8);
                return VOICE_ACCEL_OK;
            }
            *out_h = NULL;
            return VOICE_ACCEL_ERR_UNSUP;
        }
        int32_t voice_accel_run_v3(void* a, const VoiceAccelRunParams* b, const VoiceTensorIn* c, uint32_t d, const VoiceTensorOut* e, uint32_t f) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f; return VOICE_ACCEL_OK; }
        void voice_accel_close_v3(void* a) { free(a); }
        const char* voice_accel_last_error_v3(void* a) { (void)a; return "vulkan"; }
        "#,
    );

    let fp = [0x11u8; 16];
    let cfg = AccelOffloadConfig {
        policy: AccelPolicy::Hybrid {
            prefer_batch4: true,
            offload_encoder: true,
        },
        plugin_dir: Some(dir.clone()),
        graph_dir: None,
        initial_perf_hint: PerfHint::Balanced,
    };

    // 1. Denied policy -> ZERO dlopen (qnn_abort must NOT be touched!), returns CpuOnly.
    let denied_profile = DeviceProfile::probe().with_npu(NpuCapability::denied("detect_only_soc"));
    let b_denied = resolve_voxcpm_accel_bundle(&denied_profile, &dir, fp, false, &cfg, None);
    assert_eq!(b_denied.profile, ExecutionProfile::CpuOnly);
    assert!(b_denied.loc_dit_b1.is_none());

    // 2. Non-Qualcomm AllowSelfProbe -> skips qnn BEFORE dlopen (no abort!), tries litert (open fails -> falls through!),
    //    commits vulkan! Verifies `locenc.b4` is NOT bound without `locenc.b1`, and partial LM stays Hybrid.
    let mtk_profile = DeviceProfile::probe().with_npu(NpuCapability::allow_self_probe("mediatek"));
    let b_mtk = resolve_voxcpm_accel_bundle(&mtk_profile, &dir, fp, false, &cfg, None);
    assert_eq!(
        b_mtk.profile,
        ExecutionProfile::HybridAccel(AccelTarget::from_tag("vulkan:mali").unwrap())
    );
    assert!(b_mtk.loc_dit_b1.is_some());
    assert!(b_mtk.loc_enc_b1.is_none());
    assert!(
        b_mtk.loc_enc_b4.is_none(),
        "locenc.b4 must never be bound when locenc.b1 is unavailable"
    );
    assert!(b_mtk.lm_backbone.is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(all(unix, not(target_os = "android")))]
#[test]
fn authoritative_policy_never_dlopens_unauthorized_candidate() {
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!(
        "voice_models_auth_zero_dlopen_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let canary = dir.join("unauthorized_dlopen.canary");
    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("voice-hal")
        .join("include");
    let src = dir.join("extra_canary.c");
    let so = dir.join("libvoice_plugin_extra.so");
    std::fs::write(
        &src,
        format!(
            r#"
#include "voice_accel_plugin.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
__attribute__((constructor)) static void on_load(void) {{
    FILE* f = fopen("{}", "w");
    if (f) {{ fputs("loaded\n", f); fclose(f); }}
}}
int32_t voice_accel_probe_v3(const char* a, const char* b, VoiceAccelInfo* out) {{
    (void)a; (void)b; memset(out, 0, sizeof(*out));
    out->abi_version = VOICE_ACCEL_ABI_VERSION; out->max_batch = 1;
    strcpy(out->backend_id, "extra"); strcpy(out->target_tag, "extra:v1"); strcpy(out->backend_name, "extra-v1");
    return VOICE_ACCEL_OK;
}}
int32_t voice_accel_open_v3(const char* a, const char* b, const uint8_t c[16], const char* d, const VoiceAccelOpenConfig* e, void** f) {{
    (void)a;(void)b;(void)c;(void)d;(void)e; *f = malloc(8); return VOICE_ACCEL_OK;
}}
int32_t voice_accel_run_v3(void* a, const VoiceAccelRunParams* b, const VoiceTensorIn* c, uint32_t d, const VoiceTensorOut* e, uint32_t f) {{
    (void)a;(void)b;(void)c;(void)d;(void)e;(void)f; return VOICE_ACCEL_OK;
}}
void voice_accel_close_v3(void* a) {{ free(a); }}
const char* voice_accel_last_error_v3(void* a) {{ (void)a; return ""; }}
"#,
            canary.display()
        ),
    )
    .unwrap();
    let st = Command::new("cc")
        .args(["-shared", "-fPIC", "-I"])
        .arg(&include_dir)
        .arg(&src)
        .arg("-o")
        .arg(&so)
        .status()
        .expect("compile canary plugin");
    assert!(st.success());

    let cfg = AccelOffloadConfig {
        policy: AccelPolicy::Hybrid {
            prefer_batch4: false,
            offload_encoder: false,
        },
        plugin_dir: Some(dir.clone()),
        graph_dir: None,
        initial_perf_hint: PerfHint::Balanced,
    };

    // Authoritative qnn:v79 with QNN absent (and with FastRPC=false) must NEVER dlopen `extra`!
    for fastrpc in [true, false] {
        let qnn_profile =
            DeviceProfile::probe().with_npu(NpuCapability::qualcomm(79, fastrpc));
        let bundle =
            resolve_voxcpm_accel_bundle(&qnn_profile, &dir, [0x22; 16], false, &cfg, None);
        assert_eq!(bundle.profile, ExecutionProfile::CpuOnly);
        assert!(
            !canary.exists(),
            "unauthorized candidate plugin was dlopen'd under Authoritative(qnn:v79)!"
        );
        let (ep, reason) = select_execution_profile(
            qnn_profile.npu,
            Ok(("extra", "extra:v1")),
            true,
            false,
        );
        assert_eq!(ep, ExecutionProfile::CpuOnly);
        assert_eq!(reason, "backend_not_authorized");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(all(unix, not(target_os = "android")))]
#[test]
fn plugin_locdit_mean_mode_euler_overflow_critical_section_and_partial_write_sentinel() {
    use std::process::Command;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use voice_hal::plugin_abi::{AccelPluginLibrary, AccelSubgraphHandle};
    use voice_hal::{ClusterRole, ClusterThreadPool};

    let dir = std::env::temp_dir().join(format!(
        "voice_models_locdit_hardening_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("voice-hal")
        .join("include");
    let compile = |name: &str, so_name: &str, code: &str| -> PathBuf {
        let src = dir.join(name);
        let so = dir.join(so_name);
        std::fs::write(&src, code).unwrap();
        let st = Command::new("cc")
            .args(["-shared", "-fPIC", "-I"])
            .arg(&include_dir)
            .arg(&src)
            .arg("-o")
            .arg(&so)
            .status()
            .expect("compile mock plugin");
        assert!(st.success(), "failed to compile {name}");
        so
    };

    // Mock plugin where:
    // - subgraph "voxcpm2.locdit.b1": vel[i] = sin_dt[0] * 0.25 + x_in[i % 256] * 0.1
    //   (exposes sin_dt difference between dit_mean_mode=false vs true!)
    // - subgraph "voxcpm2.overflow": returns finite 3e38f32 -> Euler update overflows to Inf!
    // - subgraph "voxcpm2.partial": writes only 511 of 512 elements -> last element remains NaN sentinel!
    let so = compile(
        "locdit_modes.c",
        "libvoice_plugin_modes.so",
        r#"
#include "voice_accel_plugin.h"
#include <stdlib.h>
#include <string.h>
typedef struct { int mode; } H;
int32_t voice_accel_probe_v3(const char* a, const char* b, VoiceAccelInfo* out) {
    (void)a; (void)b; memset(out, 0, sizeof(*out));
    out->abi_version = VOICE_ACCEL_ABI_VERSION; out->max_batch = 1;
    strcpy(out->backend_id, "modes"); strcpy(out->target_tag, "modes:v1"); strcpy(out->backend_name, "modes-v1");
    return VOICE_ACCEL_OK;
}
int32_t voice_accel_open_v3(const char* a, const char* b, const uint8_t c[16], const char* sg, const VoiceAccelOpenConfig* e, void** out_h) {
    (void)a;(void)b;(void)c;(void)e;
    H* h = (H*)malloc(sizeof(H));
    if (strcmp(sg, "voxcpm2.locdit.b1") == 0) h->mode = 0;
    else if (strcmp(sg, "voxcpm2.overflow") == 0) h->mode = 1;
    else if (strcmp(sg, "voxcpm2.partial") == 0) h->mode = 2;
    else { free(h); *out_h = NULL; return VOICE_ACCEL_ERR_UNSUP; }
    *out_h = h;
    return VOICE_ACCEL_OK;
}
int32_t voice_accel_run_v3(void* raw, const VoiceAccelRunParams* p, const VoiceTensorIn* ins, uint32_t n_in, const VoiceTensorOut* outs, uint32_t n_out) {
    (void)p;
    H* h = (H*)raw;
    if (!h || n_in != 5 || n_out != 1) return VOICE_ACCEL_ERR_INVALID;
    float* vel = outs[0].data;
    if (h->mode == 0) {
        const float* x = ins[0].data;
        const float* sin_dt = ins[4].data;
        float dt_sig = sin_dt[0];
        for (int i = 0; i < 512; ++i) vel[i] = dt_sig * 0.25f + x[i % 256] * 0.1f;
        return VOICE_ACCEL_OK;
    } else if (h->mode == 1) {
        for (int i = 0; i < 512; ++i) vel[i] = (i < 256) ? 3.0e38f : 0.0f;
        return VOICE_ACCEL_OK;
    } else {
        for (int i = 0; i < 511; ++i) vel[i] = 0.01f; // intentionally omits vel[511]
        return VOICE_ACCEL_OK;
    }
}
void voice_accel_close_v3(void* a) { free(a); }
const char* voice_accel_last_error_v3(void* a) { (void)a; return ""; }
"#,
    );

    let lib = Arc::new(AccelPluginLibrary::load_plugin_file(&so, &dir, Some("modes"), None).unwrap());
    let fp = [0x33u8; 16];
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
    let cancel = CancelToken::new();
    let noise: Vec<f32> = (0..256).map(|i| (i as f32) * 0.001).collect();
    let mu = vec![0.05f32; 2048];
    let cond = vec![0.02f32; 256];

    // 1. Compare dit_mean_mode=false vs dit_mean_mode=true on identical inputs: outputs MUST differ
    //    because sin_dt receives emb(0.0) vs emb(dt)!
    let h_false = AccelSubgraphHandle::open(Arc::clone(&lib), &dir, &dir, fp, "voxcpm2.locdit.b1").unwrap();
    let h_true = AccelSubgraphHandle::open(Arc::clone(&lib), &dir, &dir, fp, "voxcpm2.locdit.b1").unwrap();
    let solver_false = PluginLocDiTSolver::with_options(
        h_false, fp, 1, false, Arc::new(AccelBackendHealth::new()),
    );
    let solver_true = PluginLocDiTSolver::with_options(
        h_true, fp, 1, true, Arc::new(AccelBackendHealth::new()),
    );
    let mut out_false = vec![0.0f32; 256];
    let mut out_true = vec![0.0f32; 256];
    let input = PatchSolveInput {
        batch_size: 1,
        patch_size: 4,
        feat_dim: 64,
        mu: &mu,
        prefix_cond: &cond,
        init_noise: &noise,
        steps: 4,
        cfg_scale: 2.0,
        use_cfg_zero_star: false,
        perf_hint: PerfHint::Balanced,
    };
    solver_false.solve_patches(&input, &mut out_false, &pool, &cancel).unwrap();
    solver_true.solve_patches(&input, &mut out_true, &pool, &cancel).unwrap();
    let max_diff = out_false
        .iter()
        .zip(out_true.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-3,
        "dit_mean_mode=true must feed non-zero emb(dt) instead of emb(0.0); max_diff={max_diff}"
    );

    // 2. Huge finite velocity causing Euler overflow -> poisons health inside the same critical section!
    let health_ov = Arc::new(AccelBackendHealth::new());
    let h_ov = AccelSubgraphHandle::open(Arc::clone(&lib), &dir, &dir, fp, "voxcpm2.overflow").unwrap();
    let solver_ov = PluginLocDiTSolver::with_options(
        h_ov, fp, 1, false, Arc::clone(&health_ov),
    );
    let mut out_ov = vec![0.0f32; 256];
    let err_ov = solver_ov.solve_patches(&input, &mut out_ov, &pool, &cancel).unwrap_err();
    assert!(matches!(err_ov, TtsError::Internal(_)));
    assert!(health_ov.is_poisoned(), "Euler overflow must poison health inside critical section");
    let concurrent_entered = AtomicUsize::new(0);
    let err_second = health_ov.execute_guarded_result("LocDiT", "modes", &cancel, || {
        concurrent_entered.fetch_add(1, Ordering::SeqCst);
        Ok(())
    });
    assert!(matches!(err_second, Err(TtsError::Internal(_))));
    assert_eq!(concurrent_entered.load(Ordering::SeqCst), 0);

    // 3. Partial output write leaving NaN sentinel untouched -> fails and poisons health!
    let health_p = Arc::new(AccelBackendHealth::new());
    let h_p = AccelSubgraphHandle::open(Arc::clone(&lib), &dir, &dir, fp, "voxcpm2.partial").unwrap();
    let solver_p = PluginLocDiTSolver::with_options(
        h_p, fp, 1, false, Arc::clone(&health_p),
    );
    let mut out_p = vec![0.0f32; 256];
    let err_p = solver_p.solve_patches(&input, &mut out_p, &pool, &cancel).unwrap_err();
    assert!(matches!(err_p, TtsError::Internal(_)));
    assert!(health_p.is_poisoned(), "partial output write must be caught by NaN sentinel and poison health");

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(all(unix, not(target_os = "android")))]
#[test]
fn cli_dual_dir_plugin_and_repack_routes_graphs_to_plugin_dir_while_android_uses_gen_dir() {
    use std::process::Command;

    let root = std::env::temp_dir().join(format!(
        "voice_models_dual_dir_qnn_reg_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let plugin_dir = root.join("plugin");
    let repack_dir = root.join("repack");
    let android_gen_dir = root.join("android_cache/accel/qnn/gen_0123456789abcdef");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&repack_dir).unwrap();
    std::fs::create_dir_all(&android_gen_dir).unwrap();

    // Put graph marker ONLY in plugin_dir (matching `scripts/contrib-npu-verify.sh` layout)
    // and ONLY in android_gen_dir (matching Android staged layout) — NEVER in repack_dir!
    std::fs::write(plugin_dir.join("voxcpm2.locdit.b1.ctx.onnx"), b"cli-graph").unwrap();
    std::fs::write(android_gen_dir.join("voxcpm2.locdit.b1.ctx.onnx"), b"android-graph").unwrap();

    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("voice-hal")
        .join("include");
    let src = root.join("mock_qnn_iso.c");
    let so = plugin_dir.join("libvoice_plugin_qnn.so");
    // Mirrors `voice_plugin_qnn.cpp`: when `cache_dir != runtime_dir`, ONLY inspect `cache_dir`!
    std::fs::write(
        &src,
        r#"
#include "voice_accel_plugin.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int32_t voice_accel_probe_v3(const char* d, const char* req, VoiceAccelInfo* out) {
    (void)d; (void)req;
    memset(out, 0, sizeof(*out));
    out->abi_version = VOICE_ACCEL_ABI_VERSION;
    out->max_batch = 1;
    strcpy(out->backend_id, "qnn");
    strcpy(out->target_tag, "qnn:v79");
    strcpy(out->backend_name, "mock-qnn-iso");
    return VOICE_ACCEL_OK;
}
int32_t voice_accel_open_v3(
    const char* rdir, const char* cdir, const uint8_t fp[16], const char* sg,
    const VoiceAccelOpenConfig* cfg, void** out) {
    (void)fp; (void)cfg;
    *out = NULL;
    if (!rdir || !cdir || !sg) return VOICE_ACCEL_ERR_INVALID;
    if (strcmp(sg, "voxcpm2.locdit.b1") != 0) return VOICE_ACCEL_ERR_UNSUP;
    char path[1024];
    snprintf(path, sizeof(path), "%s/voxcpm2.locdit.b1.ctx.onnx", cdir);
    FILE* f = fopen(path, "rb");
    if (!f) return VOICE_ACCEL_ERR_RUNTIME;
    fclose(f);
    *out = malloc(8);
    return *out ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_RUNTIME;
}
int32_t voice_accel_run_v3(void* a, const VoiceAccelRunParams* b, const VoiceTensorIn* c, uint32_t d, const VoiceTensorOut* e, uint32_t f) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; return VOICE_ACCEL_OK;
}
void voice_accel_close_v3(void* a) { free(a); }
const char* voice_accel_last_error_v3(void* a) { (void)a; return "graph not found in cdir"; }
"#,
    )
    .unwrap();
    let st = Command::new("cc")
        .args(["-shared", "-fPIC", "-I"])
        .arg(&include_dir)
        .arg(&src)
        .arg("-o")
        .arg(&so)
        .status()
        .expect("compile mock_qnn_iso");
    assert!(st.success());

    let profile = DeviceProfile::probe().with_npu(NpuCapability::qualcomm(79, true));
    let fp = [0x33u8; 16];
    let cfg = AccelOffloadConfig {
        policy: AccelPolicy::Hybrid {
            prefer_batch4: false,
            offload_encoder: false,
        },
        plugin_dir: Some(plugin_dir.clone()),
        graph_dir: None,
        initial_perf_hint: PerfHint::Balanced,
    };

    // 1. Explicit CLI dual-dir (`--plugin-dir plugin/`, `--repack-dir repack/`):
    //    MUST pass `plugin/` as cache_dir so QNN finds `plugin/voxcpm2.locdit.b1.ctx.onnx`!
    let b_cli = resolve_voxcpm_accel_bundle(&profile, &repack_dir, fp, false, &cfg, None);
    assert_eq!(
        b_cli.profile,
        ExecutionProfile::HybridAccel(AccelTarget::from_tag("qnn:v79").unwrap()),
        "CLI dual-dir layout (plugin/ + repack/) must find graphs in plugin/"
    );

    // 2. While `plugin_dir/voxcpm2.locdit.b1.ctx.onnx` STILL EXISTS on disk, explicit `--graph-dir`
    //    pointing to an empty dir OR an empty string MUST stay isolated (NEVER fall back to plugin_dir)!
    let cfg_empty_graph_dir = AccelOffloadConfig {
        graph_dir: Some(repack_dir.clone()),
        ..cfg.clone()
    };
    let b_empty_dir =
        resolve_voxcpm_accel_bundle(&profile, &repack_dir, fp, false, &cfg_empty_graph_dir, None);
    assert_eq!(
        b_empty_dir.profile,
        ExecutionProfile::CpuOnly,
        "explicit empty --graph-dir must NOT fall back to plugin_dir even when plugin_dir has graphs"
    );
    let cfg_empty_str = AccelOffloadConfig {
        graph_dir: Some(std::path::PathBuf::from("")),
        ..cfg.clone()
    };
    let b_empty_str =
        resolve_voxcpm_accel_bundle(&profile, &repack_dir, fp, false, &cfg_empty_str, None);
    assert_eq!(
        b_empty_str.profile,
        ExecutionProfile::CpuOnly,
        "explicit empty-string graph_dir must fail closed to CpuOnly"
    );

    // 3. Android staged discovery: MUST pass `android_gen_dir` (NOT plugin_dir or repack_dir)!
    std::fs::remove_file(plugin_dir.join("voxcpm2.locdit.b1.ctx.onnx")).unwrap();
    let staged = vec![("qnn".to_string(), android_gen_dir.clone())];
    let b_android = resolve_voxcpm_accel_bundle(
        &profile,
        &repack_dir,
        fp,
        false,
        &cfg,
        Some(&staged),
    );
    assert_eq!(
        b_android.profile,
        ExecutionProfile::HybridAccel(AccelTarget::from_tag("qnn:v79").unwrap()),
        "Android staged discovery must resolve graphs strictly from gen_dir"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn lm_prefix_cache_default_and_stateful_rewind_contract() {
    let cancel = CancelToken::new();

    // 0. Exercise the REAL `PluginLmBackbone` prefix-cache state machine directly:
    //    `pos == 0`, partial rewind (`0 < pos < cached_len`), non-overlapping rewind (`pos >= cached_len`),
    //    invalid prefix lengths, and poisoned health gating.
    let state = super::plugin::LmPrefixCacheState::default();
    assert!(!state.has(0xABCD, 32, 256, false));
    // Reject invalid prefix lengths (0 and >= max_seq).
    state.mark(0xABCD, 0, 256);
    assert!(!state.has(0xABCD, 0, 256, false));
    state.mark(0xABCD, 256, 256);
    assert!(!state.has(0xABCD, 256, 256, false));
    // Valid mark -> hit unless poisoned or hash/len mismatch.
    state.mark(0xABCD, 32, 256);
    assert!(state.has(0xABCD, 32, 256, false));
    assert!(!state.has(0xABCD, 32, 256, true));
    assert!(!state.has(0x9999, 32, 256, false));
    assert!(!state.has(0xABCD, 16, 256, false));
    // Writing at `pos == cached_len` (32) or `pos > cached_len` (48) preserves KV[0..32).
    state.invalidate_if_overwritten(32);
    assert!(state.has(0xABCD, 32, 256, false));
    state.invalidate_if_overwritten(48);
    assert!(state.has(0xABCD, 32, 256, false));
    // Partial rewind `0 < pos < cached_len` (e.g. pos=16) MUST invalidate cached prefix!
    state.invalidate_if_overwritten(16);
    assert!(!state.has(0xABCD, 32, 256, false));
    // Full reset `pos == 0` MUST invalidate cached prefix!
    state.mark(0xABCD, 32, 256);
    state.invalidate_if_overwritten(0);
    assert!(!state.has(0xABCD, 32, 256, false));

    // 1. Default LmBackboneSession trait returns false (safe opt-in for non-caching backends).
    struct DefaultNoopLmSession;
    impl LmBackboneSession for DefaultNoopLmSession {
        fn max_seq(&self) -> usize {
            64
        }
        fn step_base(
            &mut self,
            x_in: &[f32],
            _pos: usize,
            _cos_t: &[f32],
            _sin_t: &[f32],
            _perf_hint: PerfHint,
            x_out: &mut [f32],
            _cancel: &CancelToken,
        ) -> Result<(), TtsError> {
            x_out.copy_from_slice(x_in);
            Ok(())
        }
        fn step_res(
            &mut self,
            x_in: &[f32],
            _pos: usize,
            _perf_hint: PerfHint,
            x_out: &mut [f32],
            _cancel: &CancelToken,
        ) -> Result<(), TtsError> {
            x_out.copy_from_slice(x_in);
            Ok(())
        }
    }
    let mut default_sess = DefaultNoopLmSession;
    assert!(!default_sess.has_cached_prefix(0x1234, 32));
    default_sess.mark_prefix_cached(0x1234, 32);
    assert!(!default_sess.has_cached_prefix(0x1234, 32));
    default_sess.clear_cached_prefix();

    // 2. Stateful prefix-caching session using the real `LmPrefixCacheState` to verify bit-identical
    //    rewind outputs and strict invalidation on partial/full overwrite.
    struct PrefixCachingSession {
        max_seq: usize,
        kv_valid_len: usize,
        kv_slots: Vec<f32>,
        cache: super::plugin::LmPrefixCacheState,
    }
    impl LmBackboneSession for PrefixCachingSession {
        fn max_seq(&self) -> usize {
            self.max_seq
        }
        fn has_cached_prefix(&self, prefix_hash: u64, prefix_len: usize) -> bool {
            self.cache.has(prefix_hash, prefix_len, self.max_seq, false)
        }
        fn mark_prefix_cached(&mut self, prefix_hash: u64, prefix_len: usize) {
            self.cache.mark(prefix_hash, prefix_len, self.max_seq);
        }
        fn clear_cached_prefix(&mut self) {
            self.cache.clear();
        }
        fn step_base(
            &mut self,
            x_in: &[f32],
            pos: usize,
            _cos_t: &[f32],
            _sin_t: &[f32],
            _perf_hint: PerfHint,
            x_out: &mut [f32],
            _cancel: &CancelToken,
        ) -> Result<(), TtsError> {
            self.cache.invalidate_if_overwritten(pos);
            if pos == 0 {
                self.kv_slots.fill(0.0);
                self.kv_valid_len = 0;
            } else if pos < self.kv_valid_len {
                self.kv_slots[pos..].fill(0.0);
                self.kv_valid_len = pos;
            } else if pos > self.kv_valid_len {
                return Err(TtsError::InvalidArgument("out-of-order KV pos".into()));
            }
            self.kv_slots[pos] = x_in[0];
            self.kv_valid_len = pos + 1;
            let prefix_sum: f32 = self.kv_slots[..=pos].iter().sum();
            x_out.fill(prefix_sum);
            Ok(())
        }
        fn step_res(
            &mut self,
            x_in: &[f32],
            _pos: usize,
            _perf_hint: PerfHint,
            x_out: &mut [f32],
            _cancel: &CancelToken,
        ) -> Result<(), TtsError> {
            x_out.copy_from_slice(x_in);
            Ok(())
        }
    }

    let mut sess = PrefixCachingSession {
        max_seq: 16,
        kv_valid_len: 0,
        kv_slots: vec![0.0; 16],
        cache: super::plugin::LmPrefixCacheState::default(),
    };
    let cos = vec![1.0f32; 4 * 2];
    let sin = vec![0.0f32; 4 * 2];
    // Cold utterance 1: prefix [10, 20] + target1 [3, 4]
    let x1 = vec![10.0, 0.0, 20.0, 0.0, 3.0, 0.0, 4.0, 0.0];
    let mut out1 = vec![0.0f32; 8];
    sess.prefill_base(&x1, 0, 4, &cos, &sin, PerfHint::Balanced, &mut out1, &cancel)
        .unwrap();
    sess.mark_prefix_cached(0xABCD, 2);
    assert!(sess.has_cached_prefix(0xABCD, 2));
    assert_eq!(out1[6], 37.0); // 10 + 20 + 3 + 4

    // Warm utterance 2: rewind in-place to pos=2 and feed target2 [5, 6]
    let x2_tail = vec![5.0, 0.0, 6.0, 0.0];
    let mut out2_cached = vec![0.0f32; 4];
    sess.prefill_base(
        &x2_tail,
        2,
        2,
        &cos[..4],
        &sin[..4],
        PerfHint::Balanced,
        &mut out2_cached,
        &cancel,
    )
    .unwrap();
    assert_eq!(out2_cached[2], 41.0); // 10 + 20 + 5 + 6, stale [3, 4] cleared!
    assert!(sess.has_cached_prefix(0xABCD, 2)); // pos == 2 preserved prefix [0..2)

    // Partial rewind into prefix (`pos = 1 < 2`) MUST invalidate cached prefix!
    let mut partial_out = vec![0.0f32; 2];
    sess.step_base(
        &[99.0, 0.0],
        1,
        &cos[..2],
        &sin[..2],
        PerfHint::Balanced,
        &mut partial_out,
        &cancel,
    )
    .unwrap();
    assert!(!sess.has_cached_prefix(0xABCD, 2));

    // Compare against full cold recompute of utterance 2: must be bit-identical.
    let x2_full = vec![10.0, 0.0, 20.0, 0.0, 5.0, 0.0, 6.0, 0.0];
    let mut out2_cold = vec![0.0f32; 8];
    sess.prefill_base(
        &x2_full,
        0,
        4,
        &cos,
        &sin,
        PerfHint::Balanced,
        &mut out2_cold,
        &cancel,
    )
    .unwrap();
    assert_eq!(out2_cached[2], out2_cold[6]);

    // Out-of-order jump beyond kv_valid_len must fail rather than read unpopulated slots.
    let mut bad = vec![0.0f32; 2];
    assert!(matches!(
        sess.step_base(&[1.0, 0.0], 7, &cos[..2], &sin[..2], PerfHint::Balanced, &mut bad, &cancel),
        Err(TtsError::InvalidArgument(_))
    ));
}

#[test]
fn recover_resident_if_needed_supports_bounded_npu_only_reinit_with_fresh_health() {
    struct FakeResident {
        gen: usize,
        health: Arc<AccelBackendHealth>,
    }

    let h0 = Arc::new(AccelBackendHealth::new());
    let prepared = std::sync::RwLock::new(Arc::new(FakeResident {
        gen: 0,
        health: Arc::clone(&h0),
    }));
    let attempts = std::sync::atomic::AtomicUsize::new(0);
    const MAX_REINITS: usize = 2;

    let run_once = || {
        recover_resident_if_needed(
            &prepared,
            |cur| cur.health.is_poisoned(),
            |cur| {
                let n = attempts.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                if n >= MAX_REINITS {
                    return Err(TtsError::InvalidModel("bounded NPU recovery exhausted".into()));
                }
                Ok(FakeResident {
                    gen: cur.gen + 1,
                    health: Arc::new(AccelBackendHealth::new()),
                })
            },
        )
    };

    // Healthy fast-path reuses gen 0.
    let (r0, reused0) = run_once().unwrap();
    assert!(reused0 && r0.gen == 0);

    // Poison gen 0 -> bounded re-init #1 installs fresh unpoisoned gen 1.
    r0.health.poison();
    let (r1, reused1) = run_once().unwrap();
    assert!(!reused1 && r1.gen == 1 && !r1.health.is_poisoned());
    let (r1_again, reused1_again) = run_once().unwrap();
    assert!(reused1_again && r1_again.gen == 1);

    // Poison gen 1 -> bounded re-init #2 installs fresh unpoisoned gen 2.
    r1.health.poison();
    let (r2, reused2) = run_once().unwrap();
    assert!(!reused2 && r2.gen == 2 && !r2.health.is_poisoned());

    // Poison gen 2 -> budget exhausted, fails cleanly without spin-looping.
    r2.health.poison();
    let err = run_once().err().expect("third poison must fail cleanly");
    assert!(matches!(err, TtsError::InvalidModel(_)));
}

#[cfg(all(unix, not(target_os = "android")))]
#[test]
fn accel_policy_manifest_selection_cpu_only_and_backend_cache_dir_isolation() {
    use std::process::Command;

    let root = std::env::temp_dir().join(format!(
        "voice_models_accel_policy_manifest_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let plugin_dir = root.join("plugins");
    let outer_cache = root.join("outer_repack");
    let backend_dir = root.join("backend_bundle");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&outer_cache).unwrap();
    std::fs::create_dir_all(&backend_dir).unwrap();

    let canary = root.join("plugin_loaded.canary");
    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("voice-hal")
        .join("include");
    let src = root.join("mock_qnn_manifest.c");
    let so = plugin_dir.join("libvoice_plugin_qnn.so");
    // Mock QNN plugin:
    // - writes `canary` on dlopen constructor
    // - advertises `qnn:v79` + `VOICE_ACCEL_FLAG_NATIVE_W4A16`
    // - opens any subgraph whose `<sg>.ctx.onnx` exists in `cdir` (UNLESS `cdir/fail_res_lm` exists for `res_lm`)
    std::fs::write(
        &src,
        format!(
            r#"
#include "voice_accel_plugin.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
__attribute__((constructor)) static void on_load(void) {{
    FILE* f = fopen("{}", "w");
    if (f) {{ fputs("loaded\n", f); fclose(f); }}
}}
int32_t voice_accel_probe_v3(const char* d, const char* req, VoiceAccelInfo* out) {{
    (void)d; (void)req;
    memset(out, 0, sizeof(*out));
    out->abi_version = VOICE_ACCEL_ABI_VERSION;
    out->max_batch = 4;
    out->flags = VOICE_ACCEL_FLAG_BALANCED | VOICE_ACCEL_FLAG_NATIVE_W4A16;
    strcpy(out->backend_id, "qnn");
    strcpy(out->target_tag, "qnn:v79");
    strcpy(out->backend_name, "mock-qnn-v79");
    return VOICE_ACCEL_OK;
}}
int32_t voice_accel_open_v3(
    const char* rdir, const char* cdir, const uint8_t fp[16], const char* sg,
    const VoiceAccelOpenConfig* cfg, void** out) {{
    (void)rdir; (void)fp; (void)cfg;
    *out = NULL;
    if (!cdir || !sg) return VOICE_ACCEL_ERR_INVALID;
    if (strcmp(sg, "voxcpm2.res_lm") == 0) {{
        char fail_flag[1024];
        snprintf(fail_flag, sizeof(fail_flag), "%s/fail_res_lm", cdir);
        FILE* ff = fopen(fail_flag, "rb");
        if (ff) {{ fclose(ff); return VOICE_ACCEL_ERR_RUNTIME; }}
    }}
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.ctx.onnx", cdir, sg);
    FILE* f = fopen(path, "rb");
    if (!f) return VOICE_ACCEL_ERR_IO;
    fclose(f);
    *out = malloc(8);
    return *out ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_RUNTIME;
}}
int32_t voice_accel_run_v3(void* a, const VoiceAccelRunParams* b, const VoiceTensorIn* c, uint32_t d, const VoiceTensorOut* e, uint32_t f) {{
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; return VOICE_ACCEL_OK;
}}
void voice_accel_close_v3(void* a) {{ free(a); }}
const char* voice_accel_last_error_v3(void* a) {{ (void)a; return "mock"; }}
"#,
            canary.display()
        ),
    )
    .unwrap();
    let st = Command::new("cc")
        .args(["-shared", "-fPIC", "-I"])
        .arg(&include_dir)
        .arg(&src)
        .arg("-o")
        .arg(&so)
        .status()
        .expect("compile mock_qnn_manifest");
    assert!(st.success());

    let profile = DeviceProfile::probe().with_npu(NpuCapability::qualcomm(79, true));
    let fp = [0x44u8; 16];
    let target_v79 = AccelTarget::from_tag("qnn:v79").unwrap();

    // Create ALL subgraph marker files inside `backend_dir` so manifest selection (not missing files) drives choice.
    for sg in [
        "voxcpm2.locdit.b1",
        "voxcpm2.locdit.b4",
        "voxcpm2.locenc.b1",
        "voxcpm2.locenc.b4",
        "voxcpm2.base_lm.p0",
        "voxcpm2.base_lm.p1",
        "voxcpm2.res_lm",
    ] {
        std::fs::write(backend_dir.join(format!("{sg}.ctx.onnx")), b"ctx").unwrap();
    }

    // 1. AccelPolicy::CpuOnly MUST NOT touch plugins or filesystem (canary stays absent!).
    let b_cpu = resolve_voxcpm_accel_bundle(
        &profile,
        &outer_cache,
        fp,
        false,
        &AccelOffloadConfig {
            policy: AccelPolicy::CpuOnly,
            plugin_dir: Some(plugin_dir.clone()),
            graph_dir: Some(backend_dir.clone()),
            initial_perf_hint: PerfHint::Balanced,
        },
        None,
    );
    assert_eq!(b_cpu.profile, ExecutionProfile::CpuOnly);
    assert!(b_cpu.loc_dit_b1.is_none());
    assert!(
        !canary.exists(),
        "AccelPolicy::CpuOnly must never dlopen plugins"
    );

    let base_cfg = |policy: AccelPolicy| AccelOffloadConfig {
        policy,
        plugin_dir: Some(plugin_dir.clone()),
        graph_dir: Some(backend_dir.clone()),
        initial_perf_hint: PerfHint::Balanced,
    };

    // 2. Auto + manifest declaring 5 Full-Accel subgraphs (production object form) -> FullAccel (no B4).
    std::fs::write(
        backend_dir.join("accel_bundle_manifest.json"),
        r#"{
            "schema_version": 1,
            "subgraphs": {
                "voxcpm2.base_lm.p0": {"files": {}},
                "voxcpm2.base_lm.p1": {"files": {}},
                "voxcpm2.res_lm": {"files": {}},
                "voxcpm2.locdit.b1": {"files": {}},
                "voxcpm2.locenc.b1": {"files": {}}
            }
        }"#,
    )
    .unwrap();
    let b_full = resolve_voxcpm_accel_bundle(
        &profile,
        &outer_cache,
        fp,
        false,
        &base_cfg(AccelPolicy::Auto),
        None,
    );
    assert_eq!(b_full.profile, ExecutionProfile::FullAccel(target_v79));
    assert!(b_full.lm_backbone.is_some());
    assert!(b_full.loc_dit_b1.is_some());
    assert!(b_full.loc_enc_b1.is_some());
    assert!(b_full.loc_dit_b4.is_none());

    // 2b. Explicit Hybrid on the same 5-subgraph manifest NEVER loads LM shards.
    let b_hyb = resolve_voxcpm_accel_bundle(
        &profile,
        &outer_cache,
        fp,
        false,
        &base_cfg(AccelPolicy::Hybrid {
            prefer_batch4: false,
            offload_encoder: true,
        }),
        None,
    );
    assert_eq!(b_hyb.profile, ExecutionProfile::HybridAccel(target_v79));
    assert!(b_hyb.lm_backbone.is_none());
    assert!(b_hyb.loc_dit_b1.is_some());
    assert!(b_hyb.loc_enc_b1.is_some());
    assert!(b_hyb.loc_dit_b4.is_none());

    // 3. Auto + manifest declaring Hybrid B4 (array form) -> HybridAccel with B4, no LM.
    std::fs::write(
        backend_dir.join("accel_bundle_manifest.json"),
        r#"{"schema_version":1,"subgraphs":["voxcpm2.locdit.b1","voxcpm2.locdit.b4","voxcpm2.locenc.b1","voxcpm2.locenc.b4"]}"#,
    )
    .unwrap();
    let b_b4 = resolve_voxcpm_accel_bundle(
        &profile,
        &outer_cache,
        fp,
        false,
        &base_cfg(AccelPolicy::Auto),
        None,
    );
    assert_eq!(b_b4.profile, ExecutionProfile::HybridAccel(target_v79));
    assert!(b_b4.lm_backbone.is_none());
    assert!(b_b4.loc_dit_b1.is_some());
    assert!(b_b4.loc_dit_b4.is_some());
    assert!(b_b4.loc_enc_b1.is_some());
    assert!(b_b4.loc_enc_b4.is_some());

    // 3b. Explicit FullAccel on a B4-only manifest NEVER opens B4 and falls back to Hybrid B1.
    let b_full_fb = resolve_voxcpm_accel_bundle(
        &profile,
        &outer_cache,
        fp,
        false,
        &base_cfg(AccelPolicy::FullAccel),
        None,
    );
    assert_eq!(b_full_fb.profile, ExecutionProfile::HybridAccel(target_v79));
    assert!(b_full_fb.lm_backbone.is_none());
    assert!(b_full_fb.loc_dit_b4.is_none());
    assert!(b_full_fb.loc_enc_b1.is_some());

    // 4. Auto + manifest declaring ONLY locdit.b1 + locenc.b1 -> Hybrid B1 (no B4, no LM).
    std::fs::write(
        backend_dir.join("accel_bundle_manifest.json"),
        r#"{"schema_version":1,"subgraphs":["voxcpm2.locdit.b1","voxcpm2.locenc.b1"]}"#,
    )
    .unwrap();
    let b_b1 = resolve_voxcpm_accel_bundle(
        &profile,
        &outer_cache,
        fp,
        false,
        &base_cfg(AccelPolicy::Auto),
        None,
    );
    assert_eq!(b_b1.profile, ExecutionProfile::HybridAccel(target_v79));
    assert!(b_b1.lm_backbone.is_none());
    assert!(b_b1.loc_dit_b1.is_some());
    assert!(b_b1.loc_enc_b1.is_some());
    assert!(b_b1.loc_dit_b4.is_none());

    // 5. Auto + Full-Accel LM open failure falls back cleanly to Hybrid B4 if B4 is in manifest.
    std::fs::write(
        backend_dir.join("accel_bundle_manifest.json"),
        r#"{"schema_version":1,"subgraphs":["voxcpm2.base_lm.p0","voxcpm2.base_lm.p1","voxcpm2.res_lm","voxcpm2.locdit.b1","voxcpm2.locdit.b4","voxcpm2.locenc.b1","voxcpm2.locenc.b4"]}"#,
    )
    .unwrap();
    std::fs::write(backend_dir.join("fail_res_lm"), b"1").unwrap();
    let b_lm_fail = resolve_voxcpm_accel_bundle(
        &profile,
        &outer_cache,
        fp,
        false,
        &base_cfg(AccelPolicy::Auto),
        None,
    );
    assert_eq!(b_lm_fail.profile, ExecutionProfile::HybridAccel(target_v79));
    assert!(b_lm_fail.lm_backbone.is_none());
    assert!(b_lm_fail.loc_dit_b4.is_some());
    assert!(b_lm_fail.loc_enc_b4.is_some());
    std::fs::remove_file(backend_dir.join("fail_res_lm")).unwrap();

    // 6. `backend_cache_dir` isolation (no manifest -> filesystem probe strictly scoped to `backend_cache_dir`):
    //    Putting `voxcpm2.locdit.b4.ctx.onnx` ONLY in outer `outer_cache` MUST NOT leak into `backend_iso`,
    //    while putting it inside `backend_iso` IS detected!
    let backend_iso = root.join("backend_iso");
    std::fs::create_dir_all(&backend_iso).unwrap();
    std::fs::write(backend_iso.join("voxcpm2.locdit.b1.ctx.onnx"), b"ctx").unwrap();
    std::fs::write(outer_cache.join("voxcpm2.locdit.b4.ctx.onnx"), b"stale-outer").unwrap();
    let cfg_iso = AccelOffloadConfig {
        policy: AccelPolicy::Auto,
        plugin_dir: Some(plugin_dir.clone()),
        graph_dir: Some(backend_iso.clone()),
        initial_perf_hint: PerfHint::Balanced,
    };
    let b_no_leak =
        resolve_voxcpm_accel_bundle(&profile, &outer_cache, fp, false, &cfg_iso, None);
    assert_eq!(b_no_leak.profile, ExecutionProfile::HybridAccel(target_v79));
    assert!(
        b_no_leak.loc_dit_b4.is_none(),
        "outer cache_dir locdit.b4 must NOT leak into backend_cache_dir"
    );

    // Now place `voxcpm2.locdit.b4.ctx.onnx` inside `backend_iso` -> detected!
    std::fs::write(backend_iso.join("voxcpm2.locdit.b4.ctx.onnx"), b"iso-b4").unwrap();
    let b_iso_hit =
        resolve_voxcpm_accel_bundle(&profile, &outer_cache, fp, false, &cfg_iso, None);
    assert_eq!(b_iso_hit.profile, ExecutionProfile::HybridAccel(target_v79));
    assert!(
        b_iso_hit.loc_dit_b4.is_some(),
        "locdit.b4 placed inside backend_cache_dir must be detected"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(all(unix, not(target_os = "android")))]
#[test]
fn accel_manifest_missing_locdit_b1_skips_open_and_max_batch_1_skips_b4() {
    use std::process::Command;

    let root = std::env::temp_dir().join(format!(
        "voice_models_accel_manifest_caps_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let plugin_dir = root.join("plugins");
    let outer_cache = root.join("outer_repack");
    let backend_dir = root.join("backend_bundle");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&outer_cache).unwrap();
    std::fs::create_dir_all(&backend_dir).unwrap();

    let open_log = root.join("open_calls.log");
    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("voice-hal")
        .join("include");
    let src = root.join("mock_qnn_maxb1.c");
    let so = plugin_dir.join("libvoice_plugin_qnn.so");
    // Mock QNN plugin reporting `max_batch = 1` and logging every `voice_accel_open_v3` subgraph name.
    std::fs::write(
        &src,
        format!(
            r#"
#include "voice_accel_plugin.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int32_t voice_accel_probe_v3(const char* d, const char* req, VoiceAccelInfo* out) {{
    (void)d; (void)req;
    memset(out, 0, sizeof(*out));
    out->abi_version = VOICE_ACCEL_ABI_VERSION;
    out->max_batch = 1;
    out->flags = VOICE_ACCEL_FLAG_BALANCED | VOICE_ACCEL_FLAG_NATIVE_W4A16;
    strcpy(out->backend_id, "qnn");
    strcpy(out->target_tag, "qnn:v79");
    strcpy(out->backend_name, "mock-qnn-b1only");
    return VOICE_ACCEL_OK;
}}
int32_t voice_accel_open_v3(
    const char* rdir, const char* cdir, const uint8_t fp[16], const char* sg,
    const VoiceAccelOpenConfig* cfg, void** out) {{
    (void)rdir; (void)fp; (void)cfg;
    *out = NULL;
    if (!cdir || !sg) return VOICE_ACCEL_ERR_INVALID;
    FILE* logf = fopen("{}", "a");
    if (logf) {{ fprintf(logf, "%s\n", sg); fclose(logf); }}
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.ctx.onnx", cdir, sg);
    FILE* f = fopen(path, "rb");
    if (!f) return VOICE_ACCEL_ERR_IO;
    fclose(f);
    *out = malloc(8);
    return *out ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_RUNTIME;
}}
int32_t voice_accel_run_v3(void* a, const VoiceAccelRunParams* b, const VoiceTensorIn* c, uint32_t d, const VoiceTensorOut* e, uint32_t f) {{
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; return VOICE_ACCEL_OK;
}}
void voice_accel_close_v3(void* a) {{ free(a); }}
const char* voice_accel_last_error_v3(void* a) {{ (void)a; return "mock"; }}
"#,
            open_log.display()
        ),
    )
    .unwrap();
    let st = Command::new("cc")
        .args(["-shared", "-fPIC", "-I"])
        .arg(&include_dir)
        .arg(&src)
        .arg("-o")
        .arg(&so)
        .status()
        .expect("compile mock_qnn_maxb1");
    assert!(st.success());

    let profile = DeviceProfile::probe().with_npu(NpuCapability::qualcomm(79, true));
    let fp = [0x55u8; 16];
    let target_v79 = AccelTarget::from_tag("qnn:v79").unwrap();

    for sg in [
        "voxcpm2.locdit.b1",
        "voxcpm2.locdit.b4",
        "voxcpm2.locenc.b1",
        "voxcpm2.locenc.b4",
    ] {
        std::fs::write(backend_dir.join(format!("{sg}.ctx.onnx")), b"ctx").unwrap();
    }

    let make_cfg = |policy: AccelPolicy| AccelOffloadConfig {
        policy,
        plugin_dir: Some(plugin_dir.clone()),
        graph_dir: Some(backend_dir.clone()),
        initial_perf_hint: PerfHint::Balanced,
    };

    // 1. Valid manifest omitting `voxcpm2.locdit.b1` MUST skip candidate BEFORE calling open(locdit.b1)
    std::fs::write(
        backend_dir.join("accel_bundle_manifest.json"),
        r#"{"schema_version":1,"subgraphs":["voxcpm2.locenc.b1","voxcpm2.locdit.b4"]}"#,
    )
    .unwrap();
    for policy in [
        AccelPolicy::Auto,
        AccelPolicy::Hybrid {
            prefer_batch4: true,
            offload_encoder: true,
        },
        AccelPolicy::FullAccel,
    ] {
        let b = resolve_voxcpm_accel_bundle(
            &profile,
            &outer_cache,
            fp,
            false,
            &make_cfg(policy),
            None,
        );
        assert_eq!(b.profile, ExecutionProfile::CpuOnly);
        assert!(b.loc_dit_b1.is_none());
    }
    assert!(
        !open_log.exists(),
        "voice_accel_open_v3 must not be called when manifest omits required locdit.b1"
    );

    // 1b. Present-but-invalid manifest (e.g. path-traversal subgraph ID or malformed JSON)
    //     MUST fail closed BEFORE calling voice_accel_open_v3 (never treated as absent!).
    for invalid_manifest in [
        r#"{"schema_version":1,"subgraphs":["../outside"]}"#,
        r#"{"schema_version":1,"subgraphs":["voxcpm2.locdit.b1","../escape"]}"#,
        r#"{"schema_version":1,"subgraphs":[]}"#,
        r#"{not valid json"#,
    ] {
        std::fs::write(backend_dir.join("accel_bundle_manifest.json"), invalid_manifest).unwrap();
        for policy in [
            AccelPolicy::Auto,
            AccelPolicy::Hybrid {
                prefer_batch4: true,
                offload_encoder: true,
            },
            AccelPolicy::FullAccel,
        ] {
            let b = resolve_voxcpm_accel_bundle(
                &profile,
                &outer_cache,
                fp,
                false,
                &make_cfg(policy),
                None,
            );
            assert_eq!(b.profile, ExecutionProfile::CpuOnly);
            assert!(b.loc_dit_b1.is_none());
        }
    }
    assert!(
        !open_log.exists(),
        "voice_accel_open_v3 must not be called when accel_bundle_manifest.json is present but invalid"
    );

    // 2. Manifest declaring B1 + B4 subgraphs with plugin `max_batch == 1`:
    //    MUST open B1 subgraphs cleanly and skip `locdit.b4` / `locenc.b4` without calling open on them!
    std::fs::write(
        backend_dir.join("accel_bundle_manifest.json"),
        r#"{"schema_version":1,"subgraphs":["voxcpm2.locdit.b1","voxcpm2.locdit.b4","voxcpm2.locenc.b1","voxcpm2.locenc.b4"]}"#,
    )
    .unwrap();
    for policy in [
        AccelPolicy::Auto,
        AccelPolicy::Hybrid {
            prefer_batch4: true,
            offload_encoder: true,
        },
    ] {
        let _ = std::fs::remove_file(&open_log);
        let b = resolve_voxcpm_accel_bundle(
            &profile,
            &outer_cache,
            fp,
            false,
            &make_cfg(policy),
            None,
        );
        assert_eq!(b.profile, ExecutionProfile::HybridAccel(target_v79));
        assert!(b.loc_dit_b1.is_some());
        assert!(b.loc_enc_b1.is_some());
        assert!(
            b.loc_dit_b4.is_none() && b.loc_enc_b4.is_none(),
            "plugin with max_batch=1 must skip B4 subgraphs"
        );
        let calls = std::fs::read_to_string(&open_log).unwrap_or_default();
        assert!(calls.contains("voxcpm2.locdit.b1"));
        assert!(calls.contains("voxcpm2.locenc.b1"));
        assert!(
            !calls.contains("voxcpm2.locdit.b4") && !calls.contains("voxcpm2.locenc.b4"),
            "voice_accel_open_v3 must not be called for B4 subgraphs when max_batch < 4; got:\n{calls}"
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn batch_lm_failure_blocks_reopen_but_cancellation_releases_the_gate() {
    let health = AccelBackendHealth::new();
    let prefix = super::plugin::LmPrefixCacheState::default();
    let gate = LmSessionGate::default();
    let token = CancelToken::new();
    for cancelled in [true, false] {
        let permit = gate.try_acquire("qnn", &health, &token).unwrap();
        prefix.mark(42, 4, 512);
        let result = super::plugin::guarded_batch_step(&health, &prefix, "qnn", &token, || {
            if cancelled {
                Err(TtsError::Cancelled)
            } else {
                Err(TtsError::Internal("injected shard failure".into()))
            }
        });
        assert!(result.is_err());
        assert_eq!(health.is_poisoned(), !cancelled);
        assert!(!prefix.has(42, 4, 512, false));
        drop(permit);
    }
    assert!(gate.try_acquire("qnn", &health, &token).is_err());
}

#[test]
fn speculative_bundle_resolve_returns_local_catalog_for_cpu_only() {
    use voice_runtime::observation::{Backend, Observation, Op};

    let denied_profile = DeviceProfile::probe();
    let cfg = AccelOffloadConfig {
        policy: AccelPolicy::CpuOnly,
        plugin_dir: None,
        graph_dir: None,
        initial_perf_hint: PerfHint::Balanced,
    };
    let bundle = super::resolve_voxcpm_accel_bundle_with_publish(
        &denied_profile,
        Path::new("."),
        [0u8; 16],
        false,
        &cfg,
        None,
        false,
    );
    assert_eq!(bundle.profile, ExecutionProfile::CpuOnly);
    let obs = Observation::default();
    obs.update(|f| f.catalog = bundle.catalog);
    let mut enc = [0.0; 128];
    let n = obs.encode(&mut enc);
    assert_eq!(n, 36 + Op::ALL.len() * 10);
    let h = enc[1] as usize;
    for (idx, _) in Op::ALL.iter().enumerate() {
        assert_eq!(enc[h + idx * 10 + 1], Backend::Missing as u8 as f64);
    }
}

#[cfg(all(unix, not(target_os = "android")))]
#[test]
fn resolve_voxcpm_bundle_enforces_fp16_and_vtcm_requirements() {
    use std::process::Command;
    let npu_for_soc = |model: &str, soc_id: Option<&str>| {
        let sigs = voice_hal::soc_registry::SocSignals { soc_manufacturer: Some("Qualcomm"), soc_model: Some(model), soc_id, ..Default::default() };
        let voice_hal::soc_registry::SocIdentityResolution::Matched(e) = voice_hal::soc_registry::resolve_soc_identity(&sigs) else { panic!("no match for {model}"); };
        NpuCapability {
            vendor: voice_hal::NpuVendor::QualcommHexagon { arch: e.hexagon_arch },
            fast_rpc_accessible: true,
            auth_policy: voice_hal::AccelAuthPolicy::Authoritative { soc_id: e.id, backend_id: e.backend, target_tag: e.target_tag, hexagon_arch: e.hexagon_arch, native_w4a16: true, native_fp16: e.native_fp16, physical_vtcm_mb: e.physical_vtcm_mb },
        }
    };
    let root = std::env::temp_dir().join(format!("bellbird_voxcpm_caps_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (plugin_dir, backend_dir) = (root.join("plugin"), root.join("bundle"));
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&backend_dir).unwrap();
    let include_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("voice-hal/include");
    let (src, so) = (root.join("mock_caps.c"), plugin_dir.join("libvoice_plugin_qnn.so"));
    std::fs::write(&src, r#"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "voice_accel_plugin.h"
int32_t voice_accel_probe_v3(const char* rt, const char* req, VoiceAccelInfo* out) { (void)rt; memset(out,0,sizeof(*out)); out->abi_version=VOICE_ACCEL_ABI_VERSION; out->max_batch=1; strcpy(out->backend_id,"qnn"); strncpy(out->target_tag,req?req:"qnn:v79",sizeof(out->target_tag)-1); strcpy(out->backend_name,"mock-caps"); return VOICE_ACCEL_OK; }
int32_t voice_accel_open_v3(const char* rt, const char* c, const uint8_t fp[16], const char* sg, const VoiceAccelOpenConfig* cfg, void** o) { (void)rt;(void)c;(void)fp;(void)sg;(void)cfg; *o=malloc(1); return *o?VOICE_ACCEL_OK:VOICE_ACCEL_ERR_RUNTIME; }
int32_t voice_accel_run_v3(void* h, const VoiceAccelRunParams* p, const VoiceTensorIn* i, uint32_t ni, const VoiceTensorOut* o, uint32_t no) { (void)h;(void)p;(void)i;(void)ni;(void)o;(void)no; return VOICE_ACCEL_OK; }
void voice_accel_close_v3(void* h) { free(h); }
const char* voice_accel_last_error_v3(void* h) { (void)h; return "mock"; }
"#).unwrap();
    assert!(Command::new("cc").args(["-shared", "-fPIC", "-I"]).arg(&include_dir).arg(&src).arg("-o").arg(&so).status().unwrap().success());
    let cfg = AccelOffloadConfig { policy: AccelPolicy::Auto, plugin_dir: Some(plugin_dir), graph_dir: Some(backend_dir.clone()), initial_perf_hint: PerfHint::Balanced };
    let manifest_path = backend_dir.join("accel_bundle_manifest.json");

    std::fs::write(&manifest_path, r#"{"schema_version":1,"backend_id":"qnn","target_tag":"qnn:v73","subgraphs":{"voxcpm2.locdit.b1":{}}}"#).unwrap();
    assert_eq!(resolve_voxcpm_accel_bundle(&DeviceProfile::probe().with_npu(npu_for_soc("SM7675", Some("632"))), &root, [0x66; 16], false, &cfg, None).profile, ExecutionProfile::CpuOnly);
    assert_eq!(resolve_voxcpm_accel_bundle(&DeviceProfile::probe().with_npu(npu_for_soc("SM8550", Some("519"))), &root, [0x66; 16], false, &cfg, None).profile, ExecutionProfile::HybridAccel(AccelTarget::from_tag("qnn:v73").unwrap()));

    std::fs::write(&manifest_path, r#"{"schema_version":1,"backend_id":"qnn","target_tag":"qnn:v85","requires":{"fp16":true,"min_vtcm_mb":12},"subgraphs":{"voxcpm2.locdit.b1":{}}}"#).unwrap();
    assert_eq!(resolve_voxcpm_accel_bundle(&DeviceProfile::probe().with_npu(npu_for_soc("SM8950", Some("735"))), &root, [0x66; 16], false, &cfg, None).profile, ExecutionProfile::CpuOnly);
    assert_eq!(resolve_voxcpm_accel_bundle(&DeviceProfile::probe().with_npu(npu_for_soc("SM8975", Some("707"))), &root, [0x66; 16], false, &cfg, None).profile, ExecutionProfile::HybridAccel(AccelTarget::from_tag("qnn:v85").unwrap()));
    let _ = std::fs::remove_dir_all(&root);
}
