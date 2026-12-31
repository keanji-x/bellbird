use super::*;
use std::sync::Mutex;
use std::time::Instant;

#[test]
fn catalog_ids_and_names_are_unique() {
    let bindings = [
        (Op::P0, "model.stage0"),
        (Op::P1, "model.stage1"),
        (Op::Res, "model.stage2"),
        (Op::Dit, "model.solver"),
        (Op::Enc, "model.encoder"),
    ];
    for (i, &op) in Op::ALL.iter().enumerate() {
        assert!(op.id() > 0);
        let name = bindings
            .iter()
            .find_map(|&(bound_op, name)| (bound_op == op).then_some(name))
            .expect("binding for op");
        assert_eq!(Op::find_in(name, &bindings), Some(op));
        assert!(!Op::ALL[..i].iter().any(|other| other.id() == op.id()));
    }
    assert_eq!(Op::find_in("model.unknown", &bindings), None);
    assert_eq!(Op::find_in("model.stage0", &[]), None);
}

#[test]
fn records_are_scoped_versioned_and_bounded() {
    let a = Observation::default();
    let b = Observation::default();
    let _scope = a.attach();
    {
        let _nested = b.attach();
        Probe::start(Op::Enc).failed();
    }
    assert!(!Probe::start(Op::P0).finish(&[
        3.,
        4.,
        f32::NAN,
        f32::INFINITY,
        0.,
        0.,
        0.,
        0.,
        f32::NEG_INFINITY
    ]));
    let mut out = [0.; 128];
    assert_eq!(a.encode(&mut out[..5]), 0);
    assert_eq!(a.encode(&mut out), 36 + Op::ALL.len() * 10);
    let h = out[1] as usize;
    assert_eq!(h, 36);
    assert_eq!(&out[h + 4..h + 6], &[1., 4.]);
    assert_eq!(out[h + 7], 3.);
    assert_eq!(out[h + 4 * 10 + 1], 0.);
    assert_eq!(out[30], FaultKind::NonFinite as u8 as f64);
    assert_eq!(out[31], Op::P0.id() as f64);
    assert_eq!(out[34], StreamLmBackend::Unknown as u8 as f64);
    assert_eq!(out[35], 0.);
    b.encode(&mut out);
    assert_eq!(out[h + 4 * 10 + 1], 3.);
    assert_eq!(out[h + 4], 0.);
}

#[test]
fn fault_classification_extracts_ssr_codes_without_leaking_text() {
    let ssr = "voice_accel_run_v3 failed (rc=-4): Non-zero status code returned while running \
               QNN_17157303550380448379_1 node. Status Message: NPU crashed. SSR detected. \
               Caused QNN graph execute error. Error code: 1007";
    let f = Fault::from_error_message(Some(Op::P0), ssr);
    assert_eq!(
        f,
        Fault {
            kind: FaultKind::NpuSsr,
            op: Some(Op::P0),
            rc_abs: 4,
            vendor_code: 1007,
        }
    );

    // First fault wins; cascading poisoned errors must not overwrite the root SSR.
    let obs = Observation::default();
    let _scope = obs.attach();
    Probe::start(Op::P0).failed_with_error(ssr);
    Probe::start(Op::P1)
        .failed_with_error("BaseLM plugin `qnn-htp-v73` disabled after prior backend failure");
    let mut out = [0.0; 128];
    let n = obs.encode(&mut out);
    assert_eq!(n, 36 + Op::ALL.len() * 10);
    assert_eq!(&out[30..34], &[8.0, 1.0, 4.0, 1007.0]);

    // Hostile oversized numbers are rejected safely (bounded to 0).
    let hostile = "/private/user/path rc=-99999 Error code: 999999999999";
    let hf = Fault::from_error_message(None, hostile);
    assert_eq!(
        hf,
        Fault {
            kind: FaultKind::Internal,
            op: None,
            rc_abs: 0,
            vendor_code: 0,
        }
    );
}

#[test]
fn fault_kind_as_str_and_qnn_error_handle_parsing() {
    let cases = [
        (FaultKind::None, "none"),
        (FaultKind::PluginRuntime, "plugin_runtime"),
        (FaultKind::PluginIo, "plugin_io"),
        (FaultKind::PluginUnsup, "plugin_unsup"),
        (FaultKind::PluginInvalid, "plugin_invalid"),
        (FaultKind::NonFinite, "non_finite"),
        (FaultKind::BackendPoisoned, "backend_poisoned"),
        (FaultKind::RecoveryExhausted, "recovery_exhausted"),
        (FaultKind::NpuSsr, "npu_ssr"),
        (FaultKind::OpenFailed, "open_failed"),
        (FaultKind::Internal, "internal"),
    ];
    for (kind, expected) in cases {
        assert_eq!(kind.as_str(), expected);
    }

    let handle_err = "voice_accel_run_v3 failed (rc=-4): QNN error handle: 8003";
    assert_eq!(
        Fault::from_error_message(Some(Op::P0), handle_err),
        Fault {
            kind: FaultKind::PluginRuntime,
            op: Some(Op::P0),
            rc_abs: 4,
            vendor_code: 8003,
        }
    );
    assert_eq!(
        Fault::from_error_message(None, "QNN error handle: 9999999").vendor_code,
        0
    );
    assert_eq!(
        Fault::from_error_message(None, "QNN error handle: 1007X").vendor_code,
        0
    );
    for (sg, msg, kind, rc_abs, vendor_code) in [
        ("rc=-1 error_code=1007", "voice_accel_open_v3(rc=-1 error_code=1007) failed (rc=-2): voice_accel_open_v3(rc=-1 error_code=1007): missing", FaultKind::OpenFailed, 2, 0),
        ("poisoned", "voice_accel_open_v3(poisoned) failed (rc=-2): voice_accel_open_v3(poisoned): subgraph not bundled in this manifest", FaultKind::OpenFailed, 2, 0),
        ("error_code=1007", "subgraph_id contains interior NUL: error_code=1007", FaultKind::PluginInvalid, 0, 0),
        ("0", "voice_accel_open_v3(0) failed (rc=-4): voice_accel_open_v3(0): Error code: 1007", FaultKind::NpuSsr, 4, 1007),
        ("code", "voice_accel_open_v3(code) failed (rc=-4): Error code: 3110", FaultKind::OpenFailed, 4, 3110),
        ("8", "voice_accel_open_v3(8) failed (rc=-4): QNN error handle: 8003", FaultKind::OpenFailed, 4, 8003),
        ("sg.a", "voice_accel_open_v3(sg.a) failed (rc=-3): voice_accel_open_v3(sg.a): missing precompiled context /data/models error_code=1007 pack/sg.a.ctx.onnx", FaultKind::OpenFailed, 3, 0),
        ("sg.a", "voice_accel_open_v3(sg.a) failed (rc=-4): voice_accel_open_v3(sg.a): missing precompiled context /data/models error_code=1007 pack/sg.a.ctx.onnx", FaultKind::OpenFailed, 4, 0),
        ("sg.a", "voice_accel_open_v3(sg.a) failed (rc=-4): voice_accel_open_v3: ADSP_LIBRARY_PATH already pinned to '/data/error_code=1007/lib'; refusing conflicting runtime_dir '/data/other'", FaultKind::OpenFailed, 4, 0),
        ("non-finite", "voice_accel_open_v3(non-finite) failed (rc=-4): [E_DANGLING_CTX] voice_accel_open_v3(non-finite): shared EP context group is dangling or failed to close cleanly; failing closed", FaultKind::OpenFailed, 4, 0),
        ("sg.a", "voice_accel_open_v3(sg.a) failed (rc=-4): voice_accel_prepare_cache_v3: QNN EP did not produce context binary at /data/error_code=1007/tmp", FaultKind::OpenFailed, 4, 0),
        ("sg.a", "voice_accel_open_v3(sg.a) returned OK with NULL handle", FaultKind::OpenFailed, 0, 0),
    ] {
        assert_eq!(Fault::from_open_error_message(sg, msg), Fault { kind, op: None, rc_abs, vendor_code }, "sg={sg} msg={msg}");
    }
}

#[test]
fn opened_local_does_not_clobber_latest_inventory() {
    let _guard = LATEST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut baseline = Catalog::default();
    baseline.opened_local(Op::P0, true, true);
    baseline.opened_local(Op::Dit, true, true);
    baseline.publish();

    let mut speculative = Catalog::default();
    speculative.opened_local(Op::Dit, false, true);
    let latest = Catalog::latest();
    assert_eq!(latest.0[Op::P0 as usize].backend, Backend::Htp);
    assert_eq!(latest.0[Op::Dit as usize].backend, Backend::Htp);
    assert!(!latest.0[Op::Dit as usize].open_failed);

    Catalog::reset_latest();
    let reset = Catalog::latest();
    assert_eq!(reset.0[Op::P0 as usize].backend, Backend::Missing);
    assert_eq!(reset.0[Op::Dit as usize].backend, Backend::Missing);
}
static LATEST_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn failed_open_survives_cpu_fallback() {
    let _guard = LATEST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut c = Catalog::default();
    c.opened(Op::Dit, false, true);
    c.cpu(&[Op::Dit]);
    assert!(c.0[Op::Dit as usize].open_failed);
    assert_eq!(c.0[Op::Dit as usize].backend, Backend::Cpu);
}

#[test]
fn sdk_is_numeric_and_per_graph() {
    let bindings = [
        (Op::P0, "model.stage0"),
        (Op::P1, "model.stage1"),
        (Op::Res, "model.stage2"),
    ];
    let mut c = Catalog::default();
    c.manifest(
        &serde_json::json!({"subgraphs":{"model.stage0":{"qnn_sdk_version":"2.48.40"},"model.stage1":{"qnn_sdk_version":"2.42.0"},"model.stage2":{"qnn_sdk_version":"2.48\nsecret"}}}),
        &bindings,
    );
    assert_eq!(c.0[0].sdk, Some((2, 48)));
    assert_eq!(c.0[1].sdk, Some((2, 42)));
    assert_eq!(c.0[2].sdk, None);
}

#[test]
fn splits_are_not_seams() {
    let mut f = Facts::default();
    f.pcm(&[0, 0], true);
    f.pcm(&[0, 64], false);
    assert_eq!(f.boundary, 0);
    f.pcm(&[0, 0], true);
    assert_eq!(f.boundary, 1);
}

#[test]
fn stream_lm_backend_and_fallback_encode_at_slots_34_and_35() {
    let mut out = [0.0; 128];
    let default_obs = Observation::default();
    assert_eq!(default_obs.encode(&mut out), 36 + Op::ALL.len() * 10);
    assert_eq!(out[1], 36.0);
    assert_eq!(out[34], StreamLmBackend::Unknown as u8 as f64);
    assert_eq!(out[35], 0.0);

    let accel_obs = Observation::default();
    accel_obs.update(|s| {
        s.stream_lm_backend = StreamLmBackend::Accel;
        s.stream_fallback_triggered = false;
    });
    assert_eq!(accel_obs.encode(&mut out), 36 + Op::ALL.len() * 10);
    assert_eq!(out[34], 1.0);
    assert_eq!(out[35], 0.0);

    let cpu_fallback_obs = Observation::default();
    cpu_fallback_obs.update(|s| {
        s.stream_lm_backend = StreamLmBackend::Cpu;
        s.stream_fallback_triggered = true;
    });
    assert_eq!(cpu_fallback_obs.encode(&mut out), 36 + Op::ALL.len() * 10);
    assert_eq!(out[34], 2.0);
    assert_eq!(out[35], 1.0);
}

mod benchmark {
    use super::*;
    use std::hint::black_box;

    // Comparative microbenchmark, never a timing assertion on shared runners.
    // Use a release build. The v1 guard already scans every accelerator output.
    #[test]
    #[ignore = "manual release benchmark"]
    fn operator_cost() {
        let lm = vec![0.25_f32; 2048];
        let vel = vec![0.5_f32; 512];
        let run = |observed: bool| {
            let mut samples = [0; 101];
            for elapsed in &mut samples {
                let t = Instant::now();
                let obs = Observation::default();
                let _scope = obs.attach();
                for _ in 0..50 {
                    for op in [Op::P0, Op::P1, Op::Res, Op::Enc]
                        .into_iter()
                        .chain([Op::Dit; 10])
                    {
                        let x = black_box(if op == Op::Dit { &vel } else { &lm });
                        black_box(if observed {
                            Probe::start(op).finish(x)
                        } else {
                            x.iter().all(|v| v.is_finite())
                        });
                    }
                    if observed {
                        record(|s| s.patch(black_box(&vel[..256])));
                    }
                }
                *elapsed = t.elapsed().as_nanos() as i64;
            }
            samples.sort_unstable();
            samples[50]
        };
        let baseline = run(false);
        let observed = run(true);
        eprintln!(
            "50 patches, ns median v1={baseline} v2={observed} delta={}",
            observed - baseline
        );
    }
}
