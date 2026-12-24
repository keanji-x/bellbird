"""Unit tests for Parcel decoding, power/Joules integration, and all 15 diagnostic rules."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bellbird_prof.clock_align import ClockAlignment
from bellbird_prof.diagnostics import count_playback_gaps_and_underruns, evaluate_all_rules
from bellbird_prof.parser import HwSample, LogAlert, PerfEvent, ThreadSample
from bellbird_prof.power import (
    calibrate_and_build_power_series,
    integrate_energy,
    unpack_batprop_parcel,
)


def _ev(ev: str, t_ms: float | None = 1000.0, **fields) -> PerfEvent:
    f = {"ev": ev, **fields}
    if t_ms is not None:
        f["t_ms"] = t_ms
    return PerfEvent(ev=ev, t_ms=t_ms, fields=f, raw_fields={k: str(v) for k, v in f.items()})


def _align(precise: bool = True) -> ClockAlignment:
    return ClockAlignment(
        mode="boottime_native" if precise else "unaligned_mixed_clock",
        offset_ms=0.0,
        origin_ms=0.0,
        confidence="high" if precise else "low",
        precise_attribution=precise,
    )


def test_unpack_batprop_parcel_validation() -> None:
    pos = "BATPROP Result: Parcel( 0x00000000: 00000000 00000000 00000001 001c6d58 '....' 0x00000010: 00000000 ffffffff '....')"
    assert unpack_batprop_parcel(pos) == 1863000

    neg32 = "BATPROP Result: Parcel( 0x00000000: 00000000 00000000 00000001 ffe392a8 '....' 0x00000010: 00000000 ffffffff '....')"
    assert unpack_batprop_parcel(neg32) == -1863000

    neg64 = "BATPROP Result: Parcel( 0x00000000: 00000000 00000000 00000001 ffe392a8 '....' 0x00000010: ffffffff ffffffff '....')"
    assert unpack_batprop_parcel(neg64) == -1863000

    # Binder error status / null marker / Integer.MIN_VALUE sentinel -> None.
    assert unpack_batprop_parcel("Parcel( 0x00000000: ffffffff 00000000 00000000 00000000 )") is None
    assert unpack_batprop_parcel("Parcel( 0x00000000: 00000000 00000000 00000000 00000000 )") is None
    assert unpack_batprop_parcel("Parcel( 0x00000000: 00000000 00000000 00000001 80000000 00000000 ffffffff )") is None


def test_power_calibration_polarity_units_baseline_and_joules() -> None:
    samples = [
        HwSample(t_up_ms=0.0, current_raw=-250.0, voltage_mv=4000.0, battery_status=3),
        HwSample(t_up_ms=500.0, current_raw=-250.0, voltage_mv=4000.0, battery_status=3),
        HwSample(t_up_ms=1000.0, current_raw=-250.0, voltage_mv=4000.0, battery_status=3),
        HwSample(t_up_ms=2000.0, current_raw=-1500.0, voltage_mv=4000.0, battery_status=3),
        HwSample(t_up_ms=3000.0, current_raw=-1500.0, voltage_mv=4000.0, battery_status=3),
        HwSample(t_up_ms=4000.0, current_raw=-1500.0, voltage_mv=4000.0, battery_status=3),
    ]
    pts, cal = calibrate_and_build_power_series(samples, _align(), first_active_aligned_ms=2000.0)
    assert cal.power_valid is True
    assert cal.unit == "mA"
    assert cal.polarity == -1
    assert cal.baseline_source == "pre_play"
    assert abs(cal.idle_w - 1.0) < 1e-3
    en = integrate_energy(pts, 2000.0, 4000.0, power_valid=True, has_baseline=True)
    assert en.total_j is not None and abs(en.total_j - 12.0) < 0.05
    assert en.net_j is not None and abs(en.net_j - 10.0) < 0.05

    # Without baseline, net_j / avg_net_w must be None (never copying total_j!).
    en_nb = integrate_energy(pts, 2000.0, 4000.0, power_valid=True, has_baseline=False)
    assert en_nb.total_j is not None
    assert en_nb.net_j is None
    assert en_nb.avg_net_w is None


def test_power_missing_reads_gap_cap_single_sample_and_charging_isolation() -> None:
    # Single charging sample out of 20 invalidates power.
    mixed = [
        HwSample(t_up_ms=float(i * 500), current_raw=1000000.0, voltage_mv=4000.0, battery_status=3)
        for i in range(19)
    ] + [
        HwSample(t_up_ms=9500.0, current_raw=500000.0, voltage_mv=4200.0, battery_status=2, charging=True)
    ]
    pts_c, cal_c = calibrate_and_build_power_series(mixed, _align())
    assert cal_c.power_valid is False
    assert cal_c.invalid_reason == "charging_active"
    assert all(p.delta_w is None for p in pts_c)

    # Physical sanity guard: > 60 W under mA assumption infers uA.
    spike_ua = [
        HwSample(t_up_ms=0.0, current_raw=4000.0, voltage_mv=4000.0, battery_status=3),
        HwSample(t_up_ms=500.0, current_raw=20000.0, voltage_mv=4000.0, battery_status=3),
    ]
    _, cal_u = calibrate_and_build_power_series(spike_ua, _align())
    assert cal_u.unit == "uA"

    # Missing read stays None; single sample NOT extrapolated across 60s; gap > 5s skipped -> coverage < 0.5 -> None.
    sparse = [
        HwSample(t_up_ms=0.0, current_raw=None, voltage_mv=4000.0, battery_status=3),
        HwSample(t_up_ms=1000.0, current_raw=1500000.0, voltage_mv=4000.0, battery_status=3),
        HwSample(t_up_ms=40000.0, current_raw=1500000.0, voltage_mv=4000.0, battery_status=3),
    ]
    pts_s, cal_s = calibrate_and_build_power_series(sparse, _align(), manual_idle_w=0.5)
    assert pts_s[0].watts is None
    en_sparse = integrate_energy(pts_s, 0.0, 60000.0, power_valid=cal_s.power_valid, has_baseline=True)
    assert en_sparse.avg_w is None and en_sparse.total_j is None


def test_gap_dedup_and_underrun_delta_sum() -> None:
    events = [
        _ev("play_state", 1000.0, state="gap", seg="seg_4", gap_ms=18000),
        _ev("play_state", 1000.0, state="promote", seg="seg_4", gap_ms=18000),
        _ev("play_state", 20000.0, state="gap", seg="seg_5", gap_ms=20000),
        _ev("play_state", 20100.0, state="promote", seg="seg_5", gap_ms=20000),
        _ev("play_state", 25000.0, state="underrun", seg="seg_5", underruns=3),
    ]
    gaps, urs, max_gap, _ = count_playback_gaps_and_underruns(
        events, [LogAlert(kind="audio_underrun", message="code=AUDIO_UNDERRUN", count=2)]
    )
    assert gaps == 2
    assert urs == 5
    assert max_gap == 20000.0


def test_rule_precision_regressions() -> None:
    # 1. RUN_OPTS_FLAPPING includes zero-ovr rows: 50 / (50 + 100) = 33.3% -> does NOT fire.
    flap_ev = [
        _ev("qnn_stat", 1000.0, sg="s0", role="aux", init_perf=1, perf=0, calls=50, ovr=50, run_ms=100.0, bnd_ms=5.0),
        _ev("qnn_stat", 2000.0, sg="s0", role="aux", init_perf=1, perf=1, calls=100, ovr=0, run_ms=100.0, bnd_ms=5.0),
    ]
    assert "RUN_OPTS_FLAPPING" not in {
        f.id
        for f in evaluate_all_rules(
            events=flap_ev, samples=[], power_points=[], power_cal=calibrate_and_build_power_series([], _align())[1],
            alerts=[], device_meta={}, alignment=_align()
        )
    }

    # 2. HETERO_CONTENTION does NOT fire with 0 GPU events even at 16W peak.
    high_w_sps = [
        HwSample(t_up_ms=float(i * 500), current_raw=4000000.0, voltage_mv=4000.0, battery_status=3)
        for i in range(4)
    ]
    pts, cal = calibrate_and_build_power_series(high_w_sps, _align())
    assert "HETERO_CONTENTION" not in {
        f.id
        for f in evaluate_all_rules(
            events=[_ev("lm_win", 1500.0, seg=1, wall_ms=1000.0)],
            samples=high_w_sps, power_points=pts, power_cal=cal, alerts=[], device_meta={}, alignment=_align()
        )
    }

    # 3. COLD_START_HTP_STALL does NOT compare cached=0 vs cached=1.
    cache_ev = [
        _ev("lm_prefill", 1000.0, seg=1, cached=0, wall_ms=1000.0),
        _ev("lm_prefill", 5000.0, seg=2, cached=1, wall_ms=200.0),
        _ev("lm_prefill", 9000.0, seg=3, cached=1, wall_ms=210.0),
    ]
    assert "COLD_START_HTP_STALL" not in {
        f.id
        for f in evaluate_all_rules(
            events=cache_ev, samples=[], power_points=[], power_cal=cal, alerts=[], device_meta={}, alignment=_align()
        )
    }

    # 4. UI_RASTER_BIG_CORE_HOG ignores single transient sample even in a short 5-sample run.
    ui_sps = [
        HwSample(t_up_ms=float(i * 500), threads=[ThreadSample(1, 2, 7, 25.0, "1.raster")] if i == 0 else [])
        for i in range(5)
    ]
    assert "UI_RASTER_BIG_CORE_HOG" not in {
        f.id
        for f in evaluate_all_rules(
            events=[], samples=ui_sps, power_points=[], power_cal=cal, alerts=[], device_meta={}, alignment=_align()
        )
    }

    # 4b. HETERO_CONTENTION uses GPU run_ms ONLY (not gate wait_ms!).
    # NPU 1000..1500ms, GPU ending 2000ms with wait_ms=900, run_ms=100 (actual exec 1900..2000ms -> NO overlap!).
    no_ovl_evs = [
        _ev("lm_win", 1500.0, seg=1, win=0, wall_ms=500.0),
        _ev("gpu_blk", 2000.0, blk=0, wait_ms=900.0, run_ms=100.0),
        _ev("gpu_blk", 3000.0, blk=1, wait_ms=0.0, run_ms=100.0),
    ]
    assert "HETERO_CONTENTION" not in {
        f.id
        for f in evaluate_all_rules(
            events=no_ovl_evs, samples=[], power_points=[], power_cal=cal, alerts=[], device_meta={}, alignment=_align()
        )
    }

    # 5. BND_SPIKE_BIG_CORE_DROP disabled when precise_attribution=False.
    bnd_evs = [
        _ev("qnn_stat", 1000.0 + i * 50.0, sg="music1", role="aux", calls=5, ovr=0, run_ms=100.0, bnd_ms=2.0)
        for i in range(12)
    ] + [
        _ev("qnn_stat", 7000.0 + i * 50.0, sg="music1", role="aux", calls=5, ovr=0, run_ms=100.0, bnd_ms=12.0)
        for i in range(12)
    ]
    bnd_sps = [
        HwSample(t_up_ms=1000.0 + i * 100.0, cpufreq_khz={"policy6": 3800000}) for i in range(6)
    ] + [
        HwSample(t_up_ms=7000.0 + i * 100.0, cpufreq_khz={"policy6": 1000000}) for i in range(6)
    ]
    assert "BND_SPIKE_BIG_CORE_DROP" not in {
        f.id
        for f in evaluate_all_rules(
            events=bnd_evs, samples=bnd_sps, power_points=[], power_cal=cal, alerts=[], device_meta={}, alignment=_align(precise=False)
        )
    }

    # 6. SILENT_CPU_FALLBACK ignores intentional CPU-only run.
    assert "SILENT_CPU_FALLBACK" not in {
        f.id
        for f in evaluate_all_rules(
            events=[_ev("stage", 1000.0, stage="locdit", backend="cpu", total_us=5000)],
            samples=[], power_points=[], power_cal=cal, alerts=[], device_meta={"active_backend": "cpu"}, alignment=_align()
        )
    }

    # 7. QNN_FEATURE_DEGRADED ignores standalone graphs with share_ctx=0 (e.g. dit0_s256, dec_front, lyrics0)
    #    even alongside a healthy shared-context sibling group (music0..1 with share_ctx=1),
    #    but DOES flag when a sibling within that shared-context family drops to share_ctx=0.
    standalone_qnn_evs = [
        _ev("qnn_open", 100.0, sg="music0", target="qnn:htp-v79", rpc_lat_ok=1, htp_shared="ok", share_ctx=1, vtcm_mb=0),
        _ev("qnn_open", 110.0, sg="music1", target="qnn:htp-v79", rpc_lat_ok=1, htp_shared="ok", share_ctx=1, vtcm_mb=0),
        _ev("qnn_open", 120.0, sg="dspark_draft", target="qnn:htp-v79", rpc_lat_ok=1, htp_shared="ok", share_ctx=0, vtcm_mb=0),
        _ev("qnn_open", 130.0, sg="dit0_s256", target="qnn:htp-v79", rpc_lat_ok=1, htp_shared="off", share_ctx=0, vtcm_mb=0),
        _ev("qnn_open", 140.0, sg="dec_front", target="qnn:htp-v79", rpc_lat_ok=1, htp_shared="off", share_ctx=0, vtcm_mb=0),
        _ev("qnn_open", 150.0, sg="lyrics0", target="qnn:htp-v79", rpc_lat_ok=1, htp_shared="off", share_ctx=0, vtcm_mb=0),
    ]
    assert "QNN_FEATURE_DEGRADED" not in {
        f.id
        for f in evaluate_all_rules(
            events=standalone_qnn_evs, samples=[], power_points=[], power_cal=cal, alerts=[], device_meta={"soc": "SM8750"}, alignment=_align()
        )
    }
    broken_sibling_evs = standalone_qnn_evs + [
        _ev("qnn_open", 160.0, sg="music2", target="qnn:htp-v79", rpc_lat_ok=1, htp_shared="ok", share_ctx=0, vtcm_mb=0),
    ]
    broken_findings = {
        f.id: f
        for f in evaluate_all_rules(
            events=broken_sibling_evs, samples=[], power_points=[], power_cal=cal, alerts=[], device_meta={"soc": "SM8750"}, alignment=_align()
        )
    }
    assert "QNN_FEATURE_DEGRADED" in broken_findings
    assert broken_findings["QNN_FEATURE_DEGRADED"].evidence == "music2:share_ctx=0"


def test_all_15_diagnostic_rules_fire_with_zero_pii_evidence() -> None:
    events = [
        _ev("qnn_stat", 1000.0, sg="music0", role="aux", init_perf=1, perf=0, calls=100, ovr=100, run_ms=200.0, bnd_ms=5.0),
        _ev("npu_release", 2000.0, seg=1),
        _ev("seg_start", 2500.0, seg=1, bg=0, thermal=0, lm_perf=0, dit_perf=2, dec_perf=0),
        _ev("play_state", 3000.0, state="gap", seg="seg_1", gap_ms=420),
        _ev("fallback", 3200.0, stage="locdit", backend="cpu", fault=7),
        _ev("qnn_open", 500.0, sg="dit0", target="qnn:htp-v85", rpc_lat_ok=0, htp_shared="fallback", share_ctx=0, vtcm_mb=4),
        _ev("lm_prefill", 1000.0, seg=1, cached=0, wall_ms=1200.0),
        _ev("lm_prefill", 5000.0, seg=2, cached=0, wall_ms=200.0),
        _ev("lm_prefill", 9000.0, seg=3, cached=0, wall_ms=210.0),
        # True solo GPU vs overlapping GPU (run_ms + wait_ms) with NPU.
        _ev("lm_win", 6000.0, seg=2, win=0, wall_ms=1500.0),
        _ev("gpu_blk", 3800.0, blk=0, run_ms=80.0, wait_ms=20.0),  # solo: 100 ms
        _ev("gpu_blk", 5500.0, blk=1, run_ms=130.0, wait_ms=30.0),  # overlap: 160 ms (+60%)
        _ev("qnn_stat", 4000.0, sg="heavy_bnd", role="aux", init_perf=1, perf=1, calls=20, ovr=0, run_ms=100.0, bnd_ms=40.0),
    ]
    for i in range(12):
        events.append(_ev("qnn_stat", 1000.0 + i * 50.0, sg="music1", role="aux", init_perf=1, perf=1, calls=5, ovr=0, run_ms=100.0, bnd_ms=2.0))
    for i in range(12):
        events.append(_ev("qnn_stat", 7000.0 + i * 50.0, sg="music1", role="aux", init_perf=1, perf=1, calls=5, ovr=0, run_ms=100.0, bnd_ms=12.0))

    samples = []
    for i in range(6):
        samples.append(
            HwSample(
                t_up_ms=1000.0 + i * 100.0,
                current_raw=1000000.0,
                voltage_mv=4000.0,
                battery_status=3,
                bat_c=31.0,
                therm_os=0,
                therm_hr=0.92,
                cpufreq_khz={"policy0": 2400000, "policy6": 3800000},
                threads=[
                    ThreadSample(100, 101, 1, 55.0, "bellbird-music"),
                    ThreadSample(100, 102, 7, 25.0, "1.raster"),
                ],
            )
        )
    for i in range(6):
        samples.append(
            HwSample(
                t_up_ms=7000.0 + i * 100.0,
                current_raw=3800000.0,
                voltage_mv=3800.0,
                battery_status=3,
                bat_c=40.5,
                therm_os=2,
                therm_hr=1.05,
                cpufreq_khz={"policy0": 2200000, "policy6": 1000000},
                threads=[
                    ThreadSample(100, 101, 1, 55.0, "bellbird-music"),
                    ThreadSample(100, 102, 7, 28.0, "1.raster"),
                ],
            )
        )

    alerts = [
        LogAlert(kind="shmem_8003", message="code=QNN_8003", code="QNN_8003", pid=100, tid=101),
        LogAlert(kind="audio_underrun", message="code=AUDIO_UNDERRUN", code="AUDIO_UNDERRUN", count=1, pid=100, tid=102),
    ]
    pts, cal = calibrate_and_build_power_series(samples, _align())
    findings = evaluate_all_rules(
        events=events,
        samples=samples,
        power_points=pts,
        power_cal=cal,
        alerts=alerts,
        device_meta={"soc": "SM8950", "cpu_clusters": {"policy0": {"max": "2400000", "cpus": "0 1"}, "policy6": {"max": "3800000", "cpus": "6 7"}}},
        alignment=_align(),
        active_pid=100,
    )
    by_id = {f.id: f for f in findings}
    expected_14 = {
        "RUN_OPTS_FLAPPING",
        "NPU_IDLE_BUBBLE",
        "AUDIO_UNDERRUN_OR_GAP",
        "SILENT_CPU_FALLBACK",
        "QNN_FEATURE_DEGRADED",
        "THERMAL_POLICY_MISMATCH",
        "COLD_START_HTP_STALL",
        "HETERO_CONTENTION",
        "QNN_BOUNDARY_OVERHEAD",
        "THERMAL_THROTTLE_INFLECTION",
        "CPU_AFFINITY_MISMATCH",
        "BND_SPIKE_BIG_CORE_DROP",
        "UI_RASTER_BIG_CORE_HOG",
        "QNN_SHMEM_MAPPING_8003",
    }
    assert expected_14.issubset(by_id.keys()), f"Missing rules: {expected_14 - set(by_id.keys())}"
    # Verify Zero-PII structured evidence for 8003.
    assert by_id["QNN_SHMEM_MAPPING_8003"].evidence == "code=QNN_8003 count=1 source=active_pid"

    # 15. CHARGING_POWER_INVALID
    chg_samples = [
        HwSample(t_up_ms=0.0, current_raw=800000.0, voltage_mv=4200.0, battery_status=2, charging=True),
        HwSample(t_up_ms=500.0, current_raw=800000.0, voltage_mv=4200.0, battery_status=2, charging=True),
    ]
    c_pts, c_cal = calibrate_and_build_power_series(chg_samples, _align())
    c_findings = evaluate_all_rules(
        events=[], samples=chg_samples, power_points=c_pts, power_cal=c_cal, alerts=[], device_meta={}, alignment=_align()
    )
    assert any(f.id == "CHARGING_POWER_INVALID" and f.severity == "WARN" for f in c_findings)


def test_power_r2_parcel_status_mixed_sources_gap_cap_and_idle() -> None:
    from bellbird_prof.diagnostics import compute_observable_rules
    from bellbird_prof.parser import parse_sys_samples
    from bellbird_prof.power import integrate_energy, unpack_batprop_parcel

    # 1. Parcel words[1]=ffffffff (status error) must return None and allow sysfs fallback!
    err_parcel = "BATPROP Result: Parcel( 0x00000000: 00000000 ffffffff 00000001 00000000 00000000 ffffffff )"
    assert unpack_batprop_parcel(err_parcel) is None
    sp_fb = parse_sys_samples(
        "=== SAMPLE t_up_ms=1000 ===\n"
        f"{err_parcel}\n"
        "CURRENT_NOW=1200000\n"
    )
    assert sp_fb[0].current_raw == 1200000.0

    # 2. Mixed Parcel (uA) and sysfs (mA) calibrated independently at 4V -> both 4.0 W!
    mixed_sps = [
        HwSample(t_up_ms=0.0, current_raw=1000000.0, current_unit_hint="uA", voltage_mv=4000.0, battery_status=3),
        HwSample(t_up_ms=1000.0, current_raw=1000.0, current_unit_hint=None, voltage_mv=4000.0, battery_status=3),
    ]
    m_pts, m_cal = calibrate_and_build_power_series(mixed_sps, _align())
    assert m_cal.unit == "mixed"
    assert abs(m_pts[0].watts - 4.0) < 0.01 and abs(m_pts[1].watts - 4.0) < 0.01

    # 3. Bracketing gap > 5 s (0s and 6s) MUST NOT yield 100% coverage on [2s, 6s]!
    gap_sps = [
        HwSample(t_up_ms=0.0, current_raw=1000000.0, current_unit_hint="uA", voltage_mv=4000.0, battery_status=3),
        HwSample(t_up_ms=6000.0, current_raw=1000000.0, current_unit_hint="uA", voltage_mv=4000.0, battery_status=3),
    ]
    g_pts, _ = calibrate_and_build_power_series(gap_sps, _align(), manual_idle_w=0.0)
    est = integrate_energy(g_pts, 2000.0, 6000.0, power_valid=True, has_baseline=True)
    assert est.power_valid is False
    assert est.total_j is None

    # 4. One low outlier (0.4W) + eleven 4W samples MUST NOT produce tail_quiescent=4W!
    flat_sps = [
        HwSample(t_up_ms=0.0, current_raw=100000.0, current_unit_hint="uA", voltage_mv=4000.0, battery_status=3)
    ] + [
        HwSample(t_up_ms=float((i + 1) * 500), current_raw=1000000.0, current_unit_hint="uA", voltage_mv=4000.0, battery_status=3)
        for i in range(11)
    ]
    _, flat_cal = calibrate_and_build_power_series(flat_sps, _align())
    assert flat_cal.baseline_source == "none"

    # 5. Observable rules require real prerequisites.
    obs_bat_only = compute_observable_rules(
        events=[_ev("hw_sample", 1000.0, bat_c=30.0)],
        samples=[], power_points=[], alerts=[], alignment=_align(),
    )
    assert "THERMAL_POLICY_MISMATCH" not in obs_bat_only
    obs_gpu_only = compute_observable_rules(
        events=[_ev("gpu_blk", 1000.0, run_ms=20.0)],
        samples=[], power_points=[], alerts=[], alignment=_align(),
    )
    assert "HETERO_CONTENTION" not in obs_gpu_only
