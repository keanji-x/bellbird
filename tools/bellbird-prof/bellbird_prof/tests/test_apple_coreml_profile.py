"""Unit and end-to-end tests for Apple Silicon / CoreML telemetry in `bellbird-prof`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bellbird_prof.cli import analyze_run
from bellbird_prof.clock_align import ClockAlignment
from bellbird_prof.parser import HwSample, parse_input, sanitize_event_fields
from bellbird_prof.perfetto import build_perfetto_trace
from bellbird_prof.power import calibrate_and_build_power_series, integrate_energy


def _write_apple_diag_v2(path: Path, *, charging: int = 1) -> None:
    path.write_text(
        f"""## Bellbird diagnostics v2
```text
soc=M3Pro soc_vendor=apple soc_match=self_probe
model_family=ace active_backend=coreml active_accel=ane active_vendor=apple fully_delegated=true
thermal=FAIR
[SELF_CHECK]
protocol=1 outcome=ok verdict=OK
first_pcm_ms=610
underruns=0
[PERF_TRACE]
ev=hw_sample t_ms=100 therm_os=0 mem_mb=420.0 soc_w=4.00 chg={charging}
ev=hw_sample t_ms=200 therm_os=0 mem_mb=430.0 soc_w=4.00 chg={charging}
ev=hw_sample t_ms=300 therm_os=0 mem_mb=440.0 soc_w=4.00 chg={charging}
ev=coreml_open t_ms=1000 sg=dit0 target=coreml:ane cu=ane fn=verify_8 open_ms=52.30
ev=coreml_open t_ms=1050 sg=vocoder_256 target=coreml:ane cu=ane fn=main open_ms=31.10
ev=seg_start t_ms=1000 seg=1 bg=0 thermal=0 lm_perf=0 dit_perf=0 dec_perf=0 dec_backend=sync_ext frames=704
ev=hw_sample t_ms=1500 therm_os=1 mem_mb=629.5 soc_w=19.98 chg={charging}
ev=coreml_stat t_ms=2000 sg=dit0 role=pri cu=ane calls=64 setup_ms=12.40 run_ms=800.00 copy_ms=18.60
ev=coreml_stat t_ms=2500 sg=dit0 role=pri cu=ane calls=16 setup_ms=3.10 run_ms=200.00 copy_ms=4.40
ev=coreml_stat t_ms=2800 sg=vocoder_256 role=voc cu=ane calls=3 setup_ms=1.50 run_ms=450.00 copy_ms=9.00
ev=hw_sample t_ms=3000 therm_os=1 mem_mb=590.0 soc_w=14.00 chg={charging}
ev=seg_end t_ms=3000 seg=1 wall_ms=2000.0 prefill_ms=120.0 lm_ms=500.0 dit_ms=900.0 dec_ms=450.0 pcm_samples=960000
ev=accel_err t_ms=3010 target=coreml:ane sg=dit0 fault=1
ev=pcm_anomaly t_ms=3020 model=ace reason=none fault=5
```""",
        encoding="utf-8",
    )


def test_parse_apple_events_and_reject_pii(tmp_path: Path) -> None:
    inp = tmp_path / "apple_diag.txt"
    _write_apple_diag_v2(inp)
    run = parse_input(str(inp))

    assert run.input_mode == "diagnostics_v2"
    ev_names = [e.ev for e in run.events]
    assert "coreml_open" in ev_names
    assert "coreml_stat" in ev_names
    assert "accel_err" in ev_names
    assert "pcm_anomaly" in ev_names

    seg = next(e for e in run.events if e.ev == "seg_start")
    assert seg.fields["dec_backend"] == "sync_ext"

    cm_open = next(e for e in run.events if e.ev == "coreml_open")
    assert cm_open.fields["cu"] == "ane"
    assert cm_open.fields["fn"] == "verify_8"

    hw_peak = next(s for s in run.samples if s.mem_mb == 629.5)
    assert hw_peak.soc_w == 19.98
    assert hw_peak.therm_os == 1

    # PII/path and invalid enum/numeric values must be stripped by closed-set allowlist.
    clean, _ = sanitize_event_fields(
        "coreml_open",
        {
            "sg": "foo.txt",
            "fn": "/Users/alice/secret",
            "cu": "metal_unknown",
            "mem_mb": "nan",
            "soc_w": "inf",
        },
    )
    assert "sg" not in clean
    assert "fn" not in clean
    assert "cu" not in clean
    assert "mem_mb" not in clean
    assert "soc_w" not in clean


def test_direct_soc_w_calibration_ignores_ac_charging_and_integrates_energy() -> None:
    al = ClockAlignment(mode="boottime_native", offset_ms=0.0, origin_ms=0.0, confidence="high")
    samples = [
        # Pre-play idle baseline (3 samples before t=1000-500=500ms) while plugged into AC.
        HwSample(t_up_ms=100.0, charging=True, soc_w=4.0, mem_mb=400.0),
        HwSample(t_up_ms=200.0, charging=True, soc_w=4.0, mem_mb=410.0),
        HwSample(t_up_ms=300.0, charging=True, soc_w=4.0, mem_mb=420.0),
        # Active window [1000, 3000]: 14 W constant for 2 s => total 28 J, net 20 J.
        HwSample(t_up_ms=1000.0, charging=True, soc_w=14.0, mem_mb=629.5),
        HwSample(t_up_ms=2000.0, charging=None, soc_w=14.0, mem_mb=610.0),
        HwSample(t_up_ms=3000.0, charging=True, soc_w=14.0, mem_mb=590.0),
        # Negative values must be ignored.
        HwSample(t_up_ms=3500.0, charging=True, soc_w=-5.0, mem_mb=-10.0),
    ]
    pts, cal = calibrate_and_build_power_series(
        samples, al, first_active_aligned_ms=1000.0
    )
    assert cal.power_valid is True
    assert cal.unit == "W"
    assert cal.polarity == 1
    assert cal.voltage_assumed is False
    assert cal.baseline_source == "pre_play"
    assert cal.idle_w == 4.0

    en = integrate_energy(pts, 1000.0, 3000.0, power_valid=cal.power_valid, has_baseline=True)
    assert en.power_valid is True
    assert abs((en.total_j or 0.0) - 28.0) < 0.05
    assert abs((en.net_j or 0.0) - 20.0) < 0.05
    assert en.mem_mb_peak == 629.5
    assert en.to_dict()["mem_mb_peak"] == 629.5

    # Manual idle baseline also works without pre-play samples.
    pts_m, cal_m = calibrate_and_build_power_series(
        samples[3:6], al, manual_idle_w=2.0
    )
    assert cal_m.baseline_source == "manual"
    en_m = integrate_energy(pts_m, 1000.0, 3000.0, power_valid=cal_m.power_valid, has_baseline=True)
    assert abs((en_m.net_j or 0.0) - 24.0) < 0.05


def test_end_to_end_apple_analyze_outputs_and_android_isolation(tmp_path: Path) -> None:
    apple_in = tmp_path / "m3pro.txt"
    apple_out = tmp_path / "out_m3pro"
    _write_apple_diag_v2(apple_in, charging=1)

    summary = analyze_run(str(apple_in), out_dir=str(apple_out), write_outputs=True)
    assert summary["power_calibration"]["unit"] == "W"
    assert summary["power_calibration"]["power_valid"] is True
    assert summary["kpis"]["mem_mb_peak"] == 629.5
    assert summary["kpis"]["audio_ms"] == 10000.0
    assert summary["kpis"]["rtf"] == 0.2

    cm = summary["coreml_subgraphs"]
    assert len(cm) == 2
    dit = next(r for r in cm if r["sg"] == "dit0" and r["role"] == "pri")
    assert dit["calls"] == 80
    assert dit["run_ms"] == 1000.0
    assert dit["setup_ms"] == 15.5
    assert dit["copy_ms"] == 23.0
    assert dit["avg_ms_per_call"] == 12.5
    assert dit["cu"] == "ane"
    assert dit["fn"] == "verify_8"
    assert dit["open_ms"] == 52.3

    voc = next(r for r in cm if r["sg"] == "vocoder_256" and r["role"] == "voc")
    assert voc["calls"] == 3
    assert voc["run_ms"] == 450.0

    # Apple trace must NOT trip SILENT_CPU_FALLBACK.
    assert not any(f["id"] == "SILENT_CPU_FALLBACK" for f in summary["findings"])

    md = (apple_out / "profile_report.md").read_text(encoding="utf-8")
    assert "## CoreML ANE Subgraphs" in md
    assert "Peak Footprint (MiB)" in md
    assert "629.5 MiB" in md

    trace = json.loads((apple_out / "trace.json").read_text(encoding="utf-8"))
    evs = trace["traceEvents"]
    proc_names = {e["args"]["name"] for e in evs if e.get("ph") == "M" and e.get("name") == "process_name"}
    assert "L1: CoreML ANE Subgraphs" in proc_names
    counters = {e["name"] for e in evs if e.get("ph") == "C"}
    assert "phys_footprint_mb" in counters
    assert "Power_W" in counters

    # Verify CoreML stat span clamping on trace.json.
    cm_spans = [e for e in evs if e.get("cat") == "coreml" and e.get("ph") == "X"]
    assert len(cm_spans) == 3

    # Android-only trace must NOT emit L1: CoreML ANE Subgraphs process metadata.
    al = ClockAlignment(mode="boottime_native", offset_ms=0.0, origin_ms=0.0, confidence="high")
    android_trace = build_perfetto_trace(
        events=[], power_points=[], power_valid=False, alignment=al, segments=[], device_meta={}
    )
    android_procs = {
        e["args"]["name"]
        for e in android_trace["traceEvents"]
        if e.get("ph") == "M" and e.get("name") == "process_name"
    }
    assert "L1: CoreML ANE Subgraphs" not in android_procs
    assert "L1: QNN Subgraphs" in android_procs


def test_strict_pii_filtering_for_model_exts_and_mac_variants() -> None:
    for bad_sg in [
        "foo.mlmodelc",
        "foo.mlpackage",
        "foo.onnx",
        "foo.qtts",
        "foo.so",
        "foo.bin",
        "foo.tflite",
        "foo.wav.bak",
        "aabb.ccdd.eeff",
        "foo_aa-bb-cc-dd-ee-ff",
        "foo_aa:bb:cc:dd:ee:ff",
        "foo_aa_bb_cc_dd_ee_ff",
        "deadbeef01234567",
        "foo_deadbeef01234567",
    ]:
        clean, _ = sanitize_event_fields("coreml_open", {"sg": bad_sg})
        assert "sg" not in clean, f"expected sg reject for {bad_sg!r}"

    for bad_lbl in [
        "aabb.ccdd.eeff",
        "aa-bb-cc-dd-ee-ff",
        "foo_aa-bb-cc-dd-ee-ff",
        "foo_aa:bb:cc:dd:ee:ff",
        "foo_aa_bb_cc_dd_ee_ff",
        "deadbeef01234567",
        "foo_deadbeef01234567",
    ]:
        for key in ("fn", "stage", "name", "backend"):
            clean, _ = sanitize_event_fields("stage", {key: bad_lbl})
            assert key not in clean, f"expected {key} reject for {bad_lbl!r}"

    for bad_tgt in [
        "coreml:aa-bb-cc-dd-ee-ff",
        "coreml:aa:bb:cc:dd:ee:ff",
        "coreml:aa_bb_cc_dd_ee_ff",
        "coreml:aabb.ccdd.eeff",
        "coreml:deadbeef01234567",
        "foo_aa-bb-cc-dd-ee-ff:ane",
        "foo_aa_bb_cc_dd_ee_ff:ane",
        "deadbeef01234567:ane",
    ]:
        clean, _ = sanitize_event_fields("coreml_open", {"target": bad_tgt})
        assert "target" not in clean, f"expected target reject for {bad_tgt!r}"

    # Pure decimal timestamps must remain accepted.
    clean_ts, _ = sanitize_event_fields("stage", {"t_ms": "1700000000000"})
    assert clean_ts["t_ms"] == 1700000000000.0


def test_late_drop_coreml_stat_does_not_distort_energy_window_or_throttle(tmp_path: Path) -> None:
    from bellbird_prof.diagnostics import _rule_thermal_throttle_inflection
    from bellbird_prof.power import PowerPoint

    inp = tmp_path / "late_drop.txt"
    inp.write_text(
        """## Bellbird diagnostics v2
```text
soc=M3Pro soc_vendor=apple soc_match=self_probe
[PERF_TRACE]
ev=seg_start t_ms=1000 seg=1 bg=0 thermal=0 lm_perf=0 dit_perf=0 dec_perf=0 dec_backend=sync_ext frames=50
ev=hw_sample t_ms=1000 therm_os=0 soc_w=4.00
ev=hw_sample t_ms=2000 therm_os=0 soc_w=4.00
ev=hw_sample t_ms=3000 therm_os=0 soc_w=4.00
ev=seg_end t_ms=3000 seg=1 wall_ms=2000.0 pcm_samples=192000
ev=hw_sample t_ms=6000 therm_os=0 soc_w=4.00
ev=hw_sample t_ms=9000 therm_os=0 soc_w=4.00
ev=coreml_stat t_ms=9000 sg=dit0 role=pri cu=ane calls=5 setup_ms=1.0 run_ms=50.0 copy_ms=1.0
```""",
        encoding="utf-8",
    )
    summary = analyze_run(str(inp), write_outputs=False)
    assert abs((summary["kpis"]["total_j"] or 0.0) - 8.0) < 0.05

    # Thermal inflection check must also exclude post-seg_end samples even with late coreml_stat.
    run = parse_input(str(inp))
    al = ClockAlignment(mode="boottime_native", offset_ms=0.0, origin_ms=0.0, confidence="high")
    pts = [
        PowerPoint(
            aligned_t_ms=float(t),
            watts=4.0,
            delta_w=None,
            current_a=None,
            voltage_mv=0.0,
            bat_c=None,
            skin_c=None,
            therm_os=0,
            therm_hr=None,
            cpu_mhz={"policy0": 3000.0 if t <= 3000 else 1000.0},
            gpu_mhz=None,
            gpu_busy_pct=None,
            charging=False,
            direct_watt=True,
        )
        for t in range(1000, 9500, 500)
    ]
    assert _rule_thermal_throttle_inflection(pts, run.events, al) is None


def test_batch_of_late_coreml_stat_does_not_break_clock_alignment(tmp_path: Path) -> None:
    from bellbird_prof.clock_align import align_clocks
    from bellbird_prof.parser import PerfEvent

    late_stats = "\n".join(
        f"ev=coreml_stat t_ms=70000 sg=dit{i} role=pri cu=ane calls=5 setup_ms=1.0 run_ms=50.0 copy_ms=1.0"
        for i in range(10)
    )
    inp = tmp_path / "late_batch.txt"
    inp.write_text(
        f"""## Bellbird diagnostics v2
```text
soc=M3Pro soc_vendor=apple soc_match=self_probe
[PERF_TRACE]
ev=seg_start t_ms=1000 seg=1 bg=0 thermal=0 lm_perf=0 dit_perf=0 dec_perf=0 dec_backend=sync_ext frames=50
ev=hw_sample t_ms=1000 therm_os=0 soc_w=4.00
ev=hw_sample t_ms=2000 therm_os=0 soc_w=4.00
ev=hw_sample t_ms=3000 therm_os=0 soc_w=4.00
ev=seg_end t_ms=3000 seg=1 wall_ms=2000.0 pcm_samples=192000
ev=hw_sample t_ms=10000 therm_os=0 soc_w=4.00
{late_stats}
```""",
        encoding="utf-8",
    )
    summary = analyze_run(str(inp), write_outputs=False)
    assert summary["clock_alignment"]["precise_attribution"] is True
    assert summary["clock_alignment"]["mode"] == "boottime_native"
    assert summary["kpis"]["total_j"] == 8.0

    # Also verify Branch 2b directly with external sys_samples (no in-stream hw_sample events).
    ext_evs = [
        PerfEvent("seg_start", 1000.0, {}, {}),
        PerfEvent("seg_end", 3000.0, {}, {}),
        *[PerfEvent("coreml_stat", 70000.0, {}, {}) for _ in range(10)],
    ]
    ext_sps = [
        HwSample(t_up_ms=1000.0, soc_w=4.0),
        HwSample(t_up_ms=2000.0, soc_w=4.0),
        HwSample(t_up_ms=3000.0, soc_w=4.0),
    ]
    al = align_clocks(ext_evs, ext_sps)
    assert al.precise_attribution is True
    assert al.mode == "boottime_native"


def test_multifunction_coreml_open_aggregation_and_zero_call_stat_guard(tmp_path: Path) -> None:
    inp = tmp_path / "multifn.txt"
    inp.write_text(
        """## Bellbird diagnostics v2
```text
soc=M3Pro soc_vendor=apple soc_match=self_probe
[PERF_TRACE]
ev=coreml_open t_ms=100 sg=music0 target=coreml:ane cu=ane fn=decode_1 open_ms=12.50
ev=coreml_open t_ms=120 sg=music0 target=coreml:ane cu=ane fn=verify_8 open_ms=30.25
ev=coreml_open t_ms=140 sg=music0 target=coreml:ane cu=ane fn=decode_1 open_ms=1.25
ev=coreml_stat t_ms=200 sg=music0 role=pri cu=ane calls=0 setup_ms=99.0 run_ms=999.0 copy_ms=99.0
ev=coreml_stat t_ms=300 sg=music0 role=pri cu=ane calls=4 setup_ms=2.0 run_ms=40.0 copy_ms=4.0
```""",
        encoding="utf-8",
    )
    summary = analyze_run(str(inp), write_outputs=False)
    cm = summary["coreml_subgraphs"]
    assert len(cm) == 1
    row = cm[0]
    assert row["sg"] == "music0"
    assert row["fn"] == "decode_1,verify_8"
    assert abs(row["open_ms"] - 44.0) < 1e-6
    assert row["calls"] == 4
    assert row["run_ms"] == 40.0
    assert row["setup_ms"] == 2.0
    assert row["copy_ms"] == 4.0
    assert row["avg_ms_per_call"] == 10.0


def test_accel_err_and_pcm_anomaly_full_round_trip(tmp_path: Path) -> None:
    inp = tmp_path / "faults.txt"
    inp.write_text(
        """## Bellbird diagnostics v2
```text
soc=SM8750 soc_vendor=qualcomm
[PERF_TRACE]
ev=accel_err t_ms=100 op=run target=coreml:ane sg=dit0 kind=non_finite fault=5 rc=4 vendor=1007
ev=pcm_anomaly t_ms=110 model=ming reason=non_finite kind=non_finite fault=5
```""",
        encoding="utf-8",
    )
    run = parse_input(str(inp))
    assert len(run.events) == 2

    ae = next(e for e in run.events if e.ev == "accel_err")
    assert ae.fields["op"] == "run"
    assert ae.fields["target"] == "coreml:ane"
    assert ae.fields["sg"] == "dit0"
    assert ae.fields["kind"] == "non_finite"
    assert ae.fields["fault"] == 5
    assert ae.fields["rc"] == 4
    assert ae.fields["vendor"] == 1007

    pa = next(e for e in run.events if e.ev == "pcm_anomaly")
    assert pa.fields["model"] == "ming"
    assert pa.fields["reason"] == "non_finite"
    assert pa.fields["kind"] == "non_finite"
    assert pa.fields["fault"] == 5


def test_diagnostics_v2_metadata_and_verdict_scrub_hex_ids_and_underscore_mac(
    tmp_path: Path,
) -> None:
    inp = tmp_path / "pii_meta.txt"
    inp.write_text(
        """## Bellbird diagnostics v2
```text
soc=deadbeef01234567 soc_vendor=apple soc_match=self_probe
[SELF_CHECK]
protocol=1 outcome=ok verdict=foo_aa_bb_cc_dd_ee_ff
[PERF_TRACE]
ev=coreml_open t_ms=100 sg=dit0 target=coreml:ane cu=ane fn=main open_ms=12.0
```""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    analyze_run(str(inp), out_dir=str(out_dir), write_outputs=True)
    for fname in ("summary.json", "profile_report.md", "trace.json"):
        body = (out_dir / fname).read_text(encoding="utf-8")
        assert "deadbeef01234567" not in body, f"hex device ID leaked into {fname}"
        assert "aa_bb_cc_dd_ee_ff" not in body, f"underscore MAC leaked into {fname}"


def test_legacy_android_periodic_qnn_stat_180s_alignment_no_regression() -> None:
    from bellbird_prof.clock_align import align_clocks
    from bellbird_prof.parser import PerfEvent

    events = [PerfEvent("seg_start", 0.0, {}, {})] + [
        PerfEvent("qnn_stat", float(t * 1000), {}, {}) for t in range(1, 181)
    ]
    samples = [HwSample(t_up_ms=float(t * 1000), current_raw=-500_000.0) for t in range(0, 181)]
    al = align_clocks(events, samples)
    assert al.mode == "boottime_native"
    assert al.precise_attribution is True
