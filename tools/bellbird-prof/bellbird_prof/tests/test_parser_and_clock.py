"""Unit tests for universal parser (ADB / diagnostics v2 / CLI) and clock alignment."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bellbird_prof.cli import analyze_run
from bellbird_prof.clock_align import align_clocks, detect_discontinuities
from bellbird_prof.parser import (
    HwSample,
    PerfEvent,
    ThreadSample,
    parse_diagnostics_v2_text,
    parse_input,
    parse_sys_samples,
    sanitize_metadata,
)


def test_parse_sys_samples_xiaomi15_quirks_and_malformed_tokens() -> None:
    sample_text = """=== SAMPLE t_up_ms=341540490 ===
BATPROP Result: Parcel(\t 0x00000000: 00000000 00000000 00000001 001c6d58 '............Xm..' 0x00000010: 00000000 ffffffff                   '........        ')
  status: 3
  level: 34
  voltage: 3641
  temperature: 290
Thermal Status: 0
Cached temperatures:
\tTemperature{mValue=33.5, mType=2, mName=battery, mStatus=0}
\tTemperature{mValue=38.436, mType=3, mName=skin, mStatus=0}
Current temperatures:
\tTemperature{mValue=41.0, mType=8, mName=socd, mStatus=0}
\tTemperature{mValue=33.443, mType=3, mName=skin, mStatus=0}
\tTemperature{mValue=29.5, mType=2, mName=battery, mStatus=0}
\tCoolingDevice{mValue=0, mType=1, mName=battery}
CPUFREQ policy0=2400000
CPUFREQ policy6=1017600
GPU_KGSL_BUSY=42 %
GPU_KGSL_CLK=NaN
ADPF_HEADROOM=inf
APP_PID=22280
  PID   TID PSR %CPU COMM
22280 22292   7  0.0 [Signal Catcher]
22280 22351   7 20.6 [1.raster]
22280 22470   5  0.4 [bellbird-music]
"""
    samples = parse_sys_samples(sample_text)
    assert len(samples) == 1
    sp = samples[0]
    assert sp.t_up_ms == 341540490
    assert sp.current_raw == 1863000.0
    assert sp.current_unit_hint == "uA"
    assert sp.voltage_mv == 3641.0
    assert sp.battery_status == 3
    assert sp.charging is False
    assert sp.bat_c == 29.0
    assert abs((sp.skin_c or 0.0) - 33.443) < 1e-3
    assert sp.soc_c == 41.0
    assert sp.cpufreq_khz == {"policy0": 2400000, "policy6": 1017600}
    assert sp.gpu_busy_pct == 42.0
    # NaN / Inf tokens rejected cleanly without raising ValueError.
    assert sp.gpu_mhz is None
    assert sp.therm_hr is None
    assert sp.app_pid == 22280
    assert [t.comm for t in sp.threads] == ["Signal Catcher", "1.raster", "bellbird-music"]


def test_parse_sys_samples_mali_and_last_occurrence_fallback() -> None:
    text = """=== SAMPLE t_up_ms=100000 t_epoch_ms=1700000000000 ===
CURRENT_NOW=-650000
VOLTAGE_NOW=3900000
  status: 3
Thermal Status: 1
\tTemperature{mValue=44.0, mType=3, mName=skin, mStatus=0}
\tTemperature{mValue=36.5, mType=3, mName=skin, mStatus=0}
GPU_MALI_UTIL=68
GPU_MALI_FREQ=850000000
"""
    sp = parse_sys_samples(text)[0]
    assert sp.t_epoch_ms == 1700000000000
    assert sp.current_raw == -650000.0
    assert sp.current_unit_hint is None
    assert sp.voltage_mv == 3900.0
    assert sp.skin_c == 36.5
    assert sp.gpu_busy_pct == 68.0
    assert sp.gpu_mhz == 850.0


def test_parse_repo_diagnostics_v2_section_boundaries() -> None:
    fixture = REPO_ROOT / "app" / "android" / "app" / "src" / "test" / "resources" / "diagnostics-v2.md"
    assert fixture.is_file()
    summary = analyze_run(str(fixture), write_outputs=False)
    # Must NOT let [1] PREVIEW DONE first_pcm_ms=420 overwrite [SELF_CHECK] first_pcm_ms=310!
    assert summary["diagnostics_v2"]["first_pcm_ms"] == 310.0
    assert summary["kpis"]["ttfa_ms"] == 310.0
    assert summary["diagnostics_v2"]["total_ms"] == 1024.0
    assert summary["diagnostics_v2"]["audio_ms"] == 3200.0
    assert summary["diagnostics_v2"]["rtf"] == 0.32
    assert summary["kpis"]["rtf"] == 0.32


def test_parse_diagnostics_v2_with_perf_trace() -> None:
    text = """## Bellbird diagnostics v2
```text
soc=SM8950 soc_vendor=qualcomm soc_match=exact
model_family=voxcpm2 active_backend=qnn active_accel=htp active_vendor=qualcomm fully_delegated=true
adpf_headroom=0.92
battery_c=34.2 battery_ua=1400000 battery_mv=3850 battery_chg=false
thermal=NONE
[SELF_CHECK]
protocol=1 outcome=ok verdict=OK
first_pcm_ms=412
underruns=0
[1] PREVIEW DONE
first_pcm_ms=999
[PERF_TRACE]
ev=qnn_open t_ms=1000 sg=dit0 role=pri target=qnn:htp-v85 htp_shared=fallback rpc_lat_ok=0 share_ctx=0 vtcm_mb=4 open_ms=120
ev=hw_sample t_ms=1100 i_ua=1500000 v_mv=3850 bat_c=34.2 chg=0 therm_os=0 therm_hr=0.92
ev=qnn_stat t_ms=1500 sg=dit0 role=pri init_perf=1 perf=1 calls=10 ovr=0 run_ms=300.0 bnd_ms=12.0 secret_key=leak
ev=hw_sample t_ms=1600 i_ua=2000000 v_mv=3800 bat_c=34.4 chg=0 therm_os=0 therm_hr=0.93
ev=stage t_ms=1700 stage=locdit backend=npu calls=10 total_us=312000 max_us=35000
```"""
    run = parse_diagnostics_v2_text(text, label="xiaomi18.txt")
    assert run.input_mode == "diagnostics_v2"
    assert run.device_meta["soc"] == "SM8950"
    assert run.device_meta["adpf_headroom"] == 0.92
    assert run.diagnostics_v2["verdict"] == "OK"
    assert run.diagnostics_v2["first_pcm_ms"] == 412.0
    assert len(run.samples) == 2
    assert run.samples[0].current_raw == 1500000.0
    assert run.samples[0].current_unit_hint == "uA"
    assert run.samples[1].therm_hr == 0.93
    q_ev = next(ev for ev in run.events if ev.ev == "qnn_stat")
    assert "secret_key" not in q_ev.fields


def test_cli_log_timeless_stages_and_ming_kpis(tmp_path: Path) -> None:
    log_file = tmp_path / "cli.log"
    log_file.write_text(
        "\n".join(
            [
                "BellbirdPerf: stage=locdit backend=npu calls=4 total_us=80000 max_us=25000",
                "BellbirdPerf: ev=stage stage=ming_stream backend=npu ttfa_ms=245.5 wall_ms=1800.0 audio_ms=3600.0 rtf=0.500",
            ]
        ),
        encoding="utf-8",
    )
    summary = analyze_run(str(log_file), write_outputs=False)
    assert summary["input_mode"] == "cli_log"
    assert "locdit" in summary["stages"]
    assert summary["stages"]["locdit"]["wall_ms"] == 80.0
    assert summary["kpis"]["ttfa_ms"] == 245.5
    assert summary["kpis"]["rtf"] == 0.5


def test_parse_adb_dir_zero_pii_legacy_events_and_8003(tmp_path: Path) -> None:
    d = tmp_path / "run"
    d.mkdir()
    (d / "device_meta.json").write_text(
        json.dumps(
            {
                "soc": "SM8750",
                "ro.serialno": "SECRET123",
                "nested": [{"imei": "123", "note": "/home/alice/x 11:22:33:44:55:66"}],
                "arr": ["/Users/bob/file", {"mac_addr": "aa:bb:cc:dd:ee:ff", "ok": "v"}],
            }
        ),
        encoding="utf-8",
    )
    (d / "logcat.txt").write_text(
        "1798041725.214 22280 22524 I BellbirdPerf: ev=seg_start t_ms=248211620 seg=1 bg=0 thermal=0 lm_perf=0 dit_perf=2 dec_perf=0 dec_backend=npu frames=704\n"
        "1798041726.000 22280 22524 I BellbirdQnn: opened music0 on qnn-htp-v79 (batch=1, pf=on, aux=v8, htp_shared=ok, rpc_lat=100)\n"
        "1798041727.000 22280 22524 I BellbirdMusic: npu_early_release role=fg elapsed_ms=1234\n"
        "1798041728.000  9999  9999 W BellbirdQnn: QnnHtpShared memRegister domain 3 domain 11 failed: 8003 /home/secret\n",
        encoding="utf-8",
    )
    run = parse_input(str(d))
    assert run.input_mode == "adb_dir"
    assert "ro.serialno" not in run.device_meta
    assert "nested" not in run.device_meta
    assert "arr" not in run.device_meta
    assert run.device_meta["soc"] == "SM8750"
    assert any(ev.ev == "qnn_open" and ev.fields.get("htp_shared") == "ok" for ev in run.events)
    assert any(ev.ev == "npu_release" and ev.source == "legacy_npu_release" for ev in run.events)
    assert len(run.alerts) == 1
    assert run.alerts[0].kind == "shmem_8003"
    assert "/home/secret" not in run.alerts[0].message


def test_zero_pii_strict_allowlist_and_8003_roundtrip(tmp_path: Path) -> None:
    from bellbird_prof.parser import sanitize_logcat_line

    # Nested camelCase androidId & arbitrary keys dropped completely.
    clean_meta = sanitize_metadata(
        {
            "soc": "SM8950",
            "androidId": "secret123",
            "extra": {"androidId": "secret456"},
            "cpu_clusters": {"policy0": {"max": "2400000", "cpus": "0 1 2 3", "serial": "abc"}},
        }
    )
    assert clean_meta == {
        "soc": "SM8950",
        "cpu_clusters": {"policy0": {"max": "2400000", "cpus": "0,1,2,3"}},
    }

    # Embedded MAC in target=qnn:<MAC> must be rejected!
    log_p = tmp_path / "mac.log"
    log_p.write_text(
        "BellbirdPerf: ev=qnn_open t_ms=1000 sg=dit0 target=qnn:aa:bb:cc:dd:ee:ff htp_shared=ok\n",
        encoding="utf-8",
    )
    run_mac = parse_input(str(log_p))
    assert "target" not in run_mac.events[0].fields

    # Sanitizer -> parser round-trip preserves ALL 4 8003 codes!
    raw_lines = [
        "1798041037.661 8375 12467 W BellbirdQnn: QnnHtpShared memRegister failed: 8003 /home/bob/a",
        "1798041038.661 8375 12467 W BellbirdQnn: domain 3 and domain 11 mem map failed /home/bob/b",
        "1798041039.661 8375 12467 W BellbirdQnn: QNN_MEM_ERROR_MAPPING /home/bob/c",
        "1798041040.661 8375 12467 W BellbirdQnn: QNN error handle: 8003 /home/bob/d",
    ]
    sanitized = [sanitize_logcat_line(l) for l in raw_lines]
    assert all(s is not None and "/home/bob" not in s for s in sanitized)
    rt_log = tmp_path / "rt.log"
    rt_log.write_text("\n".join(s for s in sanitized if s) + "\n", encoding="utf-8")
    rt_run = parse_input(str(rt_log))
    codes = {a.code for a in rt_run.alerts if a.kind == "shmem_8003"}
    assert codes == {"QNN_HTP_SHARED_8003", "QNN_CROSS_DOMAIN_MAP", "QNN_MEM_ERROR_MAPPING", "QNN_8003"}


def test_clock_align_mtime_beats_60s_shortcut() -> None:
    # Events at 100..190s, samples at 130..220s (true +30s offset), mtime at final event.
    evs = [
        PerfEvent("seg_start", 100000.0, {}, {}, epoch_ms=1700000100000.0),
        PerfEvent("seg_end", 190000.0, {}, {}, epoch_ms=1700000190000.0),
    ]
    sps = [
        HwSample(t_up_ms=130000.0),
        HwSample(t_up_ms=220000.0),
    ]
    al = align_clocks(evs, sps, sys_samples_mtime_ms=1700000190000.0)
    assert al.mode == "file_mtime_anchor"
    assert abs(al.offset_ms - 30000.0) < 1.0
    assert al.precise_attribution is True

    # Without mtime or sample epoch, a 30s median gap on logcat-epoch events MUST NOT fake zero offset.
    al_ambig = align_clocks(evs, sps, sys_samples_mtime_ms=None)
    assert al_ambig.mode == "unaligned_mixed_clock"
    assert al_ambig.precise_attribution is False


def test_clock_align_30s_epoch_mtime_and_unaligned_degradation() -> None:
    # 1. Sample t_epoch_ms anchor within 1 s -> boottime_native (offset=0).
    evs0 = [PerfEvent("seg_start", 100000.0, {}, {}, epoch_ms=1700000100000.0)]
    sps0 = [HwSample(t_up_ms=100400.0, t_epoch_ms=1700000100400.0)]
    al0 = align_clocks(evs0, sps0)
    assert al0.mode == "boottime_native"
    assert al0.offset_ms == 0.0
    assert al0.precise_attribution is True

    # 2. 30 s offset with sample t_epoch_ms MUST be preserved as epoch_anchor (NEVER collapsed to 0!).
    evs30 = [PerfEvent("seg_start", 100000.0, {}, {}, epoch_ms=1700000100000.0)]
    sps30 = [HwSample(t_up_ms=130000.0, t_epoch_ms=1700000100000.0)]
    al30 = align_clocks(evs30, sps30)
    assert al30.mode == "epoch_anchor"
    assert abs(al30.offset_ms - 30000.0) < 1.0
    assert al30.precise_attribution is True

    # 3. Legacy mixed-clock with sys_samples_mtime_ms -> file_mtime_anchor.
    evs_mt = [
        PerfEvent("seg_start", 200000.0, {}, {}, epoch_ms=1700000200000.0),
        PerfEvent("seg_end", 210000.0, {}, {}, epoch_ms=1700000210000.0),
    ]
    sps_mt = [
        HwSample(t_up_ms=93200000.0),
        HwSample(t_up_ms=93215000.0),
    ]
    al_mt = align_clocks(evs_mt, sps_mt, sys_samples_mtime_ms=1700000215000.0)
    assert al_mt.mode == "file_mtime_anchor"
    assert abs(al_mt.offset_ms - 93000000.0) < 1.0
    assert al_mt.precise_attribution is True

    # 4. Legacy mixed-clock without t_epoch_ms or mtime -> honest unaligned_mixed_clock (no TID skew!).
    evs_tid = [
        PerfEvent("seg_start", 248211620.0, {}, {}, pid=22280, tid=22524),
        PerfEvent("play_state", 248310410.0, {}, {}, pid=22280, tid=24891),
    ]
    sps_tid = [
        HwSample(t_up_ms=341623690.0, threads=[ThreadSample(22280, 22524, 5, 1.0, "main")]),
        HwSample(
            t_up_ms=341624320.0,
            threads=[
                ThreadSample(22280, 22524, 5, 1.0, "main"),
                ThreadSample(22280, 24891, 5, 1.0, "BellbirdMusicPr"),
            ],
        ),
    ]
    al_un = align_clocks(evs_tid, sps_tid)
    assert al_un.mode == "unaligned_mixed_clock"
    assert al_un.precise_attribution is False
    assert al_un.confidence == "low"

    # 5. Discontinuity detection across sleep jump.
    disc = detect_discontinuities(
        [
            PerfEvent("thermal", 1000.0, {}, {}, epoch_ms=10000.0),
            PerfEvent("thermal", 2000.0, {}, {}, epoch_ms=41000.0),
        ]
    )
    assert len(disc) == 1
    assert disc[0]["sleep_gap_ms"] == 30000.0
