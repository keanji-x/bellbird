"""End-to-end tests for Perfetto JSON, stereo RTF, trace_truncated, and A/B compare."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bellbird_prof.cli import analyze_run, main
from bellbird_prof.clock_align import ClockAlignment
from bellbird_prof.compare import compare_summaries
from bellbird_prof.parser import PerfEvent
from bellbird_prof.perfetto import build_perfetto_trace


def _write_diag_v2(path: Path, *, soc: str, dit_ms: float, i_ua: int, rpc_ok: int) -> None:
    path.write_text(
        f"""## Bellbird diagnostics v2
```text
soc={soc} soc_vendor=qualcomm soc_match=exact
model_family=ace active_backend=qnn active_accel=htp active_vendor=qualcomm fully_delegated=true
thermal=NONE
[SELF_CHECK]
protocol=1 outcome=ok verdict=OK
first_pcm_ms=350
underruns=0
[PERF_TRACE]
ev=qnn_open t_ms=1000 sg=dit0 role=pri target=qnn:htp-v79 htp_shared=ok rpc_lat_ok={rpc_ok} share_ctx=1 vtcm_mb=8 open_ms=80
ev=hw_sample t_ms=100 i_ua=200000 v_mv=3850 bat_c=30.0 chg=0 therm_os=0 therm_hr=0.20
ev=hw_sample t_ms=200 i_ua=200000 v_mv=3850 bat_c=30.0 chg=0 therm_os=0 therm_hr=0.20
ev=hw_sample t_ms=300 i_ua=200000 v_mv=3850 bat_c=30.0 chg=0 therm_os=0 therm_hr=0.20
ev=seg_start t_ms=1000 seg=1 bg=0 thermal=0 lm_perf=0 dit_perf=2 dec_perf=0 dec_backend=npu frames=704
ev=hw_sample t_ms=1200 i_ua={i_ua} v_mv=3850 bat_c=31.0 chg=0 therm_os=0 therm_hr=0.40
ev=dit_win t_ms=2500 seg=1 win=0 wall_ms={dit_ms} cond_ms=10 dit0_ms={dit_ms * 0.3:.1f} dit1_ms={dit_ms * 0.3:.1f} dit2_ms={dit_ms * 0.4:.1f} tail_ms=10 cpu_ms=5 shards=24
ev=qnn_stat t_ms=2600 sg=dit0 role=pri init_perf=1 perf=1 calls=10 ovr=0 run_ms={dit_ms} bnd_ms=10.0
ev=vk_blk t_ms=2900 blk=0 wall_ms=42.5 lat_ms=1.2 rec_ms=0.8 gpu_wait_ms=35.0 memcpy_ms=2.1 out7_ms=4.0
ev=hw_sample t_ms=3000 i_ua={i_ua + 200000} v_mv=3820 bat_c=31.5 chg=0 therm_os=0 therm_hr=0.42
ev=seg_end t_ms=3200 seg=1 wall_ms=2200.0 prefill_ms=200.0 lm_ms=800.0 dit_ms={dit_ms} dec_ms=400.0 pcm_samples=960000
```""",
        encoding="utf-8",
    )


def test_analyze_outputs_perfetto_and_offline_html(tmp_path: Path) -> None:
    inp = tmp_path / "xiaomi15.txt"
    out = tmp_path / "out_x15"
    _write_diag_v2(inp, soc="SM8750", dit_ms=1000.0, i_ua=1500000, rpc_ok=1)

    summary = analyze_run(str(inp), out_dir=str(out), write_outputs=True)
    assert summary["input_mode"] == "diagnostics_v2"
    # ACE 48 kHz 2-ch stereo: 960,000 samples == 10,000 ms audio -> RTF = 2200 / 10000 = 0.220.
    assert summary["kpis"]["audio_ms"] == 10000.0
    assert summary["kpis"]["rtf"] == 0.22

    for name in ("profile_report.md", "trace.json", "summary.json"):
        p = out / name
        assert p.is_file() and p.stat().st_size > 0
    assert not (out / "report.html").exists()

    trace = json.loads((out / "trace.json").read_text(encoding="utf-8"))
    assert trace["displayTimeUnit"] == "ms"
    evs = trace["traceEvents"]
    proc_names = {e["args"]["name"] for e in evs if e.get("ph") == "M" and e.get("name") == "process_name"}
    assert {
        "L3: Android Playback",
        "L2: Pipeline",
        "L1: QNN Subgraphs",
        "L1: Vulkan Layers",
        "L0: Hardware Telemetry",
    }.issubset(proc_names)
    counter_names = {e["name"] for e in evs if e.get("ph") == "C"}
    assert {"Power_W", "Delta_W", "Battery_C", "ADPF_Headroom"}.issubset(counter_names)


def test_parse_trace_truncated_marker(tmp_path: Path) -> None:
    p = tmp_path / "trunc.txt"
    p.write_text(
        "## Bellbird diagnostics v2\n```text\nsoc=SM8750\n[PERF_TRACE]\n"
        "ev=qnn_open t_ms=10 sg=dit0 target=qnn:v79 open_ms=42.5\n"
        "ev=trace_truncated dropped=17\n"
        "ev=seg_end t_ms=2000 seg=1 wall_ms=1000 pcm_samples=96000\n```\n",
        encoding="utf-8",
    )
    summary = analyze_run(str(p), write_outputs=False)
    assert summary["trace_truncated_dropped"] == 17


def test_perfetto_span_clamping_periodic_qnn_and_allowlist() -> None:
    al = ClockAlignment(mode="boottime_native", offset_ms=0.0, origin_ms=0.0, confidence="high")
    evs = [
        # Span starting before origin (50 - 200 = -150) must clamp ts=0 and dur=50 ms (NOT 200 ms!).
        PerfEvent("dit_win", 50.0, {"ev": "dit_win", "t_ms": 50.0, "wall_ms": 200.0, "secret": "/home/bob"}, {}),
        # Periodic qnn_stat bounded to elapsed time since previous stat (1000..1100 = 100 ms < 500 ms).
        PerfEvent("qnn_stat", 1000.0, {"ev": "qnn_stat", "t_ms": 1000.0, "sg": "s0", "role": "pri", "calls": 5, "run_ms": 80.0, "bnd_ms": 5.0}, {}),
        PerfEvent("qnn_stat", 1100.0, {"ev": "qnn_stat", "t_ms": 1100.0, "sg": "s0", "role": "pri", "calls": 5, "run_ms": 400.0, "bnd_ms": 100.0}, {}),
        # calls=0 -> instant marker.
        PerfEvent("qnn_stat", 1200.0, {"ev": "qnn_stat", "t_ms": 1200.0, "sg": "s0", "role": "pri", "calls": 0, "run_ms": 0.0, "bnd_ms": 0.0}, {}),
    ]
    trace = build_perfetto_trace(events=evs, power_points=[], power_valid=False, alignment=al, segments=[], device_meta={})
    dit = next(e for e in trace["traceEvents"] if e.get("cat") == "pipeline" and e.get("ph") == "X")
    assert dit["ts"] == 0.0
    assert dit["dur"] == 50000.0
    assert "secret" not in dit["args"]

    q_evs = [e for e in trace["traceEvents"] if e.get("cat") == "qnn"]
    assert q_evs[1]["ph"] == "X" and q_evs[1]["dur"] == 100000.0
    assert q_evs[1]["args"]["aggregate"] == 1
    assert q_evs[2]["ph"] == "i"


def test_compare_cross_device_role_split_and_unobserved(tmp_path: Path) -> None:
    base_txt = tmp_path / "x15.txt"
    cand_txt = tmp_path / "x18.txt"
    out_base = tmp_path / "base_out"
    cmp_out = tmp_path / "cmp_out"

    _write_diag_v2(base_txt, soc="SM8750", dit_ms=1000.0, i_ua=1500000, rpc_ok=1)
    _write_diag_v2(cand_txt, soc="SM8950", dit_ms=1400.0, i_ua=1900000, rpc_ok=0)

    assert main(["analyze", str(base_txt), "--out", str(out_base)]) == 0
    assert main(["compare", str(out_base / "summary.json"), str(cand_txt), "--out", str(cmp_out)]) == 0

    diff = json.loads((cmp_out / "compare_summary.json").read_text(encoding="utf-8"))
    assert diff["base_soc"] == "SM8750"
    assert diff["cand_soc"] == "SM8950"
    assert "QNN_FEATURE_DEGRADED" in diff["findings"]["new"]
    dit_row = next(r for r in diff["qnn_subgraphs"] if r["sg"] == "dit0" and r["role"] == "pri")
    assert dit_row["regression"] is True
    assert abs(dit_row["pct_avg"] - 40.0) < 0.5
    assert "REGRESSION" in (cmp_out / "compare_report.md").read_text(encoding="utf-8")

    # Unobserved rule in candidate MUST be classified as `unobserved`, NOT `fixed`.
    b_sum = {
        "input_label": "b", "device_meta": {}, "kpis": {}, "stages": {}, "qnn_subgraphs": [],
        "findings": [{"id": "UI_RASTER_BIG_CORE_HOG"}, {"id": "QNN_FEATURE_DEGRADED"}],
    }
    c_sum = {
        "input_label": "c", "device_meta": {}, "kpis": {}, "stages": {}, "qnn_subgraphs": [],
        "findings": [], "observable_rules": ["QNN_FEATURE_DEGRADED"],
    }
    d2 = compare_summaries(b_sum, c_sum)
    assert d2["findings"]["fixed"] == ["QNN_FEATURE_DEGRADED"]
    assert d2["findings"]["unobserved"] == ["UI_RASTER_BIG_CORE_HOG"]

    # Missing observable_rules in candidate MUST be treated conservatively as unobserved (not fixed).
    c_no_obs = {
        "input_label": "c2", "device_meta": {}, "kpis": {}, "stages": {}, "qnn_subgraphs": [],
        "findings": [],
    }
    d3 = compare_summaries(b_sum, c_no_obs)
    assert d3["findings"]["fixed"] == []
    assert set(d3["findings"]["unobserved"]) == {"UI_RASTER_BIG_CORE_HOG", "QNN_FEATURE_DEGRADED"}


def test_overflow_floats_rejected_without_json_error(tmp_path: Path) -> None:
    log = tmp_path / "overflow.log"
    log.write_text(
        "BellbirdPerf: ev=qnn_stat t_ms=1000 sg=s0 role=pri calls=1 ovr=0 run_ms=1 bnd_ms=1e308\n"
        "BellbirdPerf: ev=dit_win t_ms=1e306 seg=1 win=0 wall_ms=10\n",
        encoding="utf-8",
    )
    out = tmp_path / "out_ovf"
    assert main(["analyze", str(log), "--out", str(out)]) == 0
    json.loads((out / "summary.json").read_text(encoding="utf-8"))
    json.loads((out / "trace.json").read_text(encoding="utf-8"))


def test_ace_ttfa_uses_audible_start_and_preserves_first_chunk(tmp_path: Path) -> None:
    log = tmp_path / "ace_ttfa.log"
    log.write_text(
        "BellbirdPerf: ev=warmup_done t_ms=3701876 wall_ms=12386 reused=0 outcome=ok\n"
        "BellbirdPerf: ev=seg_start t_ms=3701881 seg=1 bg=0 thermal=0 lm_perf=0 dit_perf=2 dec_perf=2 dec_backend=npu frames=736\n"
        "BellbirdPerf: ev=play_state t_ms=3710036 state=first_chunk role=fg gap_ms=-1 buf_ms=200\n"
        "BellbirdPerf: ev=play_state t_ms=3730906 state=gate_open role=fg gap_ms=-1 buf_ms=23387\n"
        "BellbirdPerf: ev=play_state t_ms=3731014 state=start role=fg gap_ms=-1 buf_ms=23607\n"
        "BellbirdPerf: ev=seg_end t_ms=3732800 seg=1 wall_ms=30919 prefill_ms=100 lm_ms=5000 dit_ms=15000 dec_ms=10000 pcm_samples=2826240\n",
        encoding="utf-8",
    )
    out = tmp_path / "out_ttfa"
    summary = analyze_run(str(log), out_dir=str(out), write_outputs=True)
    assert summary["kpis"]["ttfa_ms"] == 29133.0
    assert summary["kpis"]["first_chunk_ms"] == 8155.0
    md = (out / "profile_report.md").read_text(encoding="utf-8")
    assert "| TTFA | 29133.0 ms |" in md
    assert "| First Chunk | 8155.0 ms |" in md

    # Fallback when `start` is absent: gate_open -> first_chunk.
    log_gate = tmp_path / "ace_gate.log"
    log_gate.write_text(
        "BellbirdPerf: ev=seg_start t_ms=1000 seg=1 bg=0 frames=736\n"
        "BellbirdPerf: ev=play_state t_ms=2500 state=first_chunk role=fg\n"
        "BellbirdPerf: ev=play_state t_ms=5200 state=gate_open role=fg\n",
        encoding="utf-8",
    )
    sum_gate = analyze_run(str(log_gate), write_outputs=False)
    assert sum_gate["kpis"]["ttfa_ms"] == 4200.0
    assert sum_gate["kpis"]["first_chunk_ms"] == 1500.0

    log_fc = tmp_path / "ace_fc.log"
    log_fc.write_text(
        "BellbirdPerf: ev=seg_start t_ms=1000 seg=1 bg=0 frames=736\n"
        "BellbirdPerf: ev=play_state t_ms=2500 state=first_chunk role=fg\n",
        encoding="utf-8",
    )
    sum_fc = analyze_run(str(log_fc), write_outputs=False)
    assert sum_fc["kpis"]["ttfa_ms"] == 1500.0
    assert sum_fc["kpis"]["first_chunk_ms"] == 1500.0
