"""Command-line interface and analysis pipeline for `bellbird-prof`."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import __version__
from .capture import resolve_default_out_dir, run_capture
from .clock_align import align_clocks
from .compare import compare_summaries, load_summary_input, render_compare_markdown
from .diagnostics import (
    compute_observable_rules,
    count_playback_gaps_and_underruns,
    evaluate_all_rules,
)
from .parser import ParsedRun, parse_input, parse_seg_id, safe_float, safe_int, sanitize_metadata
from .perfetto import build_perfetto_trace
from .power import EnergyStats, calibrate_and_build_power_series, integrate_energy


# ACE PCM is 48 kHz 2-channel stereo interleaved = 96,000 samples/sec (matches frames * 40 ms).
ACE_STEREO_SAMPLES_PER_MS = 96.0


def _build_segments_and_stages(
    events: Sequence[Any],
    alignment: Any,
    power_points: Sequence[Any],
    power_valid: bool,
    has_baseline: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    precise = bool(getattr(alignment, "precise_attribution", True))
    seg_starts: Dict[int, Any] = {}
    seg_ends: Dict[int, Any] = {}
    stage_totals: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"wall_ms": 0.0, "calls": 0.0, "total_j": 0.0, "total_j_ok": False, "net_j": 0.0, "net_j_ok": False}
    )

    def _add_stage_energy(
        name: str, t0_al: Optional[float], t1_al: Optional[float], wall_ms: float, calls: float = 1.0
    ) -> None:
        st = stage_totals[name]
        st["wall_ms"] += wall_ms
        st["calls"] += calls
        if precise and power_valid and t0_al is not None and t1_al is not None and t1_al > t0_al:
            en = integrate_energy(
                power_points, t0_al, t1_al, power_valid=True, has_baseline=has_baseline
            )
            if en.total_j is not None:
                st["total_j"] += en.total_j
                st["total_j_ok"] = True
            if en.net_j is not None:
                st["net_j"] += en.net_j
                st["net_j_ok"] = True

    for ev in events:
        f = ev.fields
        # Retain legacy timestamp-less CLI `BellbirdPerf: stage=...` lines in stage summary.
        if ev.t_ms is None:
            if ev.ev == "stage":
                name = str(f.get("stage", f.get("name", "stage")))
                total_us = safe_float(f.get("total_us"))
                dur_us = safe_float(f.get("dur_us"))
                w_ms = safe_float(f.get("wall_ms"))
                wall_ms = (
                    total_us / 1000.0
                    if (total_us is not None and total_us > 0)
                    else (
                        dur_us / 1000.0
                        if (dur_us is not None and dur_us > 0)
                        else (w_ms if (w_ms is not None and w_ms > 0) else 0.0)
                    )
                )
                calls = float(safe_int(f.get("calls")) or 1)
                if wall_ms > 0:
                    _add_stage_energy(name, None, None, wall_ms, calls=calls)
            continue

        t_al = float(alignment.event_to_aligned_ms(ev.t_ms))
        if ev.ev == "seg_start":
            sid = parse_seg_id(f.get("seg"))
            if sid is not None:
                seg_starts[sid] = ev
        elif ev.ev == "seg_end":
            sid = parse_seg_id(f.get("seg"))
            if sid is not None:
                seg_ends[sid] = ev
        elif ev.ev == "lm_prefill":
            w = safe_float(f.get("wall_ms"))
            if w is not None and w > 0:
                t0 = max(0.0, t_al - w)
                _add_stage_energy("prefill", t0, t_al, w)
        elif ev.ev == "lm_win":
            w = safe_float(f.get("wall_ms"))
            if w is not None and w > 0:
                t0 = max(0.0, t_al - w)
                _add_stage_energy("lm", t0, t_al, w)
        elif ev.ev == "dit_win":
            w = safe_float(f.get("wall_ms"))
            if w is not None and w > 0:
                t0 = max(0.0, t_al - w)
                _add_stage_energy("dit", t0, t_al, w)
        elif ev.ev == "npu_dec_push":
            w = safe_float(f.get("wall_ms"))
            if w is not None and w > 0:
                t0 = max(0.0, t_al - w)
                _add_stage_energy("dec", t0, t_al, w)
        elif ev.ev in ("gpu_blk", "vk_blk"):
            w = safe_float(f.get("wall_ms"))
            if w is None or w <= 0:
                rm = safe_float(f.get("run_ms"))
                if rm is not None:
                    w = rm
            if w is not None and w > 0:
                t0 = max(0.0, t_al - w)
                _add_stage_energy(ev.ev, t0, t_al, w)
        elif ev.ev == "stage":
            name = str(f.get("stage", f.get("name", "stage")))
            total_us = safe_float(f.get("total_us"))
            dur_us = safe_float(f.get("dur_us"))
            w_ms = safe_float(f.get("wall_ms"))
            wall_ms = 0.0
            if total_us is not None and total_us > 0:
                wall_ms = total_us / 1000.0
            elif dur_us is not None and dur_us > 0:
                wall_ms = dur_us / 1000.0
            elif w_ms is not None and w_ms > 0:
                wall_ms = w_ms
            calls = float(safe_int(f.get("calls")) or 1)
            if wall_ms > 0:
                t0 = max(0.0, t_al - wall_ms)
                _add_stage_energy(name, t0, t_al, wall_ms, calls=calls)
        elif ev.ev == "span":
            dur_us = safe_float(f.get("dur_us"))
            w_ms = safe_float(f.get("wall_ms"))
            wall_ms = (dur_us / 1000.0) if (dur_us is not None and dur_us > 0) else (w_ms or 0.0)
            if wall_ms > 0:
                name = str(f.get("name", f.get("stage", "span")))
                t0 = max(0.0, t_al - wall_ms)
                _add_stage_energy(name, t0, t_al, wall_ms)

    segments: List[Dict[str, Any]] = []
    all_sids = sorted(set(seg_starts) | set(seg_ends))
    for sid in all_sids:
        se = seg_starts.get(sid)
        ee = seg_ends.get(sid)
        sf = se.fields if se else {}
        ef = ee.fields if ee else {}
        t0 = float(alignment.event_to_aligned_ms(se.t_ms)) if se and se.t_ms is not None else None
        t1 = float(alignment.event_to_aligned_ms(ee.t_ms)) if ee and ee.t_ms is not None else None
        if t1 is None and t0 is not None:
            later = [
                float(alignment.event_to_aligned_ms(seg_starts[s].t_ms))
                for s in all_sids
                if s > sid and s in seg_starts and seg_starts[s].t_ms is not None
            ]
            t1 = later[0] if later else None
        ef_wall = safe_float(ef.get("wall_ms"))
        if t0 is None and t1 is not None and ef_wall is not None:
            t0 = max(0.0, t1 - ef_wall)

        if precise and t0 is not None and t1 is not None and t1 > t0:
            en = integrate_energy(
                power_points, t0, t1, power_valid=power_valid, has_baseline=has_baseline
            )
        else:
            en = EnergyStats(
                duration_s=max(0.0, (t1 - t0) / 1000.0) if (t0 is not None and t1 is not None) else 0.0,
                avg_w=None,
                peak_w=None,
                avg_net_w=None,
                total_j=None,
                net_j=None,
                sample_count=0,
                coverage=0.0,
                power_valid=False,
            )

        pcm = safe_int(ef.get("pcm_samples"))
        completed = bool(ee is not None and pcm is not None and pcm > 0 and ef_wall is not None and ef_wall > 0)
        segments.append(
            {
                "seg": sid,
                "completed": completed,
                "bg": sf.get("bg", 0),
                "thermal": sf.get("thermal", 0),
                "lm_perf": sf.get("lm_perf"),
                "dit_perf": sf.get("dit_perf"),
                "dec_perf": sf.get("dec_perf"),
                "dec_backend": sf.get("dec_backend", "-"),
                "frames": safe_int(sf.get("frames")),
                "wall_ms": round(ef_wall, 2) if ef_wall is not None else (
                    round(t1 - t0, 2) if (t0 is not None and t1 is not None and t1 > t0) else None
                ),
                "prefill_ms": round(v, 2) if (v := safe_float(ef.get("prefill_ms"))) is not None else None,
                "lm_ms": round(v, 2) if (v := safe_float(ef.get("lm_ms"))) is not None else None,
                "dit_ms": round(v, 2) if (v := safe_float(ef.get("dit_ms"))) is not None else None,
                "dec_ms": round(v, 2) if (v := safe_float(ef.get("dec_ms"))) is not None else None,
                "pcm_samples": pcm,
                "t_start_aligned_ms": round(t0, 1) if t0 is not None else None,
                "t_end_aligned_ms": round(t1, 1) if t1 is not None else None,
                "avg_w": round(en.avg_w, 2) if en.avg_w is not None else None,
                "avg_net_w": round(en.avg_net_w, 2) if en.avg_net_w is not None else None,
                "total_j": round(en.total_j, 2) if en.total_j is not None else None,
                "net_j": round(en.net_j, 2) if en.net_j is not None else None,
                "skin_c_max": round(en.skin_c_max, 1) if (precise and en.skin_c_max is not None) else None,
                "bat_c_max": round(en.bat_c_max, 1) if (precise and en.bat_c_max is not None) else None,
            }
        )

    stages_out = {
        name: {
            "wall_ms": round(st["wall_ms"], 2),
            "calls": int(round(st["calls"])),
            "total_j": round(st["total_j"], 2) if st["total_j_ok"] else None,
            "net_j": round(st["net_j"], 2) if st["net_j_ok"] else None,
        }
        for name, st in sorted(stage_totals.items())
    }
    return segments, stages_out


def _build_qnn_and_vulkan_tables(
    events: Sequence[Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Aggregate QNN subgraphs strictly by `(sg, role)` so `pri` and `aux` NEVER merge."""
    open_info: Dict[str, Dict[str, Any]] = {}
    qnn_agg: Dict[Tuple[str, str], Dict[str, Any]] = {}
    vk_rows: List[Dict[str, Any]] = []

    for ev in events:
        f = ev.fields
        if ev.ev == "qnn_open":
            sg = str(f.get("sg", "?"))
            info = open_info.setdefault(sg, {})
            for k in ("target", "vtcm_mb", "htp_shared", "rpc_lat_ok", "share_ctx", "open_ms"):
                if k in f:
                    info[k] = f[k]
        elif ev.ev == "qnn_stat":
            sg = str(f.get("sg", "?"))
            role = str(f.get("role", "-"))
            key = (sg, role)
            st = qnn_agg.setdefault(
                key,
                {
                    "sg": sg,
                    "role": role,
                    "init_perf": f.get("init_perf"),
                    "perf": f.get("perf"),
                    "calls": 0,
                    "ovr": 0,
                    "run_ms": 0.0,
                    "bnd_ms": 0.0,
                },
            )
            if f.get("perf") is not None:
                st["perf"] = f.get("perf")
            st["calls"] += safe_int(f.get("calls")) or 0
            st["ovr"] += safe_int(f.get("ovr")) or 0
            st["run_ms"] += safe_float(f.get("run_ms")) or 0.0
            st["bnd_ms"] += safe_float(f.get("bnd_ms")) or 0.0
        elif ev.ev == "vk_blk":
            vk_rows.append(
                {
                    "blk": f.get("blk", len(vk_rows)),
                    "wall_ms": round(safe_float(f.get("wall_ms")) or 0.0, 3),
                    "lat_ms": round(safe_float(f.get("lat_ms")) or 0.0, 3),
                    "rec_ms": round(safe_float(f.get("rec_ms")) or 0.0, 3),
                    "gpu_wait_ms": round(safe_float(f.get("gpu_wait_ms")) or 0.0, 3),
                    "memcpy_ms": round(safe_float(f.get("memcpy_ms")) or 0.0, 3),
                    "out7_ms": round(safe_float(f.get("out7_ms")) or 0.0, 3),
                }
            )

    qnn_table: List[Dict[str, Any]] = []
    seen_sgs = {sg for sg, _ in qnn_agg}
    all_keys = list(qnn_agg.keys()) + [(sg, "-") for sg in sorted(open_info) if sg not in seen_sgs]
    for sg, role in sorted(all_keys):
        st = qnn_agg.get(
            (sg, role),
            {
                "sg": sg,
                "role": role,
                "init_perf": None,
                "perf": None,
                "calls": 0,
                "ovr": 0,
                "run_ms": 0.0,
                "bnd_ms": 0.0,
            },
        )
        oi = open_info.get(sg, {})
        run_ms = st["run_ms"] if math.isfinite(st["run_ms"]) else 0.0
        bnd_ms = st["bnd_ms"] if math.isfinite(st["bnd_ms"]) else 0.0
        total = run_ms + bnd_ms
        bnd_pct = (
            (100.0 * bnd_ms / total)
            if (run_ms > 0 and total > 0 and math.isfinite(total))
            else 0.0
        )
        avg_ms = (run_ms / st["calls"]) if (st["calls"] > 0 and math.isfinite(run_ms)) else 0.0
        qnn_table.append(
            {
                "sg": sg,
                "role": role,
                "init_perf": st["init_perf"],
                "perf": st["perf"],
                "calls": st["calls"],
                "ovr": st["ovr"],
                "run_ms": round(run_ms, 2),
                "bnd_ms": round(bnd_ms, 2),
                "bnd_pct": round(bnd_pct, 2),
                "avg_ms_per_call": round(avg_ms, 3),
                "target": oi.get("target"),
                "vtcm_mb": oi.get("vtcm_mb"),
                "htp_shared": oi.get("htp_shared"),
                "rpc_lat_ok": oi.get("rpc_lat_ok"),
                "share_ctx": oi.get("share_ctx"),
                "open_ms": oi.get("open_ms"),
            }
        )
    qnn_table.sort(key=lambda r: (-float(r["run_ms"]), r["sg"], r["role"]))
    return qnn_table, vk_rows


def _build_coreml_table(events: Sequence[Any]) -> List[Dict[str, Any]]:
    """Aggregate CoreML ANE subgraphs strictly by `(sg, role)`."""
    open_info: Dict[str, Dict[str, Any]] = {}
    agg: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for ev in events:
        f = ev.fields
        if ev.ev == "coreml_open":
            sg = str(f.get("sg", "?"))
            info = open_info.setdefault(sg, {"fns": [], "open_ms": None})
            for k in ("target", "cu"):
                if k in f:
                    info[k] = f[k]
            fn = f.get("fn")
            if fn is not None:
                fn_s = str(fn)
                if fn_s and fn_s not in info["fns"]:
                    info["fns"].append(fn_s)
            open_ms = safe_float(f.get("open_ms"))
            if open_ms is not None and open_ms >= 0.0:
                info["open_ms"] = (info["open_ms"] or 0.0) + open_ms
        elif ev.ev == "coreml_stat":
            calls = safe_int(f.get("calls")) or 0
            if calls <= 0:
                continue
            sg = str(f.get("sg", "?"))
            role = str(f.get("role", "-"))
            key = (sg, role)
            st = agg.setdefault(
                key,
                {
                    "sg": sg,
                    "role": role,
                    "cu": f.get("cu"),
                    "calls": 0,
                    "run_ms": 0.0,
                    "setup_ms": 0.0,
                    "copy_ms": 0.0,
                },
            )
            if f.get("cu") is not None:
                st["cu"] = f.get("cu")
            st["calls"] += calls
            st["run_ms"] += safe_float(f.get("run_ms")) or 0.0
            st["setup_ms"] += safe_float(f.get("setup_ms")) or 0.0
            st["copy_ms"] += safe_float(f.get("copy_ms")) or 0.0

    table: List[Dict[str, Any]] = []
    seen_sgs = {sg for sg, _ in agg}
    all_keys = list(agg.keys()) + [(sg, "-") for sg in sorted(open_info) if sg not in seen_sgs]
    for sg, role in sorted(all_keys):
        st = agg.get(
            (sg, role),
            {
                "sg": sg,
                "role": role,
                "cu": None,
                "calls": 0,
                "run_ms": 0.0,
                "setup_ms": 0.0,
                "copy_ms": 0.0,
            },
        )
        oi = open_info.get(sg, {})
        fns = oi.get("fns") or []
        fn_str = ",".join(fns) if fns else None
        open_ms_val = oi.get("open_ms")
        run_ms = st["run_ms"] if math.isfinite(st["run_ms"]) else 0.0
        setup_ms = st["setup_ms"] if math.isfinite(st["setup_ms"]) else 0.0
        copy_ms = st["copy_ms"] if math.isfinite(st["copy_ms"]) else 0.0
        avg_ms = (run_ms / st["calls"]) if (st["calls"] > 0 and math.isfinite(run_ms)) else 0.0
        table.append(
            {
                "sg": sg,
                "role": role,
                "cu": st["cu"] or oi.get("cu"),
                "fn": fn_str,
                "calls": st["calls"],
                "run_ms": round(run_ms, 2),
                "setup_ms": round(setup_ms, 2),
                "copy_ms": round(copy_ms, 2),
                "avg_ms_per_call": round(avg_ms, 3),
                "open_ms": round(open_ms_val, 2) if open_ms_val is not None else None,
                "target": oi.get("target"),
            }
        )
    table.sort(key=lambda r: (-float(r["run_ms"]), r["sg"], r["role"]))
    return table


def _first_play_state_after(
    events: Sequence[Any], start_t_ms: float, state: str, seg_id: Optional[int] = 1
) -> Optional[Any]:
    """Find the first `play_state` matching `state` at/after `start_t_ms`, preferring foreground (`role=fg`)."""
    fallback: Optional[Any] = None
    for ev in events:
        if ev.ev != "play_state" or ev.t_ms is None or ev.t_ms < start_t_ms:
            continue
        if str(ev.fields.get("state", "")) != state:
            continue
        ev_seg = parse_seg_id(ev.fields.get("seg"))
        if seg_id is not None and ev_seg is not None and ev_seg != seg_id:
            continue
        role = str(ev.fields.get("role", ""))
        if role in ("fg", ""):
            return ev
        if fallback is None:
            fallback = ev
    return fallback


def _compute_kpis(
    run: ParsedRun,
    events: Sequence[Any],
    segments: Sequence[Dict[str, Any]],
    power_points: Sequence[Any],
    power_valid: bool,
    has_baseline: bool,
    alerts: Sequence[Any],
    workload_window: Optional[Tuple[float, float]],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    # Ming stream KPIs fallback.
    ming_ev = next(
        (ev for ev in events if ev.ev == "stage" and ev.fields.get("stage") == "ming_stream"),
        None,
    )
    ming_f = ming_ev.fields if ming_ev else {}
    dv2 = run.diagnostics_v2

    s1 = next(
        (ev for ev in events if ev.ev == "seg_start" and parse_seg_id(ev.fields.get("seg")) == 1 and ev.t_ms is not None),
        None,
    )
    first_chunk_ms: Optional[float] = None
    if s1 is not None:
        fc = _first_play_state_after(events, float(s1.t_ms), "first_chunk", seg_id=1)
        if fc is not None and fc.t_ms is not None and fc.t_ms >= s1.t_ms:
            first_chunk_ms = float(fc.t_ms - s1.t_ms)

    # TTFA priority: diagnostics_v2 [SELF_CHECK] -> tts_req -> ming_stream -> seg_1 audible start (fallback gate_open -> first_chunk).
    ttfa_ms: Optional[float] = safe_float(dv2.get("first_pcm_ms"))
    if ttfa_ms is None:
        for ev in events:
            if ev.ev == "tts_req":
                r1 = safe_float(ev.fields.get("read1_us"))
                if r1 is not None and r1 > 0:
                    ttfa_ms = r1 / 1000.0
                    break
    if ttfa_ms is None:
        ttfa_ms = safe_float(ming_f.get("ttfa_ms"))
    if ttfa_ms is None and s1 is not None:
        for st_name in ("start", "gate_open"):
            ps = _first_play_state_after(events, float(s1.t_ms), st_name, seg_id=1)
            if ps is not None and ps.t_ms is not None and ps.t_ms >= s1.t_ms:
                ttfa_ms = float(ps.t_ms - s1.t_ms)
                break
        if ttfa_ms is None:
            ttfa_ms = first_chunk_ms

    # Headline ACE RTF strictly over COMPLETED segments (pcm_samples > 0 and wall_ms > 0).
    # ACE pcm_samples is 48 kHz 2-channel stereo interleaved = 96.0 samples/ms.
    completed_segs = [s for s in segments if s.get("completed")]
    if completed_segs:
        total_wall_ms: Optional[float] = sum(float(s["wall_ms"]) for s in completed_segs if s.get("wall_ms") is not None)
        audio_ms: Optional[float] = 0.0
        for s in completed_segs:
            pcm = safe_float(s.get("pcm_samples"))
            frames = safe_float(s.get("frames"))
            if pcm is not None and pcm > 0:
                audio_ms += pcm / ACE_STEREO_SAMPLES_PER_MS
            elif frames is not None and frames > 0:
                audio_ms += frames * 40.0
        rtf: Optional[float] = (total_wall_ms / audio_ms) if (total_wall_ms and audio_ms and audio_ms > 0) else None
    else:
        total_wall_ms = safe_float(ming_f.get("wall_ms")) or safe_float(dv2.get("total_ms"))
        audio_ms = safe_float(ming_f.get("audio_ms")) or safe_float(dv2.get("audio_ms"))
        rtf = safe_float(ming_f.get("rtf")) or safe_float(dv2.get("rtf"))
        if total_wall_ms is None:
            seg_walls = [float(s["wall_ms"]) for s in segments if isinstance(s.get("wall_ms"), (int, float))]
            if seg_walls:
                total_wall_ms = sum(seg_walls)
            else:
                ev_ts = [float(ev.t_ms) for ev in events if ev.t_ms is not None and ev.ev != "hw_sample"]
                if len(ev_ts) >= 2:
                    total_wall_ms = max(ev_ts) - min(ev_ts)
        if rtf is None and total_wall_ms is not None and audio_ms is not None and audio_ms > 0:
            rtf = total_wall_ms / audio_ms
        if rtf is None:
            rtfs = [v for ev in events if (v := safe_float(ev.fields.get("rtf"))) is not None]
            if rtfs:
                rtf = statistics.median(rtfs)

    # Full-capture energy vs workload active-window energy (excludes idle baseline tail).
    full_capture_energy: Optional[Dict[str, Any]] = None
    if power_points and len(power_points) >= 2:
        full_en = integrate_energy(
            power_points,
            power_points[0].aligned_t_ms,
            power_points[-1].aligned_t_ms,
            power_valid=power_valid,
            has_baseline=has_baseline,
        )
        full_capture_energy = full_en.to_dict()
        if workload_window is not None and workload_window[1] > workload_window[0]:
            en = integrate_energy(
                power_points,
                workload_window[0],
                workload_window[1],
                power_valid=power_valid,
                has_baseline=has_baseline,
            )
        else:
            en = full_en
        avg_w = round(en.avg_w, 3) if en.avg_w is not None else None
        peak_w = round(en.peak_w, 3) if en.peak_w is not None else None
        avg_net_w = round(en.avg_net_w, 3) if en.avg_net_w is not None else None
        total_j = round(en.total_j, 2) if en.total_j is not None else None
        net_j = round(en.net_j, 2) if en.net_j is not None else None
        skin_c_max = round(en.skin_c_max, 1) if en.skin_c_max is not None else None
        bat_c_max = round(en.bat_c_max, 1) if en.bat_c_max is not None else None
    else:
        avg_w = peak_w = avg_net_w = total_j = net_j = None
        skin_vals = [p.skin_c for p in power_points if p.skin_c is not None and math.isfinite(p.skin_c)]
        bat_vals = [p.bat_c for p in power_points if p.bat_c is not None and math.isfinite(p.bat_c)]
        skin_c_max = round(max(skin_vals), 1) if skin_vals else None
        bat_c_max = round(max(bat_vals), 1) if bat_vals else None

    # Deduplicated gaps & separate underrun delta sum.
    gaps, underruns, _, _ = count_playback_gaps_and_underruns(events, alerts)
    dv2_ur = safe_int(dv2.get("underruns"))
    if dv2_ur is not None and dv2_ur > underruns:
        underruns = dv2_ur

    mem_vals = [
        p.mem_mb
        for p in power_points
        if getattr(p, "mem_mb", None) is not None and math.isfinite(p.mem_mb) and p.mem_mb >= 0.0
    ]
    mem_mb_peak = round(max(mem_vals), 1) if mem_vals else None

    kpis = {
        "ttfa_ms": round(ttfa_ms, 1) if ttfa_ms is not None else None,
        "first_chunk_ms": round(first_chunk_ms, 1) if first_chunk_ms is not None else None,
        "rtf": round(rtf, 3) if rtf is not None else None,
        "total_wall_ms": round(total_wall_ms, 1) if total_wall_ms is not None else None,
        "audio_ms": round(audio_ms, 1) if (audio_ms is not None and audio_ms > 0) else None,
        "completed_segments": len(completed_segs) if segments else None,
        "avg_w": avg_w,
        "peak_w": peak_w,
        "avg_net_w": avg_net_w,
        "total_j": total_j,
        "net_j": net_j,
        "skin_c_max": skin_c_max,
        "bat_c_max": bat_c_max,
        "mem_mb_peak": mem_mb_peak,
        "gaps": gaps,
        "underruns": underruns,
    }
    return kpis, full_capture_energy


def _render_markdown_report(summary: Dict[str, Any]) -> str:
    meta = summary["device_meta"]
    align = summary["clock_alignment"]
    pcal = summary["power_calibration"]
    kpis = summary["kpis"]
    findings = summary["findings"]
    segments = summary["segments"]
    qnn_table = summary["qnn_subgraphs"]
    coreml_table = summary.get("coreml_subgraphs") or []
    vk_table = summary["vulkan_layers"]

    def _f(v: Any, suffix: str = "", prec: int = 2) -> str:
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.{prec}f}{suffix}" if math.isfinite(v) else "-"
        return f"{v}{suffix}"

    lines = [
        f"# Bellbird Unified Profile Report — `{summary['input_label']}`",
        "",
        f"- **Input Mode**: `{summary['input_mode']}`",
        f"- **SoC / Device**: `{meta.get('soc', meta.get('model', 'unknown'))}`",
        f"- **Active PID**: `{summary['active_pid']}` | **Events**: `{summary['event_count']}` | **Hardware Samples**: `{summary['sample_count']}`",
        f"- **Clock Alignment**: `{align['mode']}` (offset `{align['offset_ms']:.0f} ms`, confidence `{align['confidence']}`, precise `{align.get('precise_attribution', True)}`, anchors `{align['anchor_count']}`)",
        f"- **Power Calibration**: valid=`{pcal['power_valid']}` unit=`{pcal['unit']}` polarity=`{pcal['polarity']:+d}` baseline=`{pcal['baseline_source']}` (`{pcal['idle_w']:.2f} W`, n={pcal['idle_n']})",
        "",
        "## 1. Headline KPIs",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| TTFA | {_f(kpis['ttfa_ms'], ' ms', 1)} |",
        *(
            [f"| First Chunk | {_f(kpis.get('first_chunk_ms'), ' ms', 1)} |"]
            if kpis.get("first_chunk_ms") is not None and kpis.get("first_chunk_ms") != kpis.get("ttfa_ms")
            else []
        ),
        f"| RTF | {_f(kpis['rtf'], '', 3)} |",
        f"| Total Wall | {_f(kpis['total_wall_ms'], ' ms', 1)} |",
        f"| Completed Audio | {_f(kpis.get('audio_ms'), ' ms', 1)} |",
        f"| Avg / Peak Power | {_f(kpis['avg_w'], ' W', 2)} / {_f(kpis['peak_w'], ' W', 2)} |",
        f"| Net ΔW | {_f(kpis['avg_net_w'], ' W', 2)} |",
        f"| Total / Net Energy | {_f(kpis['total_j'], ' J', 1)} / {_f(kpis['net_j'], ' J', 1)} |",
        f"| Peak Skin / Battery °C | {_f(kpis['skin_c_max'], ' °C', 1)} / {_f(kpis['bat_c_max'], ' °C', 1)} |",
        *(
            [f"| Peak Footprint (MiB) | {_f(kpis['mem_mb_peak'], ' MiB', 1)} |"]
            if kpis.get("mem_mb_peak") is not None
            else []
        ),
        f"| Gaps / Underruns | {kpis.get('gaps', 0)} / {kpis['underruns']} |",
        "",
        f"## 2. Automated Diagnostic Findings ({len(findings)})",
        "",
    ]
    if not findings:
        lines.append("No bottleneck rules triggered.")
    else:
        for f in findings:
            lines.append(f"- **[{f['severity']}] `{f['id']}`** — {f['summary']}")
            lines.append(f"  - Evidence: `{f['evidence']}`")
            lines.append(f"  - Action: {f['suggestion']}")

    if segments:
        lines.extend(
            [
                "",
                "## 3. Per-Segment Summary & Energy",
                "",
                "| seg | ok | bg | lm/dit/dec | backend | wall ms | prefill | LM | DiT | DEC | avg W | net dW | net J | skin C | bat C |",
                "| :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in segments:
            perf = f"{s['lm_perf']}/{s['dit_perf']}/{s['dec_perf']}"
            ok_s = "Y" if s.get("completed") else "N"
            lines.append(
                f"| {s['seg']} | {ok_s} | {s['bg']} | {perf} | {s['dec_backend']} | {_f(s['wall_ms'], '', 1)} | "
                f"{_f(s['prefill_ms'], '', 1)} | {_f(s['lm_ms'], '', 1)} | {_f(s['dit_ms'], '', 1)} | "
                f"{_f(s['dec_ms'], '', 1)} | {_f(s['avg_w'], '', 2)} | {_f(s['avg_net_w'], '', 2)} | "
                f"{_f(s['net_j'], '', 1)} | {_f(s['skin_c_max'], '', 1)} | {_f(s['bat_c_max'], '', 1)} |"
            )

    if qnn_table:
        lines.extend(
            [
                "",
                "## 4. QNN Subgraphs",
                "",
                "| Subgraph | Role | Perf | Calls | Ovr | Run ms | Bnd ms | Bnd % | Avg ms | VTCM | Shared |",
                "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
            ]
        )
        for r in qnn_table:
            lines.append(
                f"| `{r['sg']}` | {r['role']} | {r['init_perf']}→{r['perf']} | {r['calls']} | {r['ovr']} | "
                f"{r['run_ms']:.1f} | {r['bnd_ms']:.1f} | {r['bnd_pct']:.1f}% | {r['avg_ms_per_call']:.2f} | "
                f"{_f(r['vtcm_mb'])} | {_f(r['htp_shared'])} |"
            )

    if coreml_table:
        lines.extend(
            [
                "",
                "## CoreML ANE Subgraphs",
                "",
                "| Subgraph | Role | CU | Fn | Calls | Run ms | Setup ms | Copy ms | Avg ms | Open ms |",
                "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in coreml_table:
            lines.append(
                f"| `{r['sg']}` | {r['role']} | {_f(r['cu'])} | {_f(r['fn'])} | {r['calls']} | "
                f"{r['run_ms']:.2f} | {r['setup_ms']:.2f} | {r['copy_ms']:.2f} | "
                f"{r['avg_ms_per_call']:.3f} | {_f(r['open_ms'], '', 2)} |"
            )

    if vk_table:
        lines.extend(
            [
                "",
                "## 5. Vulkan Decoder Layers",
                "",
                "| Block | Wall ms | Lat ms | Rec ms | GPU Wait ms | Memcpy ms | Out7 ms |",
                "| :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in vk_table:
            lines.append(
                f"| {r['blk']} | {r['wall_ms']:.2f} | {r['lat_ms']:.2f} | {r['rec_ms']:.2f} | "
                f"{r['gpu_wait_ms']:.2f} | {r['memcpy_ms']:.2f} | {r['out7_ms']:.2f} |"
            )

    return "\n".join(lines) + "\n"


def analyze_run(
    path: str,
    *,
    out_dir: Optional[str] = None,
    requested_pid: Optional[int] = None,
    manual_idle_w: Optional[float] = None,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """Run full analysis pipeline on an ADB dir, diagnostics v2 file, or CLI log."""
    run = parse_input(path, requested_pid=requested_pid)

    if run.active_pid is not None and len(run.available_pids) > 1:
        events = [ev for ev in run.events if ev.pid is None or ev.pid == run.active_pid]
        alerts = [
            al
            for al in run.alerts
            if al.pid is None or al.pid == run.active_pid or al.kind == "shmem_8003"
        ]
    else:
        events = run.events
        alerts = run.alerts

    alignment = align_clocks(
        events,
        run.samples,
        aux_tid_times=run.aux_tid_times,
        sys_samples_mtime_ms=run.sys_samples_mtime_ms,
    )

    active_ts = [
        float(alignment.event_to_aligned_ms(ev.t_ms))
        for ev in events
        if ev.t_ms is not None
        and ev.ev in (
            "seg_start", "seg_end", "lm_prefill", "lm_win", "dit_win", "npu_dec_push",
            "tts_req", "stage", "span",
        )
    ]
    if not active_ts:
        active_ts = [
            float(alignment.event_to_aligned_ms(ev.t_ms))
            for ev in events
            if ev.t_ms is not None and ev.ev in ("coreml_open", "coreml_stat")
        ]
    first_active_ms = min(active_ts) if active_ts else None
    last_active_ms = max(active_ts) if active_ts else None
    workload_window = (
        (first_active_ms, last_active_ms)
        if (first_active_ms is not None and last_active_ms is not None and last_active_ms > first_active_ms and alignment.precise_attribution)
        else None
    )

    power_points, power_cal = calibrate_and_build_power_series(
        run.samples,
        alignment,
        first_active_aligned_ms=first_active_ms if alignment.precise_attribution else None,
        manual_idle_w=manual_idle_w,
    )
    has_baseline = power_cal.baseline_source != "none"

    segments, stages_out = _build_segments_and_stages(
        events, alignment, power_points, power_cal.power_valid, has_baseline
    )
    qnn_table, vk_table = _build_qnn_and_vulkan_tables(events)
    coreml_table = _build_coreml_table(events)
    kpis, full_capture_energy = _compute_kpis(
        run,
        events,
        segments,
        power_points,
        power_cal.power_valid,
        has_baseline,
        alerts,
        workload_window,
    )
    observable_rules = compute_observable_rules(
        events=events,
        samples=run.samples,
        power_points=power_points,
        alerts=alerts,
        alignment=alignment,
        input_mode=run.input_mode,
    )
    findings = evaluate_all_rules(
        events=events,
        samples=run.samples,
        power_points=power_points,
        power_cal=power_cal,
        alerts=alerts,
        device_meta=run.device_meta,
        alignment=alignment,
        active_pid=run.active_pid,
    )

    summary: Dict[str, Any] = {
        "schema_version": "2.1.0",
        "input_mode": run.input_mode,
        "input_label": run.input_label,
        "device_meta": sanitize_metadata(run.device_meta),
        "active_pid": run.active_pid,
        "available_pids": run.available_pids,
        "event_count": len(events),
        "sample_count": len(run.samples),
        "clock_alignment": alignment.to_dict(),
        "power_calibration": power_cal.to_dict(),
        "kpis": kpis,
        "observable_rules": observable_rules,
        "findings": [f.to_dict() for f in findings],
        "segments": segments,
        "stages": stages_out,
        "qnn_subgraphs": qnn_table,
        "coreml_subgraphs": coreml_table,
        "vulkan_layers": vk_table,
    }
    if full_capture_energy is not None:
        summary["full_capture_energy"] = full_capture_energy
    dropped_total = sum(
        (safe_int(ev.fields.get("dropped")) or 0) for ev in events if ev.ev == "trace_truncated"
    )
    summary["trace_truncated_dropped"] = dropped_total
    if run.diagnostics_v2:
        summary["diagnostics_v2"] = {
            "verdict": run.diagnostics_v2.get("verdict"),
            "first_pcm_ms": run.diagnostics_v2.get("first_pcm_ms"),
            "total_ms": run.diagnostics_v2.get("total_ms"),
            "audio_ms": run.diagnostics_v2.get("audio_ms"),
            "rtf": run.diagnostics_v2.get("rtf"),
            "underruns": run.diagnostics_v2.get("underruns"),
        }

    if write_outputs:
        target_dir = out_dir or resolve_default_out_dir("analyze")
        os.makedirs(target_dir, exist_ok=True)
        md_text = _render_markdown_report(summary)
        trace_obj = build_perfetto_trace(
            events=events,
            power_points=power_points,
            power_valid=power_cal.power_valid,
            alignment=alignment,
            segments=segments,
            device_meta=summary["device_meta"],
        )
        with open(os.path.join(target_dir, "profile_report.md"), "w", encoding="utf-8") as f:
            f.write(md_text)
        with open(os.path.join(target_dir, "trace.json"), "w", encoding="utf-8") as f:
            json.dump(trace_obj, f, separators=(",", ":"), allow_nan=False)
        with open(os.path.join(target_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        summary["out_dir"] = target_dir

    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bellbird-prof",
        description="Bellbird Unified Observability & Performance/Power Profiler (pure Python 3 stdlib).",
    )
    p.add_argument("--version", action="version", version=f"bellbird-prof {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capture", help="Live ADB hardware telemetry + BellbirdPerf logcat capture.")
    cap.add_argument("--serial", default=None, help="ADB device serial (optional).")
    cap.add_argument("--pkg", default=None, help="Target Android package (auto-detected if omitted).")
    cap.add_argument("--out", default=None, help="Output directory (defaults to TMPDIR or data disk).")
    cap.add_argument("--duration-s", type=float, default=0.0, help="Capture duration after baseline (0 = until Ctrl+C).")
    cap.add_argument("--baseline-s", type=float, default=10.0, help="Idle baseline duration in seconds.")
    cap.add_argument("--no-baseline", action="store_true", help="Skip pre-play idle baseline.")
    cap.add_argument("--interval-ms", type=int, default=500, help="Hardware sampling interval in ms.")
    cap.add_argument("--keep-adb", action="store_true", help="Do not run `adb kill-server` on exit.")

    ana = sub.add_parser("analyze", help="Analyze ADB dir, diagnostics v2 text, or CLI log.")
    ana.add_argument("input", help="Path to ADB capture dir, diagnostics v2 file, or log file.")
    ana.add_argument("--out", default=None, help="Output directory for report artifacts.")
    ana.add_argument("--pid", type=int, default=None, help="Explicit PID filter for multi-run logcats.")
    ana.add_argument("--idle-w", type=float, default=None, help="Manual idle baseline power (Watts).")

    cmp_p = sub.add_parser("compare", help="Compare two runs (ADB dirs, diagnostics v2 files, logs, or summary.json).")
    cmp_p.add_argument("base", help="Baseline input path.")
    cmp_p.add_argument("cand", help="Candidate input path.")
    cmp_p.add_argument("--out", default=None, help="Output directory for compare_report.md & compare_summary.json.")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "capture":
        baseline_s = 0.0 if args.no_baseline else args.baseline_s
        run_capture(
            serial=args.serial,
            pkg=args.pkg,
            out_dir=args.out,
            duration_s=args.duration_s,
            baseline_s=baseline_s,
            interval_ms=args.interval_ms,
            keep_adb=args.keep_adb,
        )
        return 0

    if args.command == "analyze":
        summary = analyze_run(
            args.input,
            out_dir=args.out,
            requested_pid=args.pid,
            manual_idle_w=args.idle_w,
            write_outputs=True,
        )
        print(
            f"[bellbird-prof] Wrote profile_report.md, trace.json, summary.json -> {summary['out_dir']}"
        )
        print(
            f"[bellbird-prof] Clock: {summary['clock_alignment']['mode']} "
            f"(offset={summary['clock_alignment']['offset_ms']:.0f} ms, precise={summary['clock_alignment']['precise_attribution']}) | "
            f"Findings: {len(summary['findings'])}"
        )
        return 0

    if args.command == "compare":
        base = load_summary_input(args.base, lambda p: analyze_run(p, write_outputs=False))
        cand = load_summary_input(args.cand, lambda p: analyze_run(p, write_outputs=False))
        diff = compare_summaries(base, cand)
        md = render_compare_markdown(diff)
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "compare_report.md"), "w", encoding="utf-8") as f:
                f.write(md)
            with open(os.path.join(args.out, "compare_summary.json"), "w", encoding="utf-8") as f:
                json.dump(diff, f, indent=2, allow_nan=False)
            print(f"[bellbird-prof] Wrote compare_report.md & compare_summary.json -> {args.out}")
        else:
            print(md)
        return 0

    return 2
