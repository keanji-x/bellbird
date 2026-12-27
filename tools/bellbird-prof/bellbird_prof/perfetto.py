"""Chrome Trace / Perfetto JSON generator (`ui.perfetto.dev` compatible, Zero-PII)."""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Sequence, Tuple

from .parser import ALLOWED_TRACE_ARG_KEYS, safe_float, safe_int, sanitize_metadata


# Track / process IDs in Perfetto viewer order.
PID_L3_ANDROID = 1
PID_L2_PIPELINE = 2
PID_L1_QNN = 3
PID_L1_VULKAN = 4
PID_L0_HW = 5
PID_L1_COREML = 6

_SAFE_ARG_STR_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,48}$")


def _us(ms: float) -> float:
    if not math.isfinite(ms):
        return 0.0
    clamped = max(0.0, min(ms, 1e15))
    val = clamped * 1000.0
    return round(val, 1) if math.isfinite(val) else 0.0


def _clamp_span_ms(t_end_ms: float, dur_ms: float) -> Tuple[float, float]:
    """Clamp span start up to 0.0 while shrinking dur so end time never shifts past t_end_ms."""
    raw_start = t_end_ms - dur_ms
    t_start = max(0.0, raw_start)
    clamped_dur = max(0.0, t_end_ms - t_start)
    return (t_start, clamped_dur)


def _whitelist_args(fields: Dict[str, Any], extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in fields.items():
        if k not in ALLOWED_TRACE_ARG_KEYS:
            continue
        if isinstance(v, bool):
            out[k] = v
        elif isinstance(v, int):
            out[k] = v
        elif isinstance(v, float):
            if math.isfinite(v):
                out[k] = v
        elif isinstance(v, str) and _SAFE_ARG_STR_RE.fullmatch(v):
            out[k] = v
    if extra:
        for k, v in extra.items():
            if isinstance(v, (bool, int)):
                out[k] = v
            elif isinstance(v, float) and math.isfinite(v):
                out[k] = v
            elif isinstance(v, str) and _SAFE_ARG_STR_RE.fullmatch(v):
                out[k] = v
    return out


def build_perfetto_trace(
    *,
    events: Sequence[Any],
    power_points: Sequence[Any],
    power_valid: bool,
    alignment: Any,
    segments: Sequence[Dict[str, Any]],
    device_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a valid Chrome Trace Event Format JSON dict with 4 swimlanes + counter tracks."""
    trace_events: List[Dict[str, Any]] = []

    def _add_proc(pid: int, name: str, sort_idx: int) -> None:
        trace_events.append(
            {"ph": "M", "pid": pid, "tid": 0, "name": "process_name", "args": {"name": name}}
        )
        trace_events.append(
            {
                "ph": "M",
                "pid": pid,
                "tid": 0,
                "name": "process_sort_index",
                "args": {"sort_index": sort_idx},
            }
        )

    has_coreml = any(ev.ev in ("coreml_open", "coreml_stat") for ev in events)
    _add_proc(PID_L3_ANDROID, "L3: Android Playback", 1)
    _add_proc(PID_L2_PIPELINE, "L2: Pipeline", 2)
    _add_proc(PID_L1_QNN, "L1: QNN Subgraphs", 3)
    if has_coreml:
        _add_proc(PID_L1_COREML, "L1: CoreML ANE Subgraphs", 35)
    _add_proc(PID_L1_VULKAN, "L1: Vulkan Layers", 4)
    _add_proc(PID_L0_HW, "L0: Hardware Telemetry", 5)

    tid_map: Dict[Tuple[int, str], int] = {}

    def _tid(pid: int, label: str) -> int:
        key = (pid, label)
        if key not in tid_map:
            t_id = len([k for k in tid_map if k[0] == pid]) + 1
            tid_map[key] = t_id
            trace_events.append(
                {
                    "ph": "M",
                    "pid": pid,
                    "tid": t_id,
                    "name": "thread_name",
                    "args": {"name": label},
                }
            )
        return tid_map[key]

    # Segment summary spans on L2: Pipeline.
    seg_tid = _tid(PID_L2_PIPELINE, "segments")
    for seg in segments:
        t0 = safe_float(seg.get("t_start_aligned_ms"))
        t1 = safe_float(seg.get("t_end_aligned_ms"))
        if t0 is None or t1 is None or t1 <= t0:
            continue
        c_t0, c_dur = _clamp_span_ms(t1, t1 - t0)
        if c_dur <= 0.0:
            continue
        trace_events.append(
            {
                "ph": "X",
                "pid": PID_L2_PIPELINE,
                "tid": seg_tid,
                "name": f"seg_{seg['seg']} (bg={seg.get('bg', 0)})",
                "cat": "pipeline",
                "ts": _us(c_t0),
                "dur": _us(c_dur),
                "args": _whitelist_args(
                    {
                        "seg": seg.get("seg"),
                        "bg": seg.get("bg"),
                        "lm_perf": seg.get("lm_perf"),
                        "dit_perf": seg.get("dit_perf"),
                        "dec_perf": seg.get("dec_perf"),
                    },
                    {
                        "net_j": seg.get("net_j"),
                        "avg_w": seg.get("avg_w"),
                    },
                ),
            }
        )

    prev_stat_end_ms: Dict[Tuple[str, str], float] = {}

    for ev in events:
        if ev.t_ms is None:
            continue
        ev_name = ev.ev
        if ev_name == "hw_sample":
            continue
        f = ev.fields
        t_end_ms = float(alignment.event_to_aligned_ms(ev.t_ms))
        wall_ms = safe_float(f.get("wall_ms"))
        dur_us = safe_float(f.get("dur_us"))
        if wall_ms is not None and wall_ms > 0:
            dur_ms = wall_ms
        elif dur_us is not None and dur_us > 0:
            dur_ms = dur_us / 1000.0
        else:
            dur_ms = 0.0
        t_start_ms, clamped_dur = _clamp_span_ms(t_end_ms, dur_ms)
        safe_args = _whitelist_args(f)

        if ev_name in ("play_state", "thermal", "prebuf_req", "npu_permit", "warmup_done", "tts_req"):
            lane_pid = PID_L3_ANDROID
            t_id = _tid(lane_pid, ev_name)
            label = ev_name
            if ev_name == "play_state":
                label = f"play:{safe_args.get('state', '?')}"
            elif ev_name == "npu_permit":
                label = f"permit:{safe_args.get('action', '?')}"
            elif ev_name == "thermal":
                label = f"thermal:os={safe_args.get('os', '?')}"
            if clamped_dur > 0:
                trace_events.append(
                    {
                        "ph": "X",
                        "pid": lane_pid,
                        "tid": t_id,
                        "name": label,
                        "cat": "android",
                        "ts": _us(t_start_ms),
                        "dur": _us(clamped_dur),
                        "args": safe_args,
                    }
                )
            else:
                trace_events.append(
                    {
                        "ph": "i",
                        "s": "t",
                        "pid": lane_pid,
                        "tid": t_id,
                        "name": label,
                        "cat": "android",
                        "ts": _us(max(0.0, t_end_ms)),
                        "args": safe_args,
                    }
                )
        elif ev_name in ("qnn_open", "qnn_stat", "litert_stat"):
            lane_pid = PID_L1_QNN
            sg = str(safe_args.get("sg", ev_name))
            role = str(safe_args.get("role", safe_args.get("delegate", "")))
            track_name = f"{sg} ({role})" if role else sg
            t_id = _tid(lane_pid, track_name)
            if ev_name in ("qnn_stat", "litert_stat"):
                calls = safe_int(f.get("calls"))
                run_ms = safe_float(f.get("run_ms")) or 0.0
                bnd_ms = safe_float(f.get("bnd_ms")) or 0.0
                stat_key = (sg, role)
                prev_end = prev_stat_end_ms.get(stat_key)
                prev_stat_end_ms[stat_key] = t_end_ms

                raw_span = max(0.0, run_ms + bnd_ms)
                if prev_end is not None and t_end_ms > prev_end:
                    raw_span = min(raw_span, t_end_ms - prev_end)
                st, c_dur = _clamp_span_ms(t_end_ms, raw_span)
                stat_args = _whitelist_args(f, {"aggregate": 1})

                if (calls is not None and calls == 0) or c_dur <= 0.0:
                    trace_events.append(
                        {
                            "ph": "i",
                            "s": "t",
                            "pid": lane_pid,
                            "tid": t_id,
                            "name": track_name,
                            "cat": "qnn" if ev_name != "litert_stat" else "litert",
                            "ts": _us(max(0.0, t_end_ms)),
                            "args": stat_args,
                        }
                    )
                else:
                    trace_events.append(
                        {
                            "ph": "X",
                            "pid": lane_pid,
                            "tid": t_id,
                            "name": track_name,
                            "cat": "qnn" if ev_name != "litert_stat" else "litert",
                            "ts": _us(st),
                            "dur": _us(c_dur),
                            "args": stat_args,
                        }
                    )
            else:
                trace_events.append(
                    {
                        "ph": "i",
                        "s": "t",
                        "pid": lane_pid,
                        "tid": t_id,
                        "name": f"open:{sg}",
                        "cat": "qnn",
                        "ts": _us(max(0.0, t_end_ms)),
                        "args": safe_args,
                    }
                )
        elif ev_name in ("coreml_open", "coreml_stat"):
            lane_pid = PID_L1_COREML
            sg = str(safe_args.get("sg", ev_name))
            role = str(safe_args.get("role", ""))
            track_name = f"{sg} ({role})" if role else sg
            t_id = _tid(lane_pid, track_name)
            if ev_name == "coreml_stat":
                calls = safe_int(f.get("calls"))
                run_ms = safe_float(f.get("run_ms")) or 0.0
                setup_ms = safe_float(f.get("setup_ms")) or 0.0
                copy_ms = safe_float(f.get("copy_ms")) or 0.0
                stat_key = (f"coreml:{sg}", role)
                prev_end = prev_stat_end_ms.get(stat_key)
                prev_stat_end_ms[stat_key] = t_end_ms

                raw_span = max(0.0, run_ms + setup_ms + copy_ms)
                if prev_end is not None and t_end_ms > prev_end:
                    raw_span = min(raw_span, t_end_ms - prev_end)
                st, c_dur = _clamp_span_ms(t_end_ms, raw_span)
                stat_args = _whitelist_args(f, {"aggregate": 1})

                if (calls is not None and calls == 0) or c_dur <= 0.0:
                    trace_events.append(
                        {
                            "ph": "i",
                            "s": "t",
                            "pid": lane_pid,
                            "tid": t_id,
                            "name": track_name,
                            "cat": "coreml",
                            "ts": _us(max(0.0, t_end_ms)),
                            "args": stat_args,
                        }
                    )
                else:
                    trace_events.append(
                        {
                            "ph": "X",
                            "pid": lane_pid,
                            "tid": t_id,
                            "name": track_name,
                            "cat": "coreml",
                            "ts": _us(st),
                            "dur": _us(c_dur),
                            "args": stat_args,
                        }
                    )
            else:
                trace_events.append(
                    {
                        "ph": "i",
                        "s": "t",
                        "pid": lane_pid,
                        "tid": t_id,
                        "name": f"open:{sg}",
                        "cat": "coreml",
                        "ts": _us(max(0.0, t_end_ms)),
                        "args": safe_args,
                    }
                )
        elif ev_name in ("vk_open", "vk_blk"):
            lane_pid = PID_L1_VULKAN
            t_id = _tid(lane_pid, "vk_decoder")
            if ev_name == "vk_blk" and clamped_dur > 0:
                trace_events.append(
                    {
                        "ph": "X",
                        "pid": lane_pid,
                        "tid": t_id,
                        "name": f"vk_blk {safe_args.get('blk', '?')}",
                        "cat": "vulkan",
                        "ts": _us(t_start_ms),
                        "dur": _us(clamped_dur),
                        "args": safe_args,
                    }
                )
            else:
                trace_events.append(
                    {
                        "ph": "i",
                        "s": "t",
                        "pid": lane_pid,
                        "tid": t_id,
                        "name": ev_name,
                        "cat": "vulkan",
                        "ts": _us(max(0.0, t_end_ms)),
                        "args": safe_args,
                    }
                )
        elif ev_name in (
            "lm_prefill",
            "lm_win",
            "dit_win",
            "npu_dec_push",
            "npu_dec_sum",
            "gpu_blk",
            "npu_release",
            "stage",
            "span",
            "fallback",
            "vox_ar",
            "ming_stream",
        ):
            lane_pid = PID_L2_PIPELINE
            track = ev_name
            if ev_name == "stage":
                track = f"stage:{safe_args.get('stage', safe_args.get('name', '?'))}"
            t_id = _tid(lane_pid, track)
            label = ev_name
            if ev_name == "lm_win":
                label = f"lm s{safe_args.get('seg', '?')} w{safe_args.get('win', '?')}"
            elif ev_name == "dit_win":
                label = f"dit s{safe_args.get('seg', '?')} w{safe_args.get('win', '?')}"
            elif ev_name == "npu_dec_push":
                label = f"dec s{safe_args.get('seg', '?')} p{safe_args.get('push', '?')}"
            elif ev_name == "stage":
                label = f"{safe_args.get('stage', safe_args.get('name', 'stage'))}({safe_args.get('backend', '?')})"
            elif ev_name == "fallback":
                label = f"FALLBACK:{safe_args.get('stage', '?')}->{safe_args.get('backend', 'cpu')}"
            if clamped_dur > 0:
                trace_events.append(
                    {
                        "ph": "X",
                        "pid": lane_pid,
                        "tid": t_id,
                        "name": label,
                        "cat": "pipeline",
                        "ts": _us(t_start_ms),
                        "dur": _us(clamped_dur),
                        "args": safe_args,
                    }
                )
            else:
                trace_events.append(
                    {
                        "ph": "i",
                        "s": "t",
                        "pid": lane_pid,
                        "tid": t_id,
                        "name": label,
                        "cat": "pipeline",
                        "ts": _us(max(0.0, t_end_ms)),
                        "args": safe_args,
                    }
                )

    # Hardware counter tracks (strictly finite values only).
    for p in power_points:
        ts = _us(max(0.0, p.aligned_t_ms))
        if power_valid and p.watts is not None and math.isfinite(p.watts):
            trace_events.append(
                {
                    "ph": "C",
                    "pid": PID_L0_HW,
                    "name": "Power_W",
                    "ts": ts,
                    "args": {"Power_W": round(p.watts, 3)},
                }
            )
            if p.delta_w is not None and math.isfinite(p.delta_w):
                trace_events.append(
                    {
                        "ph": "C",
                        "pid": PID_L0_HW,
                        "name": "Delta_W",
                        "ts": ts,
                        "args": {"Delta_W": round(p.delta_w, 3)},
                    }
                )
        if p.bat_c is not None and math.isfinite(p.bat_c):
            trace_events.append(
                {
                    "ph": "C",
                    "pid": PID_L0_HW,
                    "name": "Battery_C",
                    "ts": ts,
                    "args": {"Battery_C": round(p.bat_c, 2)},
                }
            )
        if p.skin_c is not None and math.isfinite(p.skin_c):
            trace_events.append(
                {
                    "ph": "C",
                    "pid": PID_L0_HW,
                    "name": "Skin_C",
                    "ts": ts,
                    "args": {"Skin_C": round(p.skin_c, 2)},
                }
            )
        if p.therm_hr is not None and math.isfinite(p.therm_hr):
            trace_events.append(
                {
                    "ph": "C",
                    "pid": PID_L0_HW,
                    "name": "ADPF_Headroom",
                    "ts": ts,
                    "args": {"ADPF_Headroom": round(p.therm_hr, 3)},
                }
            )
        if getattr(p, "mem_mb", None) is not None and math.isfinite(p.mem_mb):
            trace_events.append(
                {
                    "ph": "C",
                    "pid": PID_L0_HW,
                    "name": "phys_footprint_mb",
                    "ts": ts,
                    "args": {"phys_footprint_mb": round(p.mem_mb, 1)},
                }
            )
        if p.gpu_mhz is not None and math.isfinite(p.gpu_mhz):
            trace_events.append(
                {
                    "ph": "C",
                    "pid": PID_L0_HW,
                    "name": "GPU_MHz",
                    "ts": ts,
                    "args": {"GPU_MHz": round(p.gpu_mhz, 1)},
                }
            )
        if p.gpu_busy_pct is not None and math.isfinite(p.gpu_busy_pct):
            trace_events.append(
                {
                    "ph": "C",
                    "pid": PID_L0_HW,
                    "name": "GPU_Busy_Pct",
                    "ts": ts,
                    "args": {"GPU_Busy_Pct": round(p.gpu_busy_pct, 1)},
                }
            )
        for pol, mhz in sorted(p.cpu_mhz.items()):
            if math.isfinite(mhz):
                trace_events.append(
                    {
                        "ph": "C",
                        "pid": PID_L0_HW,
                        "name": f"CPU_{pol}_MHz",
                        "ts": ts,
                        "args": {f"CPU_{pol}_MHz": round(mhz, 1)},
                    }
                )

    return {
        "displayTimeUnit": "ms",
        "metadata": {
            "tool": "bellbird-prof",
            "version": "2.0.0",
            "device": sanitize_metadata(device_meta),
            "clock_alignment": alignment.to_dict(),
        },
        "traceEvents": trace_events,
    }
