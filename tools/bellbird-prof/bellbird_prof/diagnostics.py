"""15-rule automated bottleneck & cross-device tuning diagnostics engine."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import re
import statistics
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .parser import parse_seg_id, safe_float, safe_int


@dataclass
class Finding:
    id: str
    severity: str  # HIGH | MED | LOW | WARN
    title: str
    summary: str
    evidence: str
    suggestion: str
    count: int = 1
    first_t_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "severity": self.severity,
            "title": self.title,
            "summary": self.summary,
            "evidence": self.evidence,
            "suggestion": self.suggestion,
            "count": self.count,
            "first_t_ms": round(self.first_t_ms, 1) if (self.first_t_ms is not None and math.isfinite(self.first_t_ms)) else None,
        }


ALL_RULE_IDS = (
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
    "CHARGING_POWER_INVALID",
)

_FLAGSHIP_SOC_TOKENS = ("sm8650", "sm8750", "sm8850", "sm8950", "v75", "v79", "v81", "v85", "mt6991", "mt6993")
_SG_FAMILY_SUFFIX_RE = re.compile(
    r"(?:[._]b\d+|[._]s\d+|_pf16|_prefill|_decode|_step\d*|\d+)$",
    re.IGNORECASE,
)


def _ev_al(ev: Any, alignment: Any) -> Optional[float]:
    if ev.t_ms is None:
        return None
    if alignment is None:
        return float(ev.t_ms)
    return float(alignment.event_to_aligned_ms(ev.t_ms))


def _sp_al(sp: Any, alignment: Any) -> float:
    if alignment is None:
        return float(sp.t_up_ms)
    return float(alignment.sample_to_aligned_ms(sp.t_up_ms))


def _is_flagship(device_meta: Dict[str, Any], events: Sequence[Any]) -> bool:
    blob = " ".join(str(v).lower() for v in device_meta.values() if isinstance(v, (str, int, float)))
    if any(tok in blob for tok in _FLAGSHIP_SOC_TOKENS):
        return True
    for ev in events:
        if ev.ev == "qnn_open":
            tgt = str(ev.fields.get("target", "")).lower()
            if any(tok in tgt for tok in _FLAGSHIP_SOC_TOKENS):
                return True
    return False


def _shared_ctx_family(sg: str) -> str:
    """Normalize a subgraph name to its sibling family key (e.g. `music3` -> `music`, `voxcpm2.locdit.b4` -> `voxcpm2.locdit`)."""
    fam = sg.strip().lower()
    while True:
        nxt = _SG_FAMILY_SUFFIX_RE.sub("", fam)
        if not nxt or nxt == fam:
            break
        fam = nxt
    return fam


def count_playback_gaps_and_underruns(
    events: Sequence[Any], alerts: Sequence[Any]
) -> Tuple[int, int, float, Optional[float]]:
    """Return `(dedup_gap_count, underrun_delta_sum, max_gap_ms, first_t_ms_raw)`."""
    gap_entries: List[Tuple[Optional[int], float, float]] = []  # (seg, t_ms, gap_ms)
    underruns = 0
    max_gap = 0.0
    first_t: Optional[float] = None

    for al in alerts:
        if al.kind == "audio_underrun":
            cnt = int(getattr(al, "count", 1) or 1)
            underruns += max(1, cnt)

    for ev in events:
        if ev.ev != "play_state":
            continue
        st = str(ev.fields.get("state", ""))
        seg = parse_seg_id(ev.fields.get("seg"))
        t_ms = float(ev.t_ms) if ev.t_ms is not None else -1.0
        gap_val = safe_float(ev.fields.get("gap_ms"))
        ur_val = safe_int(ev.fields.get("underruns"))

        if ur_val is not None and ur_val > 0:
            underruns += ur_val
            if first_t is None and ev.t_ms is not None:
                first_t = float(ev.t_ms)
        elif st == "underrun":
            underruns += 1
            if first_t is None and ev.t_ms is not None:
                first_t = float(ev.t_ms)

        is_gap = (st == "gap") or (st == "promote" and gap_val is not None and gap_val > 50.0) or (
            gap_val is not None and gap_val > 50.0
        )
        if is_gap:
            g = float(gap_val) if (gap_val is not None and gap_val > 0) else 0.0
            # Deduplicate gap + promote (same seg or within <= 250 ms).
            dup = False
            for prev_seg, prev_t, _ in gap_entries:
                if (seg is not None and prev_seg == seg) or (
                    t_ms >= 0.0 and prev_t >= 0.0 and abs(t_ms - prev_t) <= 250.0
                ):
                    dup = True
                    break
            if not dup:
                gap_entries.append((seg, t_ms, g))
                if g > max_gap:
                    max_gap = g
                if first_t is None and ev.t_ms is not None:
                    first_t = float(ev.t_ms)

    return (len(gap_entries), underruns, max_gap, first_t)


def compute_observable_rules(
    *,
    events: Sequence[Any],
    samples: Sequence[Any],
    power_points: Sequence[Any],
    alerts: Sequence[Any],
    alignment: Any,
    input_mode: str = "",
) -> List[str]:
    """Compute rule IDs that are actually observable from the present telemetry channels."""
    obs: Set[str] = set()
    has_qnn_stat = any(ev.ev == "qnn_stat" for ev in events)
    has_qnn_open = any(ev.ev == "qnn_open" for ev in events)
    has_npu_rel = any(ev.ev in ("npu_release", "npu_permit") for ev in events)
    has_play = any(ev.ev == "play_state" for ev in events) or any(al.kind == "audio_underrun" for al in alerts)
    has_stage_or_fb = any(ev.ev in ("fallback", "stage", "litert_stat") for ev in events)
    has_prefill = any(ev.ev == "lm_prefill" for ev in events)
    has_gpu = any(ev.ev in ("gpu_blk", "vk_blk") for ev in events)
    has_npu_work = any(ev.ev in ("lm_win", "dit_win", "npu_dec_push") for ev in events)
    has_threads = any(bool(getattr(sp, "threads", None)) for sp in samples)
    has_cpufreq = any(bool(getattr(sp, "cpufreq_khz", None)) for sp in samples)
    has_power_sensor = any(getattr(p, "watts", None) is not None for p in power_points)
    has_thermal = any(
        getattr(p, "therm_os", None) is not None
        or getattr(p, "therm_hr", None) is not None
        or getattr(p, "bat_c", None) is not None
        for p in power_points
    ) or any(ev.ev == "thermal" for ev in events)
    has_policy = (
        any(ev.ev in ("seg_start", "qnn_stat") for ev in events)
        or any(ev.ev == "thermal" and ev.fields.get("eff") is not None for ev in events)
    )
    precise = bool(getattr(alignment, "precise_attribution", True)) if alignment is not None else True

    if has_qnn_stat:
        obs.add("RUN_OPTS_FLAPPING")
        obs.add("QNN_BOUNDARY_OVERHEAD")
    if has_npu_rel:
        obs.add("NPU_IDLE_BUBBLE")
    if has_play:
        obs.add("AUDIO_UNDERRUN_OR_GAP")
    if has_stage_or_fb:
        obs.add("SILENT_CPU_FALLBACK")
    if has_qnn_open:
        obs.add("QNN_FEATURE_DEGRADED")
    if has_thermal and has_policy:
        obs.add("THERMAL_POLICY_MISMATCH")
    if has_thermal or has_cpufreq:
        obs.add("THERMAL_THROTTLE_INFLECTION")
    if has_prefill or has_qnn_stat:
        obs.add("COLD_START_HTP_STALL")
    if has_gpu and has_npu_work:
        obs.add("HETERO_CONTENTION")
    if has_threads:
        obs.add("CPU_AFFINITY_MISMATCH")
        obs.add("UI_RASTER_BIG_CORE_HOG")
    if has_qnn_stat and has_cpufreq and precise:
        obs.add("BND_SPIKE_BIG_CORE_DROP")
    if input_mode == "adb_dir" or any(al.kind == "shmem_8003" for al in alerts):
        obs.add("QNN_SHMEM_MAPPING_8003")
    if samples or has_power_sensor:
        obs.add("CHARGING_POWER_INVALID")
    return sorted(obs)


def _rule_run_opts_flapping(events: Sequence[Any], alignment: Any) -> Optional[Finding]:
    """Include zero-ovr rows in total `calls` denominator for each `(sg, role)`."""
    totals: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "flapping_ovr": 0, "init_perf": None, "perf": None, "first_t": None}
    )
    for ev in events:
        if ev.ev != "qnn_stat":
            continue
        f = ev.fields
        sg = str(f.get("sg", ""))
        role = str(f.get("role", "-"))
        calls = safe_int(f.get("calls"))
        ovr = safe_int(f.get("ovr"))
        if calls is None or calls < 0:
            continue
        st = totals[(sg, role)]
        st["calls"] += calls
        init_p = f.get("init_perf")
        perf = f.get("perf")
        if st["init_perf"] is None and init_p is not None:
            st["init_perf"] = init_p
        if perf is not None:
            st["perf"] = perf
        # Count flapping overrides strictly when perf != init_perf.
        if ovr is not None and ovr > 0 and perf is not None and init_p is not None and perf != init_p:
            st["flapping_ovr"] += ovr
            if st["first_t"] is None and ev.t_ms is not None:
                st["first_t"] = _ev_al(ev, alignment)

    flapping: List[str] = []
    total_ovr = 0
    first_t: Optional[float] = None
    for (sg, role), st in sorted(totals.items()):
        c = st["calls"]
        o = st["flapping_ovr"]
        if c >= 50 and o > 0 and (o / float(c)) > 0.50:
            flapping.append(f"{sg}({role}:{st['init_perf']}->{st['perf']}: {o}/{c})")
            total_ovr += o
            if first_t is None or (st["first_t"] is not None and st["first_t"] < first_t):
                first_t = st["first_t"]
    if not flapping:
        return None
    return Finding(
        id="RUN_OPTS_FLAPPING",
        severity="HIGH",
        title="QNN RunOptions Perf-Level Flapping",
        summary=f"{len(flapping)} subgraph(s) repeatedly overrode init_perf on >50% of calls ({total_ovr} overrides).",
        evidence=", ".join(flapping[:6]),
        suggestion="Keep subgraph init_perf aligned with active runtime perf tier or switch via infrequent graph reconfig instead of per-run RunOptions overrides.",
        count=len(flapping),
        first_t_ms=first_t,
    )


def _rule_npu_idle_bubble(events: Sequence[Any], alignment: Any) -> Optional[Finding]:
    bubbles: List[float] = []
    first_t: Optional[float] = None
    last_release_al: Optional[float] = None
    for ev in events:
        t_al = _ev_al(ev, alignment)
        if t_al is None:
            continue
        if ev.ev == "npu_release" or (
            ev.ev == "npu_permit" and str(ev.fields.get("action", "")) in ("release", "early_release")
        ):
            # Deduplicate paired legacy BellbirdMusic and structured ev=npu_release within 250 ms.
            if last_release_al is None or (t_al - last_release_al) > 250.0:
                last_release_al = t_al
        elif ev.ev == "seg_start" or (
            ev.ev == "npu_permit" and str(ev.fields.get("action", "")) == "acquire"
        ):
            if last_release_al is not None:
                gap = t_al - last_release_al
                if gap > 50.0:
                    bubbles.append(gap)
                    if first_t is None:
                        first_t = last_release_al
                last_release_al = None
    if not bubbles:
        return None
    return Finding(
        id="NPU_IDLE_BUBBLE",
        severity="HIGH",
        title="NPU Handoff Idle Bubble",
        summary=f"Detected {len(bubbles)} NPU idle bubble(s) >50 ms (total {sum(bubbles):.0f} ms, max {max(bubbles):.0f} ms).",
        evidence=f"bubbles_ms={[round(b, 1) for b in bubbles[:8]]}",
        suggestion="Eliminate serialization wait between npu_early_release and next segment acquire; pipeline prefill/prebuffer ahead of handoff.",
        count=len(bubbles),
        first_t_ms=first_t,
    )


def _rule_audio_underrun_or_gap(
    events: Sequence[Any], alerts: Sequence[Any], alignment: Any
) -> Optional[Finding]:
    gaps, underruns, max_gap, first_raw = count_playback_gaps_and_underruns(events, alerts)
    if gaps == 0 and underruns == 0:
        return None
    first_t = float(alignment.event_to_aligned_ms(first_raw)) if (first_raw is not None and alignment is not None) else first_raw
    parts = []
    if gaps > 0:
        parts.append(f"gaps={gaps}")
    if underruns > 0:
        parts.append(f"underruns={underruns}")
    if max_gap > 0:
        parts.append(f"max_gap_ms={max_gap:.0f}")
    return Finding(
        id="AUDIO_UNDERRUN_OR_GAP",
        severity="HIGH",
        title="Audio Playback Underrun or Handoff Gap",
        summary=f"Observed {gaps} deduplicated gap(s) and {underruns} underrun(s); peak segment gap={max_gap:.0f} ms.",
        evidence=", ".join(parts),
        suggestion="Increase prebuffer margin or investigate upstream blocking stage/thermal slowdown causing queue starvation.",
        count=gaps + underruns,
        first_t_ms=first_t,
    )


def _rule_silent_cpu_fallback(
    events: Sequence[Any], device_meta: Dict[str, Any], alignment: Any
) -> Optional[Finding]:
    hits: List[str] = []
    first_t: Optional[float] = None
    has_accel_events = any(
        ev.ev in ("qnn_open", "qnn_stat", "coreml_open", "coreml_stat", "litert_stat", "vk_open", "vk_blk")
        for ev in events
    )
    active_backend = str(device_meta.get("active_backend", "")).lower()
    htp_active = device_meta.get("htp_active")
    intentional_cpu_only = (
        not has_accel_events
        and (active_backend == "cpu" or htp_active is False or str(htp_active).lower() == "false")
    )

    for ev in events:
        if ev.ev == "fallback":
            fault = ev.fields.get("fault", "?")
            backend = ev.fields.get("backend", "cpu")
            stage = ev.fields.get("stage", ev.fields.get("name", "?"))
            hits.append(f"fallback(stage={stage},backend={backend},fault={fault})")
            if first_t is None and ev.t_ms is not None:
                first_t = _ev_al(ev, alignment)
        elif not intentional_cpu_only and ev.ev == "stage" and str(ev.fields.get("backend", "")).lower() == "cpu":
            stage = str(ev.fields.get("stage", ev.fields.get("name", "")))
            if stage in ("locdit", "dit", "vocoder", "code2wav", "audiovae", "lm", "prefill"):
                hits.append(f"stage={stage}(backend=cpu)")
                if first_t is None and ev.t_ms is not None:
                    first_t = _ev_al(ev, alignment)
        elif ev.ev == "litert_stat" and str(ev.fields.get("delegate", "")).lower() == "cpu":
            sg = ev.fields.get("sg", "?")
            hits.append(f"litert({sg},delegate=cpu)")
            if first_t is None and ev.t_ms is not None:
                first_t = _ev_al(ev, alignment)
    if not hits:
        return None
    return Finding(
        id="SILENT_CPU_FALLBACK",
        severity="HIGH",
        title="Silent Fallback to CPU Execution",
        summary=f"Detected {len(hits)} fallback/CPU-delegated execution event(s) for accelerator workloads.",
        evidence=", ".join(hits[:6]),
        suggestion="Check NPU/LiteRT plugin initialization, graph compatibility, and HTP poison recovery before tuning clock speeds.",
        count=len(hits),
        first_t_ms=first_t,
    )


def _rule_qnn_feature_degraded(
    events: Sequence[Any], device_meta: Dict[str, Any], alignment: Any
) -> Optional[Finding]:
    flagship = _is_flagship(device_meta, events)
    # Identify sibling families that actually use QNN shared EP context (`share_ctx=1`).
    # Standalone graphs without weight-sharing siblings legitimately open with `share_ctx=0`.
    shared_ctx_families: Set[str] = set()
    for ev in events:
        if ev.ev == "qnn_open" and ev.fields.get("share_ctx") == 1:
            fam = _shared_ctx_family(str(ev.fields.get("sg", "")))
            if fam:
                shared_ctx_families.add(fam)

    issues: List[str] = []
    first_t: Optional[float] = None
    for ev in events:
        if ev.ev != "qnn_open":
            continue
        f = ev.fields
        sg = str(f.get("sg", "?"))
        sg_issues: List[str] = []
        if f.get("rpc_lat_ok") == 0:
            sg_issues.append(f"{sg}:rpc_lat_ok=0")
        if str(f.get("htp_shared", "")) == "fallback":
            sg_issues.append(f"{sg}:htp_shared=fallback")
        vtcm = safe_float(f.get("vtcm_mb"))
        low_vtcm = bool(flagship and vtcm is not None and 0 < vtcm <= 4)
        if low_vtcm:
            sg_issues.append(f"{sg}:vtcm_mb={int(vtcm)}")
        # Only flag share_ctx=0 when co-occurring degradation exists OR a sibling in the same family has share_ctx=1.
        sibling_shared = _shared_ctx_family(sg) in shared_ctx_families
        if f.get("share_ctx") == 0 and (sg_issues or sibling_shared):
            sg_issues.append(f"{sg}:share_ctx=0")
        if sg_issues:
            issues.extend(sg_issues)
            if first_t is None and ev.t_ms is not None:
                first_t = _ev_al(ev, alignment)
    if not issues:
        return None
    return Finding(
        id="QNN_FEATURE_DEGRADED",
        severity="HIGH",
        title="QNN Driver/Feature Degradation",
        summary=f"{len(issues)} QNN capability degradation signal(s) detected on graph open.",
        evidence=", ".join(issues[:8]),
        suggestion="Inspect QNN driver version compatibility for rpc_control_latency, HTP shared memory ION fallback, context sharing, and VTCM sizing.",
        count=len(issues),
        first_t_ms=first_t,
    )


def _rule_thermal_policy_mismatch(
    events: Sequence[Any],
    power_points: Sequence[Any],
    device_meta: Dict[str, Any],
    alignment: Any,
) -> Optional[Finding]:
    hits: List[str] = []
    first_t: Optional[float] = None
    window_ms = 5_000.0

    hot_hr_points = [
        p for p in power_points if p.therm_os == 0 and p.therm_hr is not None and p.therm_hr >= 0.85
    ]
    high_perf_segs = [
        ev
        for ev in events
        if ev.ev == "seg_start"
        and ev.t_ms is not None
        and (ev.fields.get("lm_perf") == 0 or ev.fields.get("dit_perf") in (0, 2))
    ]
    # Require contemporaneous match (±5 s) on the aligned timeline.
    matched_hr: List[float] = []
    for ev in high_perf_segs:
        t_al = _ev_al(ev, alignment)
        if t_al is None:
            continue
        for p in hot_hr_points:
            if abs(p.aligned_t_ms - t_al) <= window_ms and p.therm_hr is not None:
                matched_hr.append(float(p.therm_hr))
                if first_t is None:
                    first_t = t_al
    if matched_hr:
        hits.append(f"os=0_but_adpf_hr={max(matched_hr):.2f}_with_high_perf")

    # Header-only diagnostics v2 snapshot case (no time-series points).
    hdr_hr = safe_float(device_meta.get("adpf_headroom"))
    if hdr_hr is not None and hdr_hr >= 0.85 and not matched_hr and not power_points:
        os_none = any(ev.ev == "thermal" and ev.fields.get("os") == 0 for ev in events)
        if os_none or str(device_meta.get("thermal", "")).upper() == "NONE":
            hits.append(f"snapshot_os=NONE_but_adpf_hr={hdr_hr:.2f}")

    # Cool background throttling: check contemporaneous bat_c (±5 s), NOT global min!
    for ev in events:
        if ev.ev == "seg_start" and ev.fields.get("bg") == 1 and ev.fields.get("thermal") == 0:
            lm_p = ev.fields.get("lm_perf")
            t_al = _ev_al(ev, alignment)
            if lm_p == 1 and t_al is not None:
                near_bat = [
                    p.bat_c
                    for p in power_points
                    if p.bat_c is not None and abs(p.aligned_t_ms - t_al) <= window_ms
                ]
                if near_bat and statistics.median(near_bat) < 33.0:
                    hits.append(f"seg={ev.fields.get('seg')}:cool_bg_lm_perf={lm_p}")
                    if first_t is None:
                        first_t = t_al
                    break

    if not hits:
        return None
    sev = "HIGH" if any("adpf_hr" in h for h in hits) else "MED"
    return Finding(
        id="THERMAL_POLICY_MISMATCH",
        severity=sev,
        title="Thermal Policy / ADPF Headroom Mismatch",
        summary=f"OS thermal status and ADPF headroom or background perf policy appear inverted ({len(hits)} case(s)).",
        evidence=", ".join(hits[:6]),
        suggestion="Fuse ADPF headroom alongside PowerManager.currentThermalStatus and avoid pinning cool background segments to Sustained mode.",
        count=len(hits),
        first_t_ms=first_t,
    )


def _rule_cold_start_htp_stall(events: Sequence[Any], alignment: Any) -> Optional[Finding]:
    # Group lm_prefill by `cached` flag so cached=0 is never compared against cached=1.
    prefills_by_cache: Dict[str, List[Tuple[Any, float, Optional[float]]]] = defaultdict(list)
    for ev in events:
        if ev.ev == "lm_prefill":
            w = safe_float(ev.fields.get("wall_ms"))
            if w is not None and w > 0:
                c_key = str(ev.fields.get("cached", "_"))
                prefills_by_cache[c_key].append((ev.fields.get("seg", 0), w, _ev_al(ev, alignment)))
    for c_key, prefills in sorted(prefills_by_cache.items()):
        if len(prefills) >= 2:
            first_seg, first_w, first_t = prefills[0]
            steady = statistics.median(w for _, w, _ in prefills[1:])
            if steady > 0 and first_w > 2.0 * steady:
                cache_tag = f" cached={c_key}" if c_key != "_" else ""
                return Finding(
                    id="COLD_START_HTP_STALL",
                    severity="MED",
                    title="Cold-Start HTP Prefill Stall",
                    summary=f"First prefill (seg={first_seg}{cache_tag}: {first_w:.1f} ms) is {first_w / steady:.2f}x slower than steady state ({steady:.1f} ms).",
                    evidence=f"first={first_w:.1f}ms steady_median={steady:.1f}ms",
                    suggestion="Consider sending a short Burst warmup pulse before the first prefill on cold HTP clocks (e.g. V85 SM8950).",
                    count=1,
                    first_t_ms=first_t,
                )

    # Fallback: check first qnn_stat avg ms/call per (sg, role).
    by_sg: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    first_ts: Dict[Tuple[str, str], Optional[float]] = {}
    for ev in events:
        if ev.ev != "qnn_stat":
            continue
        calls = safe_int(ev.fields.get("calls"))
        run_ms = safe_float(ev.fields.get("run_ms"))
        if calls is not None and calls > 0 and run_ms is not None:
            key = (str(ev.fields.get("sg", "?")), str(ev.fields.get("role", "-")))
            by_sg[key].append(run_ms / float(calls))
            first_ts.setdefault(key, _ev_al(ev, alignment))
    stalls: List[str] = []
    ft: Optional[float] = None
    for (sg, role), vals in sorted(by_sg.items()):
        if len(vals) >= 4:
            steady = statistics.median(vals[1:])
            if steady > 1.0 and vals[0] > 2.0 * steady:
                stalls.append(f"{sg}({role}:{vals[0]:.1f}vs{steady:.1f}ms)")
                if ft is None:
                    ft = first_ts.get((sg, role))
    if not stalls:
        return None
    return Finding(
        id="COLD_START_HTP_STALL",
        severity="MED",
        title="Cold-Start HTP Subgraph Stall",
        summary=f"{len(stalls)} subgraph(s) executed >2x slower on their first invocation than steady state.",
        evidence=", ".join(stalls[:6]),
        suggestion="Add a cold prefill/warmup pulse or keep HTP power vote briefly elevated during initial graph execution.",
        count=len(stalls),
        first_t_ms=ft,
    )


def _gpu_dur_ms(ev: Any) -> Optional[float]:
    """Return actual GPU execution time (`run_ms` for `gpu_blk`, `wall_ms` for `vk_blk`).

    Never include `wait_ms` (which is GPU gate lock wait time before execution, not GPU work).
    """
    run_ms = safe_float(ev.fields.get("run_ms"))
    if run_ms is not None:
        return max(0.0, run_ms)
    return safe_float(ev.fields.get("wall_ms"))


def _rule_hetero_contention(
    events: Sequence[Any], power_points: Sequence[Any], power_valid: bool, alignment: Any
) -> Optional[Finding]:
    """Never fire with 0 GPU/VK events; compute true interval overlap and overlap-only peak W."""
    gpu_events = [ev for ev in events if ev.ev in ("gpu_blk", "vk_blk") and ev.t_ms is not None]
    if not gpu_events:
        return None

    npu_intervals: List[Tuple[float, float]] = []
    for ev in events:
        if ev.ev in ("lm_win", "dit_win", "npu_dec_push") and ev.t_ms is not None:
            t_end = _ev_al(ev, alignment)
            w = safe_float(ev.fields.get("wall_ms"))
            if t_end is not None and w is not None and w > 0:
                npu_intervals.append((t_end - w, t_end))
    if not npu_intervals:
        return None

    gpu_solo: List[float] = []
    gpu_ovl: List[float] = []
    overlap_windows: List[Tuple[float, float]] = []
    first_t: Optional[float] = None

    for ev in gpu_events:
        t_end = _ev_al(ev, alignment)
        dur = _gpu_dur_ms(ev)
        if t_end is None or dur is None or dur <= 0:
            continue
        g0, g1 = t_end - dur, t_end
        hits_ovl = False
        for n0, n1 in npu_intervals:
            o0, o1 = max(g0, n0), min(g1, n1)
            if o1 > o0:
                hits_ovl = True
                overlap_windows.append((o0, o1))
                if first_t is None or o0 < first_t:
                    first_t = o0
        if hits_ovl:
            gpu_ovl.append(dur)
        else:
            gpu_solo.append(dur)

    if not overlap_windows:
        return None

    slowdown = 0.0
    if gpu_solo and gpu_ovl:
        solo_m = statistics.median(gpu_solo)
        ovl_m = statistics.median(gpu_ovl)
        if solo_m > 0:
            slowdown = (ovl_m - solo_m) / solo_m

    # Evaluate peak power strictly inside actual concurrent overlap windows.
    ovl_peak_w = 0.0
    if power_valid:
        ovl_watts = [
            p.watts
            for p in power_points
            if p.watts is not None and any(o0 <= p.aligned_t_ms <= o1 for o0, o1 in overlap_windows)
        ]
        if ovl_watts:
            ovl_peak_w = max(ovl_watts)

    if slowdown <= 0.20 and ovl_peak_w <= 12.0:
        return None
    parts = []
    if slowdown > 0.20:
        parts.append(f"overlap_slowdown={slowdown * 100:.1f}%")
    if ovl_peak_w > 12.0:
        parts.append(f"overlap_peak_power={ovl_peak_w:.2f}W")
    sev = "HIGH" if (slowdown > 0.35 or ovl_peak_w > 15.0) else "MED"
    return Finding(
        id="HETERO_CONTENTION",
        severity=sev,
        title="Heterogeneous NPU||GPU Bandwidth/Power Contention",
        summary="; ".join(parts) + ".",
        evidence=", ".join(parts),
        suggestion="Stagger heavy NPU and GPU bursts or cap concurrent decode frequency to prevent LPDDR bandwidth contention and battery current spikes.",
        count=len(overlap_windows),
        first_t_ms=first_t,
    )


def _rule_qnn_boundary_overhead(events: Sequence[Any], alignment: Any) -> Optional[Finding]:
    htp_shared_off = {
        str(ev.fields.get("sg", ""))
        for ev in events
        if ev.ev == "qnn_open" and str(ev.fields.get("htp_shared", "")) == "off"
    }
    agg: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(lambda: {"run": 0.0, "bnd": 0.0})
    first_ts: Dict[Tuple[str, str], Optional[float]] = {}
    for ev in events:
        if ev.ev != "qnn_stat":
            continue
        key = (str(ev.fields.get("sg", "?")), str(ev.fields.get("role", "-")))
        run_ms = safe_float(ev.fields.get("run_ms"))
        bnd_ms = safe_float(ev.fields.get("bnd_ms"))
        if run_ms is not None and bnd_ms is not None:
            agg[key]["run"] += run_ms
            agg[key]["bnd"] += bnd_ms
            first_ts.setdefault(key, _ev_al(ev, alignment))
    hits: List[str] = []
    ft: Optional[float] = None
    for (sg, role), st in sorted(agg.items()):
        if st["run"] <= 0.0:
            continue
        total = st["run"] + st["bnd"]
        ratio = st["bnd"] / total if total > 0 else 0.0
        if (total >= 20.0 and ratio > 0.15) or (sg in htp_shared_off and st["bnd"] > 200.0):
            hits.append(f"{sg}({role}:{ratio * 100:.1f}%,bnd={st['bnd']:.0f}ms)")
            if ft is None:
                ft = first_ts.get((sg, role))
    if not hits:
        return None
    return Finding(
        id="QNN_BOUNDARY_OVERHEAD",
        severity="MED",
        title="QNN Host/Device Boundary Overhead",
        summary=f"{len(hits)} subgraph(s) spend >15% of runtime in host boundary overhead (or >200 ms without htp_shared).",
        evidence=", ".join(hits[:6]),
        suggestion="Enable QnnHtpShared zero-copy buffers and verify big-core CPU scheduling during RPC boundary marshal/unmarshal.",
        count=len(hits),
        first_t_ms=ft,
    )


def _rule_thermal_throttle_inflection(
    power_points: Sequence[Any], events: Sequence[Any], alignment: Any
) -> Optional[Finding]:
    reasons: List[str] = []
    first_t: Optional[float] = None

    high_os = [p for p in power_points if p.therm_os is not None and p.therm_os >= 2]
    if not high_os:
        ev_os = [
            ev
            for ev in events
            if ev.ev == "thermal" and (safe_int(ev.fields.get("os")) or 0) >= 2
        ]
        if ev_os:
            reasons.append(f"thermal_status>={max(safe_int(ev.fields.get('os')) or 0 for ev in ev_os)}")
            first_t = _ev_al(ev_os[0], alignment)
    else:
        max_os = max(p.therm_os for p in high_os if p.therm_os is not None)
        reasons.append(f"thermal_status={max_os}")
        first_t = high_os[0].aligned_t_ms

    hot_bat = [p for p in power_points if p.bat_c is not None and p.bat_c >= 39.5]
    if hot_bat:
        reasons.append(f"bat_c_max={max(p.bat_c for p in hot_bat if p.bat_c is not None):.1f}C")
        if first_t is None:
            first_t = hot_bat[0].aligned_t_ms

    # Restrict CPU/GPU frequency drop check strictly to active workload windows.
    active_ts = [
        _ev_al(ev, alignment)
        for ev in events
        if ev.t_ms is not None
        and ev.ev in (
            "seg_start", "seg_end", "lm_prefill", "lm_win", "dit_win", "npu_dec_push",
            "qnn_stat", "tts_req", "stage", "span",
        )
    ]
    active_ts_f = [t for t in active_ts if t is not None]
    if not active_ts_f:
        active_ts_f = [
            t
            for ev in events
            if ev.t_ms is not None
            and ev.ev in ("coreml_open", "coreml_stat")
            and (t := _ev_al(ev, alignment)) is not None
        ]
    if active_ts_f and (alignment is None or getattr(alignment, "precise_attribution", True)):
        a_start, a_end = min(active_ts_f), max(active_ts_f)
        active_pts = [p for p in power_points if a_start <= p.aligned_t_ms <= a_end]
    else:
        active_pts = list(power_points)

    if len(active_pts) >= 12:
        third = len(active_pts) // 3
        for pol in sorted({k for p in active_pts for k in p.cpu_mhz}):
            early = [p.cpu_mhz[pol] for p in active_pts[:third] if pol in p.cpu_mhz and p.cpu_mhz[pol] > 0]
            late = [p.cpu_mhz[pol] for p in active_pts[-third:] if pol in p.cpu_mhz and p.cpu_mhz[pol] > 0]
            if early and late:
                e_p90 = sorted(early)[int(0.9 * (len(early) - 1))]
                l_p90 = sorted(late)[int(0.9 * (len(late) - 1))]
                if e_p90 > 0 and (e_p90 - l_p90) / e_p90 > 0.20:
                    reasons.append(f"{pol}_drop={100 * (e_p90 - l_p90) / e_p90:.0f}%")
                    break
        gpu_early = [p.gpu_mhz for p in active_pts[:third] if p.gpu_mhz is not None and p.gpu_mhz > 0]
        gpu_late = [p.gpu_mhz for p in active_pts[-third:] if p.gpu_mhz is not None and p.gpu_mhz > 0]
        if gpu_early and gpu_late:
            eg, lg = max(gpu_early), max(gpu_late)
            if eg > 0 and (eg - lg) / eg > 0.20:
                reasons.append(f"gpu_drop={100 * (eg - lg) / eg:.0f}%")

    if not reasons:
        return None
    sev = "HIGH" if any("thermal_status" in r or "bat_c_max" in r for r in reasons) else "MED"
    return Finding(
        id="THERMAL_THROTTLE_INFLECTION",
        severity=sev,
        title="Thermal Throttling Inflection Detected",
        summary="Thermal limit or >20% active frequency drop observed during run.",
        evidence=", ".join(reasons),
        suggestion="Reduce sustained peak wattage or trigger gentler duty-cycling before hitting the thermal inflection knee.",
        count=len(reasons),
        first_t_ms=first_t,
    )


def _rule_cpu_affinity_mismatch(samples: Sequence[Any], device_meta: Dict[str, Any]) -> Optional[Finding]:
    # Treat ONLY the lowest-max-freq cluster (`policy0`) as little cores (exclude mid-cores!).
    little_max_cpu = 1  # policy0 fallback: CPUs 0..1 on modern tri-cluster or 0..3
    clusters = device_meta.get("cpu_clusters")
    if isinstance(clusters, dict) and clusters:
        pol_max: List[Tuple[int, int, str]] = []
        for pol, info in clusters.items():
            if not isinstance(info, dict):
                continue
            mf = safe_int(info.get("max"))
            cpus_s = str(info.get("cpus", "")).strip()
            cpu_ids = [
                safe_int(x)
                for x in re.split(r"[,\s]+", cpus_s)
                if safe_int(x) is not None
            ]
            if mf is not None and cpu_ids:
                pol_max.append((mf, max(cpu_ids), pol))  # type: ignore[arg-type]
        if pol_max:
            pol_max.sort(key=lambda t: t[0])
            little_max_cpu = pol_max[0][1]
    else:
        all_pols = sorted(
            {
                int(k.replace("policy", ""))
                for sp in samples
                for k in getattr(sp, "cpufreq_khz", {})
                if k.startswith("policy") and k.replace("policy", "").isdigit()
            }
        )
        if len(all_pols) >= 2:
            little_max_cpu = all_pols[1] - 1

    thread_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "little": 0})
    for sp in samples:
        for th in getattr(sp, "threads", ()):
            c = th.comm.lower()
            if not any(tok in c for tok in ("bellbird", "voice", "music", "dit", "vocoder", "qnn")):
                continue
            if th.pcpu > 40.0:
                thread_stats[th.comm]["total"] += 1
                if th.psr <= little_max_cpu:
                    thread_stats[th.comm]["little"] += 1

    hits: List[str] = []
    for comm, st in sorted(thread_stats.items()):
        if st["total"] >= 3 and st["little"] / st["total"] > 0.80:
            pct = 100.0 * st["little"] / st["total"]
            hits.append(f"{comm}({pct:.0f}%_on_little,n={st['total']})")
    if not hits:
        return None
    return Finding(
        id="CPU_AFFINITY_MISMATCH",
        severity="MED",
        title="Hot Engine Thread Stuck on Little Cores",
        summary=f"{len(hits)} hot engine thread(s) (>40% CPU) ran >80% of samples on little cluster (cpu<={little_max_cpu}).",
        evidence=", ".join(hits[:6]),
        suggestion="Apply ADPF PerformanceHintSession or affinity hints for latency-critical engine threads.",
        count=len(hits),
    )


def _detect_big_cluster(
    samples: Sequence[Any], device_meta: Dict[str, Any]
) -> Tuple[Optional[str], Set[int]]:
    """Detect the highest-frequency big/prime CPU cluster generically across SoC topologies."""
    clusters = device_meta.get("cpu_clusters")
    if isinstance(clusters, dict) and clusters:
        ranked: List[Tuple[int, str, Set[int]]] = []
        for pol, info in clusters.items():
            if not isinstance(info, dict):
                continue
            mf = safe_int(info.get("max"))
            cpus_s = str(info.get("cpus", "")).strip()
            cpu_ids = {
                int(x) for x in re.split(r"[,\s]+", cpus_s) if x.isdigit()
            }
            if mf is not None and cpu_ids:
                ranked.append((mf, pol, cpu_ids))
        if len(ranked) >= 2:
            ranked.sort(key=lambda t: t[0])
            top_mf, top_pol, top_cpus = ranked[-1]
            return (top_pol, top_cpus)

    pol_nums = sorted(
        {
            int(k.replace("policy", ""))
            for sp in samples
            for k in getattr(sp, "cpufreq_khz", {})
            if k.startswith("policy") and k.replace("policy", "").isdigit()
        }
    )
    if len(pol_nums) >= 2:
        top_n = pol_nums[-1]
        max_psr = max(
            (th.psr for sp in samples for th in getattr(sp, "threads", ())),
            default=top_n + 1,
        )
        return (f"policy{top_n}", set(range(top_n, max(top_n + 1, max_psr + 1))))
    if len(pol_nums) == 1 and pol_nums[0] > 0:
        top_n = pol_nums[0]
        return (f"policy{top_n}", set(range(top_n, top_n + 2)))
    return (None, {6, 7})


def _rule_bnd_spike_big_core_drop(
    events: Sequence[Any], samples: Sequence[Any], device_meta: Dict[str, Any], alignment: Any
) -> Optional[Finding]:
    """Require actual contemporaneous big-core clock drop on an aligned timeline (model/SoC-agnostic)."""
    if alignment is not None and not getattr(alignment, "precise_attribution", True):
        return None

    qnn_rows: List[Tuple[float, str, float]] = []
    for ev in events:
        if ev.ev != "qnn_stat" or ev.t_ms is None:
            continue
        sg = str(ev.fields.get("sg", ""))
        run_ms = safe_float(ev.fields.get("run_ms"))
        bnd_ms = safe_float(ev.fields.get("bnd_ms"))
        if run_ms is None or bnd_ms is None or run_ms <= 5.0:
            continue
        t_al = _ev_al(ev, alignment)
        if t_al is not None:
            qnn_rows.append((t_al, sg, bnd_ms / run_ms))

    if len(qnn_rows) < 20:
        return None

    big_pol, _ = _detect_big_cluster(samples, device_meta)
    if not big_pol:
        return None

    all_big_f = [sp.cpufreq_khz[big_pol] for sp in samples if big_pol in sp.cpufreq_khz]
    if not all_big_f:
        return None
    max_big = max(all_big_f)
    drop_thresh = max_big * 0.65

    def _big_khz_at(t_al: float) -> Optional[float]:
        best_d = 1500.0
        best_f: Optional[float] = None
        for sp in samples:
            f = sp.cpufreq_khz.get(big_pol)
            if f is None:
                continue
            d = abs(_sp_al(sp, alignment) - t_al)
            if d < best_d:
                best_d = d
                best_f = float(f)
        return best_f

    low_clk_ratios: List[float] = []
    high_clk_ratios: List[float] = []
    first_t: Optional[float] = None
    for t_al, _sg, ratio in qnn_rows:
        f = _big_khz_at(t_al)
        if f is None:
            continue
        if f <= drop_thresh:
            low_clk_ratios.append(ratio)
            if first_t is None:
                first_t = t_al
        else:
            high_clk_ratios.append(ratio)

    if len(high_clk_ratios) < 5 or len(low_clk_ratios) < 5:
        return None
    base_med = statistics.median(high_clk_ratios)
    drop_med = statistics.median(low_clk_ratios)
    if base_med <= 0:
        return None
    spike = drop_med / base_med
    if spike <= 2.5:
        return None

    return Finding(
        id="BND_SPIKE_BIG_CORE_DROP",
        severity="HIGH",
        title="QNN Boundary Spike Coupled With Big-Core Frequency Drop",
        summary=f"QNN bnd_ms/run_ms surged {spike:.2f}x during big-core ({big_pol}) clock drops.",
        evidence=(
            f"{big_pol}<={drop_thresh / 1000:.0f}MHz: bnd/run median {drop_med * 100:.2f}% "
            f"vs {base_med * 100:.2f}% ({spike:.2f}x, n_low={len(low_clk_ratios)}, n_high={len(high_clk_ratios)})"
        ),
        suggestion="Avoid Sustained/low-perf hints that drop big-core clocks below RPC boundary efficiency knee; keep host marshal threads boosted.",
        count=1,
        first_t_ms=first_t,
    )


def _rule_ui_raster_big_core_hog(
    samples: Sequence[Any], device_meta: Dict[str, Any], alignment: Any
) -> Optional[Finding]:
    _, big_cpus = _detect_big_cluster(samples, device_meta)
    hits: Dict[str, List[float]] = defaultdict(list)
    hit_sample_times: Set[float] = set()
    first_t: Optional[float] = None
    for sp in samples:
        sp_t = _sp_al(sp, alignment)
        for th in getattr(sp, "threads", ()):
            if th.comm in ("1.raster", "RenderThread") and th.pcpu > 15.0 and th.psr in big_cpus:
                hits[f"{th.comm}@cpu{th.psr}"].append(th.pcpu)
                hit_sample_times.add(sp_t)
                if first_t is None:
                    first_t = sp_t
    total_hits = len(hit_sample_times)
    # Require >= 3 distinct sample timestamps to ignore transient spikes even in short runs.
    if total_hits < 3:
        return None
    peak_cpu = max(max(v) for v in hits.values())
    summary_items = [
        f"{k}:n={len(v)},avg={statistics.mean(v):.1f}%,max={max(v):.1f}%"
        for k, v in sorted(hits.items(), key=lambda kv: -len(kv[1]))[:4]
    ]
    return Finding(
        id="UI_RASTER_BIG_CORE_HOG",
        severity="MED",
        title="UI Raster/RenderThread Hogging Big/Prime Cores",
        summary=f"UI render threads exceeded 15% CPU on big/prime cores in {total_hits} sample(s) (peak {peak_cpu:.1f}%).",
        evidence=", ".join(summary_items),
        suggestion="Throttle decorative waveform/animation frame rate during synthesis so Flutter raster stays off prime CPU cores.",
        count=total_hits,
        first_t_ms=first_t,
    )


def _rule_qnn_shmem_mapping_8003(
    alerts: Sequence[Any], active_pid: Optional[int] = None
) -> Optional[Finding]:
    """Emit strictly Zero-PII structured codes/counts — NEVER raw logcat text."""
    hits = [al for al in alerts if al.kind == "shmem_8003"]
    if not hits:
        return None
    codes = sorted({(getattr(al, "code", "") or "QNN_8003") for al in hits})
    has_active = any(active_pid is not None and al.pid == active_pid for al in hits)
    has_external = any(al.pid is not None and (active_pid is None or al.pid != active_pid) for al in hits)
    if has_active and has_external:
        source = "mixed"
    elif has_active:
        source = "active_pid"
    elif has_external:
        source = "external_pid"
    else:
        source = "unknown"
    return Finding(
        id="QNN_SHMEM_MAPPING_8003",
        severity="HIGH",
        title="QNN Shared-Memory Mapping Failure (Error 8003)",
        summary=f"Observed {len(hits)} QNN error 8003 / QNN_MEM_ERROR_MAPPING failure(s) in logcat.",
        evidence=f"code={','.join(codes)} count={len(hits)} source={source}",
        suggestion="Check cross-CDSP domain ION/dmabuf handle registration (e.g. domain 3 vs domain 11) and disable incompatible shared buffer reuse.",
        count=len(hits),
    )


def _rule_charging_power_invalid(power_cal: Any) -> Optional[Finding]:
    if power_cal.power_valid:
        return None
    reason = power_cal.invalid_reason or "unknown"
    if reason == "charging_active":
        summary = f"USB charging active ({power_cal.charging_samples}/{power_cal.total_samples} samples); Watts/Joules invalidated."
        suggestion = "Unplug USB cable and capture over Wireless ADB or on-device Diagnostics for accurate battery power."
    else:
        summary = "Battery current sensor unavailable; Watts/Joules cannot be integrated."
        suggestion = "Verify batteryproperties service or /sys/class/power_supply/battery/current_now readability on this device."
    return Finding(
        id="CHARGING_POWER_INVALID",
        severity="WARN",
        title="Power / Energy Measurement Unavailable or Contaminated",
        summary=summary,
        evidence=f"invalid_reason={reason}, charging={power_cal.charging_samples}, total_samples={power_cal.total_samples}",
        suggestion=suggestion,
        count=1,
    )


def evaluate_all_rules(
    *,
    events: Sequence[Any],
    samples: Sequence[Any],
    power_points: Sequence[Any],
    power_cal: Any,
    alerts: Sequence[Any],
    device_meta: Dict[str, Any],
    alignment: Any,
    active_pid: Optional[int] = None,
) -> List[Finding]:
    """Run all 15 automated diagnostic rules and sort by severity."""
    checks = [
        _rule_run_opts_flapping(events, alignment),
        _rule_npu_idle_bubble(events, alignment),
        _rule_audio_underrun_or_gap(events, alerts, alignment),
        _rule_silent_cpu_fallback(events, device_meta, alignment),
        _rule_qnn_feature_degraded(events, device_meta, alignment),
        _rule_thermal_policy_mismatch(events, power_points, device_meta, alignment),
        _rule_cold_start_htp_stall(events, alignment),
        _rule_hetero_contention(events, power_points, power_cal.power_valid, alignment),
        _rule_qnn_boundary_overhead(events, alignment),
        _rule_thermal_throttle_inflection(power_points, events, alignment),
        _rule_cpu_affinity_mismatch(samples, device_meta),
        _rule_bnd_spike_big_core_drop(events, samples, device_meta, alignment),
        _rule_ui_raster_big_core_hog(samples, device_meta, alignment),
        _rule_qnn_shmem_mapping_8003(alerts, active_pid=active_pid),
        _rule_charging_power_invalid(power_cal),
    ]
    sev_rank = {"HIGH": 0, "MED": 1, "LOW": 2, "WARN": 3}
    findings = [f for f in checks if f is not None]
    findings.sort(key=lambda f: (sev_rank.get(f.severity, 9), f.id))
    return findings
