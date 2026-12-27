"""Clock-domain alignment between L0 hardware samples and L1-L3 BellbirdPerf events.

Supports:
1. Sample `t_epoch_ms` anchor median (exact for all new `bellbird-prof capture` runs;
   collapses to `boottime_native` only when `|offset_ms| <= 1_000` ms).
2. Legacy `CLOCK_BOOTTIME` overlap when samples lack `t_epoch_ms` and medians agree
   within `60_000` ms.
3. Legacy `file_mtime_anchor` using `sys_samples.log` mtime + logcat `epoch_ms`
   (validated for span overlap; within ~1 ms on Xiaomi 15 `v5-prof-run-2`).
4. Honest degradation to `unaligned_mixed_clock` (`precise_attribution=False`) when
   neither sample `t_epoch_ms` nor file mtime anchor is available.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import statistics
from typing import Dict, List, Optional, Sequence, Tuple


# When sample t_epoch_ms anchors agree within 1 s, treat as native zero-offset CLOCK_BOOTTIME.
NATIVE_ZERO_TOL_MS = 1_000.0
# Without sample t_epoch_ms anchors, medians within 60 s indicate shared CLOCK_BOOTTIME.
LEGACY_BOOTTIME_MEDIAN_TOL_MS = 60_000.0
# Require aligned event span to overlap sample span (with tolerance) for file_mtime_anchor.
MTIME_OVERLAP_TOL_MS = 5_000.0
# Jump larger than 5 s between (ev.epoch_ms - ev.t_ms) deltas indicates device sleep/resume.
SLEEP_JUMP_THRESHOLD_MS = 5_000.0


@dataclass
class ClockAlignment:
    mode: str  # boottime_native | epoch_anchor | file_mtime_anchor | unaligned_mixed_clock | events_only | samples_only
    offset_ms: float  # t_up_ms = ev.t_ms + offset_ms
    origin_ms: float  # Canonical origin in aligned timeline (aligned_t_ms = 0 here)
    confidence: str  # high | medium | low | n/a
    anchor_count: int = 0
    precise_attribution: bool = True
    discontinuities: List[Dict[str, float]] = field(default_factory=list)
    note: str = ""

    def event_to_aligned_ms(self, ev_t_ms: float) -> float:
        return (ev_t_ms + self.offset_ms) - self.origin_ms

    def sample_to_aligned_ms(self, t_up_ms: float) -> float:
        return t_up_ms - self.origin_ms

    def event_to_sample_ms(self, ev_t_ms: float) -> float:
        return ev_t_ms + self.offset_ms

    def sample_to_event_ms(self, t_up_ms: float) -> float:
        return t_up_ms - self.offset_ms

    def to_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "offset_ms": round(self.offset_ms, 1),
            "origin_ms": round(self.origin_ms, 1),
            "confidence": self.confidence,
            "anchor_count": self.anchor_count,
            "precise_attribution": self.precise_attribution,
            "discontinuities": self.discontinuities,
            "note": self.note,
        }


def detect_discontinuities(events: Sequence[object]) -> List[Dict[str, float]]:
    """Detect sleep/resume jumps where wall epoch advances much faster than event t_ms."""
    out: List[Dict[str, float]] = []
    prev_ev = None
    prev_delta = None
    for ev in events:
        t_ms = getattr(ev, "t_ms", None)
        epoch_ms = getattr(ev, "epoch_ms", None)
        if t_ms is None or epoch_ms is None:
            continue
        delta = epoch_ms - t_ms
        if prev_delta is not None and prev_ev is not None:
            jump = delta - prev_delta
            if abs(jump) > SLEEP_JUMP_THRESHOLD_MS:
                out.append(
                    {
                        "from_t_ms": float(prev_ev.t_ms),
                        "to_t_ms": float(t_ms),
                        "sleep_gap_ms": round(float(jump), 1),
                    }
                )
        prev_ev = ev
        prev_delta = delta
    return out


def _ranges_overlap(
    a_min: float, a_max: float, b_min: float, b_max: float, tol_ms: float
) -> bool:
    return (a_max + tol_ms) >= b_min and (b_max + tol_ms) >= a_min


def _anchor_by_epoch(
    events: Sequence[object], samples: Sequence[object]
) -> Optional[Tuple[float, int]]:
    ev_diffs = [
        float(ev.t_ms) - float(ev.epoch_ms)
        for ev in events
        if getattr(ev, "t_ms", None) is not None and getattr(ev, "epoch_ms", None) is not None
    ]
    sp_diffs = [
        float(sp.t_up_ms) - float(sp.t_epoch_ms)
        for sp in samples
        if getattr(sp, "t_up_ms", None) is not None and getattr(sp, "t_epoch_ms", None) is not None
    ]
    if not ev_diffs or not sp_diffs:
        return None
    ev_med = statistics.median(ev_diffs)
    sp_med = statistics.median(sp_diffs)
    return (float(sp_med - ev_med), min(len(ev_diffs), len(sp_diffs)))


def _anchor_by_file_mtime(
    events: Sequence[object],
    sp_min: float,
    sp_max: float,
    sys_samples_mtime_ms: float,
) -> Optional[Tuple[float, int]]:
    ev_diffs = [
        float(ev.t_ms) - float(ev.epoch_ms)
        for ev in events
        if getattr(ev, "t_ms", None) is not None and getattr(ev, "epoch_ms", None) is not None
    ]
    if not ev_diffs:
        return None
    ev_med = float(statistics.median(ev_diffs))
    offset_ms = (sp_max - float(sys_samples_mtime_ms)) - ev_med
    return (offset_ms, len(ev_diffs))


def align_clocks(
    events: Sequence[object],
    samples: Sequence[object],
    aux_tid_times: Optional[Sequence[Tuple[int, float]]] = None,
    sys_samples_mtime_ms: Optional[float] = None,
) -> ClockAlignment:
    """Align L1-L3 events and L0 hardware samples onto a single millisecond timeline."""
    del aux_tid_times  # Single-TID ps -T birth anchors are intentionally disabled.
    ev_times = [float(ev.t_ms) for ev in events if getattr(ev, "t_ms", None) is not None]
    sp_times = [float(sp.t_up_ms) for sp in samples if getattr(sp, "t_up_ms", None) is not None]
    discontinuities = detect_discontinuities(events)

    if not ev_times and not sp_times:
        return ClockAlignment(
            mode="events_only",
            offset_ms=0.0,
            origin_ms=0.0,
            confidence="n/a",
            precise_attribution=False,
            note="No timestamped events or hardware samples.",
        )
    if not sp_times:
        return ClockAlignment(
            mode="events_only",
            offset_ms=0.0,
            origin_ms=min(ev_times),
            confidence="high",
            anchor_count=len(ev_times),
            precise_attribution=True,
            discontinuities=discontinuities,
            note="Single-stream event timeline (no external sys_samples.log).",
        )
    if not ev_times:
        return ClockAlignment(
            mode="samples_only",
            offset_ms=0.0,
            origin_ms=min(sp_times),
            confidence="high",
            anchor_count=len(sp_times),
            precise_attribution=True,
            note="Hardware samples only (no BellbirdPerf events).",
        )

    ev_min, ev_max = min(ev_times), max(ev_times)
    sp_min, sp_max = min(sp_times), max(sp_times)

    # 1. Reliable per-sample t_epoch_ms anchors (all new bellbird-prof captures).
    # Collapse to boottime_native (offset=0) ONLY when |offset_ms| <= 1,000 ms!
    epoch_res = _anchor_by_epoch(events, samples)
    if epoch_res is not None:
        offset_ms, count = epoch_res
        if abs(offset_ms) <= NATIVE_ZERO_TOL_MS:
            origin = min(ev_min, sp_min)
            return ClockAlignment(
                mode="boottime_native",
                offset_ms=0.0,
                origin_ms=origin,
                confidence="high",
                anchor_count=count,
                precise_attribution=True,
                discontinuities=discontinuities,
                note=f"Native CLOCK_BOOTTIME verified via epoch anchors (residual={offset_ms:.0f} ms).",
            )
        origin = min(ev_min + offset_ms, sp_min)
        return ClockAlignment(
            mode="epoch_anchor",
            offset_ms=offset_ms,
            origin_ms=origin,
            confidence="high",
            anchor_count=count,
            precise_attribution=True,
            discontinuities=discontinuities,
            note=f"Aligned via sample/logcat epoch anchor median (offset={offset_ms:.0f} ms).",
        )

    # 1b. In-stream `ev=hw_sample` samples share the exact `diagnostics::mono_ms()` clock as events.
    hw_event_pairs = {
        (float(ev.t_ms), getattr(ev, "epoch_ms", None))
        for ev in events
        if getattr(ev, "ev", None) == "hw_sample" and getattr(ev, "t_ms", None) is not None
    }
    valid_samples = [sp for sp in samples if getattr(sp, "t_up_ms", None) is not None]
    if hw_event_pairs and all(
        (float(sp.t_up_ms), getattr(sp, "t_epoch_ms", None)) in hw_event_pairs
        for sp in valid_samples
    ):
        return ClockAlignment(
            mode="boottime_native",
            offset_ms=0.0,
            origin_ms=min(ev_min, sp_min),
            confidence="high",
            anchor_count=len(sp_times),
            precise_attribution=True,
            discontinuities=discontinuities,
            note="In-stream ev=hw_sample timeline (shared diagnostics::mono_ms() clock; zero offset).",
        )

    # 2. Legacy captures lacking per-sample t_epoch_ms:
    # 2a. ALWAYS check reliable file mtime + logcat epoch anchor FIRST before any median shortcut!
    if sys_samples_mtime_ms is not None:
        mtime_res = _anchor_by_file_mtime(events, sp_min, sp_max, sys_samples_mtime_ms)
        if mtime_res is not None:
            offset_ms, count = mtime_res
            if _ranges_overlap(
                ev_min + offset_ms, ev_max + offset_ms, sp_min, sp_max, MTIME_OVERLAP_TOL_MS
            ):
                if abs(offset_ms) <= NATIVE_ZERO_TOL_MS:
                    origin = min(ev_min, sp_min)
                    return ClockAlignment(
                        mode="boottime_native",
                        offset_ms=0.0,
                        origin_ms=origin,
                        confidence="medium",
                        anchor_count=count,
                        precise_attribution=True,
                        discontinuities=discontinuities,
                        note=f"Legacy shared CLOCK_BOOTTIME verified via file mtime (residual={offset_ms:.0f} ms).",
                    )
                origin = min(ev_min + offset_ms, sp_min)
                return ClockAlignment(
                    mode="file_mtime_anchor",
                    offset_ms=offset_ms,
                    origin_ms=origin,
                    confidence="medium",
                    anchor_count=count,
                    precise_attribution=True,
                    discontinuities=discontinuities,
                    note=f"Legacy mixed-clock aligned via sys_samples.log mtime (offset={offset_ms:.0f} ms).",
                )

    # 2b. Single-stream / in-app CLOCK_BOOTTIME (no external epoch mismatch):
    # Only allow zero-offset shortcut when medians are close AND neither stream shows an unanchored shift.
    # Exclude Drop-flushed CoreML stat events from the median so a late batch cannot skew alignment,
    # while keeping periodic Android qnn_stat / litert_stat events intact for legacy long captures.
    has_logcat_epoch = any(getattr(ev, "epoch_ms", None) is not None for ev in events)
    ev_median_times = [
        float(ev.t_ms)
        for ev in events
        if getattr(ev, "t_ms", None) is not None
        and getattr(ev, "ev", None) != "coreml_stat"
    ] or ev_times
    median_diff = abs(statistics.median(sp_times) - statistics.median(ev_median_times))
    if not has_logcat_epoch and median_diff <= LEGACY_BOOTTIME_MEDIAN_TOL_MS:
        origin = min(ev_min, sp_min)
        return ClockAlignment(
            mode="boottime_native",
            offset_ms=0.0,
            origin_ms=origin,
            confidence="medium",
            anchor_count=min(len(ev_times), len(sp_times)),
            precise_attribution=True,
            discontinuities=discontinuities,
            note="Shared CLOCK_BOOTTIME timeline (same-clock streams; zero offset).",
        )
    if has_logcat_epoch and median_diff <= NATIVE_ZERO_TOL_MS:
        origin = min(ev_min, sp_min)
        return ClockAlignment(
            mode="boottime_native",
            offset_ms=0.0,
            origin_ms=origin,
            confidence="medium",
            anchor_count=min(len(ev_times), len(sp_times)),
            precise_attribution=True,
            discontinuities=discontinuities,
            note="Legacy shared CLOCK_BOOTTIME (medians within 1 s; zero offset).",
        )

    # 3. Honest fallback: unaligned/ambiguous clock; disable per-segment power/frequency attribution.
    return ClockAlignment(
        mode="unaligned_mixed_clock",
        offset_ms=0.0,
        origin_ms=sp_min,
        confidence="low",
        anchor_count=0,
        precise_attribution=False,
        discontinuities=discontinuities,
        note="Ambiguous or mixed clocks without per-sample t_epoch_ms or overlapping file mtime anchor; per-segment attribution disabled.",
    )
