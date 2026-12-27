"""Hardware power calibration and trapezoidal energy (Watts / Joules) integrator."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import statistics
from typing import Dict, List, Optional, Sequence, Tuple


# Android BatteryManager status constants.
BATTERY_STATUS_CHARGING = 2
BATTERY_STATUS_DISCHARGING = 3
BATTERY_STATUS_NOT_CHARGING = 4
BATTERY_STATUS_FULL = 5

# Nominal single-cell Li-ion fallback voltage if voltage_mv is missing.
NOMINAL_BATTERY_VOLTAGE_MV = 3850.0
# Current magnitude threshold differentiating microamps (µA) from milliamps (mA).
UA_THRESHOLD = 50_000.0
# Physical sanity cap for mobile device discharge power when inferring sysfs unit (mA vs uA).
MAX_PLAUSIBLE_PHONE_WATTS = 60.0
# Maximum gap allowed when interpolating boundary power for a window edge.
BOUNDARY_INTERP_MAX_GAP_MS = 2_500.0
# Maximum gap between consecutive samples integrated via trapezoid rule.
MAX_TRAPEZOID_GAP_MS = 5_000.0
# Minimum fraction of a window that must be covered by valid samples to report energy/power.
MIN_COVERAGE_FRACTION = 0.5

_HEX_WORD_RE = re.compile(r"\b([0-9a-fA-F]{8})\b")
_PARCEL_RE = re.compile(r"Parcel\((.+?)\)", re.S)


def _to_signed_32(word: int) -> int:
    word &= 0xFFFFFFFF
    return word - 0x100000000 if (word & 0x80000000) else word


def _to_signed_64(lo: int, hi: int) -> int:
    val = ((hi & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF)
    return val - 0x10000000000000000 if (val & 0x8000000000000000) else val


def unpack_batprop_parcel(text: str) -> Optional[int]:
    """Unpack signed current reading (µA) from `service call batteryproperties 1 i32 2`.

    Verifies Binder exception code `words[0] == 0`, non-null marker `words[2] == 1`,
    and rejects `0xffffffff` error and `0x80000000` (Integer.MIN_VALUE) sentinels.
    """
    m = _PARCEL_RE.search(text)
    body = m.group(1) if m else text
    # Strip ASCII preview sections enclosed in single quotes so hex inside quotes never leaks in.
    body = re.sub(r"'[^']*'", " ", body)
    # Strip byte-offset prefixes like `0x00000000:`.
    body = re.sub(r"0x[0-9a-fA-F]+:", " ", body)
    words = [int(h, 16) for h in _HEX_WORD_RE.findall(body)]
    if len(words) < 4:
        return None
    # words[0]: Binder exception code (0=OK)
    # words[1]: getProperty return status (0=OK; 0xffffffff / non-zero = error)
    # words[2]: BatteryProperty parcelable present flag (1=present)
    if words[0] != 0 or words[1] != 0 or words[2] != 1:
        return None
    lo = words[3]
    hi = words[4] if len(words) >= 5 else 0
    # Reject explicit error / Integer.MIN_VALUE sentinels.
    if lo == 0x80000000 and hi in (0x00000000, 0xFFFFFFFF):
        return None
    if len(words) >= 5 and words[4] == 0x80000000:
        return None
    # Reject int64 Long.MIN_VALUE sentinel.
    if lo == 0x00000000 and hi == 0x80000000:
        return None

    # Treat as signed 64-bit when word[4] is plausible sign extension (0 or 0xffffffff).
    if len(words) >= 6 and hi in (0x00000000, 0xFFFFFFFF):
        # Reject trailing non-zero error/sentinel if words[5] is neither 0 nor 0xffffffff
        # (standard BatteryProperty reply ends with 0xffffffff or 0x00000000).
        if words[5] not in (0x00000000, 0xFFFFFFFF):
            return None
        val64 = _to_signed_64(lo, hi)
        if abs(val64) <= 50_000_000:
            return val64
        # Handle OEM parcels that store a negative int32 with zeroed upper word (hi == 0).
        if hi == 0x00000000:
            val32 = _to_signed_32(lo)
            if val32 != -0x80000000 and abs(val32) <= 50_000_000:
                return val32
        return None

    val32 = _to_signed_32(lo)
    if val32 == -0x80000000 or abs(val32) > 50_000_000:
        return None
    return val32


@dataclass
class PowerCalibration:
    power_valid: bool
    invalid_reason: str  # "" | charging_active | no_current_sensor
    unit: str  # uA | mA | none
    polarity: int  # +1 | -1
    voltage_assumed: bool
    idle_w: float
    idle_n: int
    baseline_source: str  # pre_play | tail_quiescent | manual | none
    charging_samples: int
    total_samples: int
    discharging_samples: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "power_valid": self.power_valid,
            "invalid_reason": self.invalid_reason,
            "unit": self.unit,
            "polarity": self.polarity,
            "voltage_assumed": self.voltage_assumed,
            "idle_w": round(self.idle_w, 3),
            "idle_n": self.idle_n,
            "baseline_source": self.baseline_source,
            "charging_samples": self.charging_samples,
            "discharging_samples": self.discharging_samples,
            "total_samples": self.total_samples,
        }


@dataclass
class PowerPoint:
    aligned_t_ms: float
    watts: Optional[float]
    delta_w: Optional[float]
    current_a: Optional[float]
    voltage_mv: float
    bat_c: Optional[float]
    skin_c: Optional[float]
    therm_os: Optional[int]
    therm_hr: Optional[float]
    cpu_mhz: Dict[str, float]
    gpu_mhz: Optional[float]
    gpu_busy_pct: Optional[float]
    charging: bool
    mem_mb: Optional[float] = None
    direct_watt: bool = False


@dataclass
class EnergyStats:
    duration_s: float
    avg_w: Optional[float]
    peak_w: Optional[float]
    avg_net_w: Optional[float]
    total_j: Optional[float]
    net_j: Optional[float]
    sample_count: int
    coverage: float = 0.0
    power_valid: bool = True
    skin_c_max: Optional[float] = None
    bat_c_max: Optional[float] = None
    mem_mb_peak: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        def _r(v: Optional[float], n: int) -> Optional[float]:
            return round(v, n) if (v is not None and math.isfinite(v)) else None

        out: Dict[str, object] = {
            "duration_s": round(self.duration_s, 3),
            "coverage": round(self.coverage, 3),
            "power_valid": self.power_valid,
            "avg_w": _r(self.avg_w, 3),
            "peak_w": _r(self.peak_w, 3),
            "avg_net_w": _r(self.avg_net_w, 3),
            "total_j": _r(self.total_j, 2),
            "net_j": _r(self.net_j, 2),
            "sample_count": self.sample_count,
            "skin_c_max": _r(self.skin_c_max, 1),
            "bat_c_max": _r(self.bat_c_max, 1),
        }
        if self.mem_mb_peak is not None:
            out["mem_mb_peak"] = _r(self.mem_mb_peak, 1)
        return out


def _is_charging_sample(sp: object) -> bool:
    chg = getattr(sp, "charging", None)
    if chg is True:
        return True
    status = getattr(sp, "battery_status", None)
    return status in (BATTERY_STATUS_CHARGING, BATTERY_STATUS_FULL)


def _is_discharging_sample(sp: object) -> bool:
    chg = getattr(sp, "charging", None)
    if chg is False:
        return True
    status = getattr(sp, "battery_status", None)
    return status in (BATTERY_STATUS_DISCHARGING, BATTERY_STATUS_NOT_CHARGING)


def _calibrate_source_group(
    group_samples: Sequence[object],
    hint: Optional[str],
    voltage_vals: Sequence[float],
) -> Tuple[str, float, int]:
    """Calibrate (unit, scale, polarity) independently for one sensor source group."""
    raws = [
        float(sp.current_raw)
        for sp in group_samples
        if getattr(sp, "current_raw", None) is not None and math.isfinite(float(sp.current_raw))
    ]
    if hint == "uA":
        unit, scale = "uA", 1e-6
    elif hint == "mA":
        unit, scale = "mA", 1e-3
    else:
        max_abs = max((abs(v) for v in raws), default=0.0)
        avg_v = (
            (statistics.median(voltage_vals) / 1000.0)
            if voltage_vals
            else (NOMINAL_BATTERY_VOLTAGE_MV / 1000.0)
        )
        if max_abs > UA_THRESHOLD or (max_abs * 1e-3 * avg_v) > MAX_PLAUSIBLE_PHONE_WATTS:
            unit, scale = "uA", 1e-6
        else:
            unit, scale = "mA", 1e-3

    dis_raws = [
        float(sp.current_raw)
        for sp in group_samples
        if getattr(sp, "current_raw", None) is not None
        and math.isfinite(float(sp.current_raw))
        and _is_discharging_sample(sp)
    ]
    ref = dis_raws if dis_raws else raws
    polarity = -1 if (ref and statistics.median(ref) < 0) else 1
    return (unit, scale, polarity)


def _opt_nonneg_float(val: object) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and f >= 0.0) else None


def _select_idle_baseline(
    raw_points: Sequence[PowerPoint],
    power_valid: bool,
    first_active_aligned_ms: Optional[float],
    manual_idle_w: Optional[float],
) -> Tuple[float, int, str]:
    if manual_idle_w is not None and math.isfinite(manual_idle_w) and manual_idle_w >= 0.0:
        return float(manual_idle_w), 0, "manual"
    if not power_valid:
        return 0.0, 0, "none"
    pre_idle = [
        p.watts
        for p in raw_points
        if p.watts is not None
        and first_active_aligned_ms is not None
        and p.aligned_t_ms < (first_active_aligned_ms - 500.0)
        and p.watts > 0.0
    ]
    if len(pre_idle) >= 3:
        return float(statistics.median(pre_idle)), len(pre_idle), "pre_play"
    pos_w = sorted(p.watts for p in raw_points if p.watts is not None and p.watts > 0.05)
    # Require validated quiescent cluster: at least k>=3 samples ALL < 2.5 W and
    # meaningfully below overall active median (never subtract flat workload as idle).
    k = max(3, len(pos_w) // 10)
    if (
        len(pos_w) >= 10
        and pos_w[k - 1] < 2.5
        and statistics.median(pos_w[:k]) < 0.7 * statistics.median(pos_w)
    ):
        return float(statistics.median(pos_w[:k])), k, "tail_quiescent"
    return 0.0, 0, "none"


def calibrate_and_build_power_series(
    samples: Sequence[object],
    alignment: object,
    first_active_aligned_ms: Optional[float] = None,
    manual_idle_w: Optional[float] = None,
) -> Tuple[List[PowerPoint], PowerCalibration]:
    """Detect current unit/polarity (or direct `soc_w` rail watts), check charging guard, estimate idle baseline."""
    total_n = len(samples)
    if total_n == 0:
        return [], PowerCalibration(
            power_valid=False,
            invalid_reason="no_current_sensor",
            unit="none",
            polarity=1,
            voltage_assumed=False,
            idle_w=0.0,
            idle_n=0,
            baseline_source="none",
            charging_samples=0,
            discharging_samples=0,
            total_samples=0,
        )

    charging_n = sum(1 for sp in samples if _is_charging_sample(sp))
    discharging_n = sum(1 for sp in samples if _is_discharging_sample(sp))
    raw_currents = [
        float(sp.current_raw)
        for sp in samples
        if getattr(sp, "current_raw", None) is not None and math.isfinite(float(sp.current_raw))
    ]
    raw_soc_watts = [
        w
        for sp in samples
        if (w := _opt_nonneg_float(getattr(sp, "soc_w", None))) is not None
    ]
    voltage_vals = [
        float(sp.voltage_mv)
        for sp in samples
        if getattr(sp, "voltage_mv", None) is not None
        and math.isfinite(float(sp.voltage_mv))
        and float(sp.voltage_mv) > 1000.0
    ]

    # Direct-watt PMU telemetry (e.g. AppleSMC `soc_w` rail power): unaffected by AC/charging state.
    if not raw_currents and raw_soc_watts:
        raw_points: List[PowerPoint] = []
        for sp in samples:
            t_aligned = alignment.sample_to_aligned_ms(sp.t_up_ms)
            v_mv = (
                float(sp.voltage_mv)
                if sp.voltage_mv and math.isfinite(float(sp.voltage_mv)) and sp.voltage_mv > 1000.0
                else NOMINAL_BATTERY_VOLTAGE_MV
            )
            w = _opt_nonneg_float(getattr(sp, "soc_w", None))
            raw_points.append(
                PowerPoint(
                    aligned_t_ms=t_aligned,
                    watts=w,
                    delta_w=None,
                    current_a=None,
                    voltage_mv=v_mv,
                    bat_c=sp.bat_c,
                    skin_c=sp.skin_c,
                    therm_os=sp.therm_os,
                    therm_hr=sp.therm_hr,
                    cpu_mhz={k: v / 1000.0 for k, v in sp.cpufreq_khz.items()},
                    gpu_mhz=sp.gpu_mhz,
                    gpu_busy_pct=sp.gpu_busy_pct,
                    charging=_is_charging_sample(sp),
                    mem_mb=_opt_nonneg_float(getattr(sp, "mem_mb", None)),
                    direct_watt=True,
                )
            )
        raw_points.sort(key=lambda p: p.aligned_t_ms)
        idle_w, idle_n, baseline_source = _select_idle_baseline(
            raw_points, True, first_active_aligned_ms, manual_idle_w
        )
        has_baseline = baseline_source != "none"
        for p in raw_points:
            p.delta_w = max(0.0, p.watts - idle_w) if (has_baseline and p.watts is not None) else None
        cal = PowerCalibration(
            power_valid=True,
            invalid_reason="",
            unit="W",
            polarity=1,
            voltage_assumed=False,
            idle_w=idle_w,
            idle_n=idle_n,
            baseline_source=baseline_source,
            charging_samples=charging_n,
            discharging_samples=discharging_n,
            total_samples=total_n,
        )
        return raw_points, cal

    if not raw_currents:
        points = [
            PowerPoint(
                aligned_t_ms=alignment.sample_to_aligned_ms(sp.t_up_ms),
                watts=None,
                delta_w=None,
                current_a=None,
                voltage_mv=float(sp.voltage_mv)
                if sp.voltage_mv and math.isfinite(float(sp.voltage_mv))
                else NOMINAL_BATTERY_VOLTAGE_MV,
                bat_c=sp.bat_c,
                skin_c=sp.skin_c,
                therm_os=sp.therm_os,
                therm_hr=sp.therm_hr,
                cpu_mhz={k: v / 1000.0 for k, v in sp.cpufreq_khz.items()},
                gpu_mhz=sp.gpu_mhz,
                gpu_busy_pct=sp.gpu_busy_pct,
                charging=_is_charging_sample(sp),
                mem_mb=_opt_nonneg_float(getattr(sp, "mem_mb", None)),
            )
            for sp in samples
        ]
        points.sort(key=lambda p: p.aligned_t_ms)
        return points, PowerCalibration(
            power_valid=False,
            invalid_reason="no_current_sensor",
            unit="none",
            polarity=1,
            voltage_assumed=not bool(voltage_vals),
            idle_w=0.0,
            idle_n=0,
            baseline_source="none",
            charging_samples=charging_n,
            discharging_samples=discharging_n,
            total_samples=total_n,
        )

    # Calibrate each current source group independently (`uA` Parcel vs `mA` vs inferred sysfs).
    groups: Dict[Optional[str], List[object]] = {}
    for sp in samples:
        if getattr(sp, "current_raw", None) is not None and math.isfinite(float(sp.current_raw)):
            h = getattr(sp, "current_unit_hint", None)
            groups.setdefault(h, []).append(sp)
    source_cal: Dict[Optional[str], Tuple[str, float, int]] = {
        h: _calibrate_source_group(g_sps, h, voltage_vals) for h, g_sps in groups.items()
    }
    # Summary unit/polarity reflects the dominant source group (or "mixed" if both uA and mA).
    dom_h = max(groups.keys(), key=lambda h: len(groups[h]))
    dom_unit, _dom_scale, polarity = source_cal[dom_h]
    distinct_units = {cal[0] for cal in source_cal.values()}
    unit = dom_unit if len(distinct_units) == 1 else "mixed"

    # Strict charging invalidation guard: ANY charging sample contaminates net Watts & Joules.
    is_charging_invalid = charging_n > 0
    invalid_reason = "charging_active" if is_charging_invalid else ""
    power_valid = not is_charging_invalid
    voltage_assumed = not bool(voltage_vals)

    raw_points = []
    for sp in samples:
        t_aligned = alignment.sample_to_aligned_ms(sp.t_up_ms)
        v_mv = (
            float(sp.voltage_mv)
            if sp.voltage_mv and math.isfinite(float(sp.voltage_mv)) and sp.voltage_mv > 1000.0
            else NOMINAL_BATTERY_VOLTAGE_MV
        )
        if sp.current_raw is not None and math.isfinite(float(sp.current_raw)):
            h = getattr(sp, "current_unit_hint", None)
            _u, s_scale, s_pol = source_cal[h]
            cur_a_val = max(0.0, float(sp.current_raw) * s_pol * s_scale)
            watts_val = cur_a_val * (v_mv / 1000.0)
            # Physical sanity bound: discard corrupt readings exceeding plausible phone wattage.
            if math.isfinite(watts_val) and watts_val <= MAX_PLAUSIBLE_PHONE_WATTS:
                cur_a: Optional[float] = cur_a_val
                watts: Optional[float] = watts_val
            else:
                cur_a = None
                watts = None
        else:
            # Missing reads stay None — NEVER fabricated as 0 W.
            cur_a = None
            watts = None
        raw_points.append(
            PowerPoint(
                aligned_t_ms=t_aligned,
                watts=watts,
                delta_w=None,
                current_a=cur_a,
                voltage_mv=v_mv,
                bat_c=sp.bat_c,
                skin_c=sp.skin_c,
                therm_os=sp.therm_os,
                therm_hr=sp.therm_hr,
                cpu_mhz={k: v / 1000.0 for k, v in sp.cpufreq_khz.items()},
                gpu_mhz=sp.gpu_mhz,
                gpu_busy_pct=sp.gpu_busy_pct,
                charging=_is_charging_sample(sp),
                mem_mb=_opt_nonneg_float(getattr(sp, "mem_mb", None)),
            )
        )
    raw_points.sort(key=lambda p: p.aligned_t_ms)

    idle_w, idle_n, baseline_source = _select_idle_baseline(
        raw_points, power_valid, first_active_aligned_ms, manual_idle_w
    )
    has_baseline = baseline_source != "none"
    for p in raw_points:
        if power_valid and has_baseline and p.watts is not None:
            p.delta_w = max(0.0, p.watts - idle_w)
        else:
            p.delta_w = None

    cal = PowerCalibration(
        power_valid=power_valid,
        invalid_reason=invalid_reason,
        unit=unit,
        polarity=polarity,
        voltage_assumed=voltage_assumed,
        idle_w=idle_w,
        idle_n=idle_n,
        baseline_source=baseline_source,
        charging_samples=charging_n,
        discharging_samples=discharging_n,
        total_samples=total_n,
    )
    return raw_points, cal


def _interp_val(
    t0: float, v0: float, t1: float, v1: float, t_ms: float
) -> float:
    span = t1 - t0
    if span <= 0.0:
        return v0
    frac = max(0.0, min(1.0, (t_ms - t0) / span))
    return v0 + frac * (v1 - v0)


def integrate_energy(
    points: Sequence[PowerPoint],
    t_start_ms: float,
    t_end_ms: float,
    power_valid: bool = True,
    has_baseline: bool = True,
    max_gap_ms: float = MAX_TRAPEZOID_GAP_MS,
    min_coverage: float = MIN_COVERAGE_FRACTION,
) -> EnergyStats:
    """Trapezoidal integration of Watts -> Joules over [t_start_ms, t_end_ms].

    Skips missing (`watts=None`) reads, caps trapezoid intervals at `max_gap_ms`,
    rejects charging windows, returns `None` when coverage < `min_coverage`, and
    leaves `avg_net_w`/`net_j` as `None` when `has_baseline` is False.
    """
    target_s = max(0.0, (t_end_ms - t_start_ms) / 1000.0)
    if target_s <= 0.0 or not points:
        return EnergyStats(
            duration_s=target_s,
            avg_w=None,
            peak_w=None,
            avg_net_w=None,
            total_j=None,
            net_j=None,
            sample_count=0,
            coverage=0.0,
            power_valid=False,
        )

    all_inside = [p for p in points if t_start_ms <= p.aligned_t_ms <= t_end_ms]
    skin_vals = [p.skin_c for p in all_inside if p.skin_c is not None]
    bat_vals = [p.bat_c for p in all_inside if p.bat_c is not None]
    mem_vals = [
        p.mem_mb
        for p in all_inside
        if p.mem_mb is not None and math.isfinite(p.mem_mb) and p.mem_mb >= 0.0
    ]
    skin_max = max(skin_vals) if skin_vals else None
    bat_max = max(bat_vals) if bat_vals else None
    mem_peak = max(mem_vals) if mem_vals else None

    if not power_valid or any(p.charging and not p.direct_watt for p in all_inside):
        return EnergyStats(
            duration_s=target_s,
            avg_w=None,
            peak_w=None,
            avg_net_w=None,
            total_j=None,
            net_j=None,
            sample_count=len(all_inside),
            coverage=0.0,
            power_valid=False,
            skin_c_max=skin_max,
            bat_c_max=bat_max,
            mem_mb_peak=mem_peak,
        )

    # Filter strictly to points with valid power readings.
    valid_pts = [p for p in points if p.watts is not None and math.isfinite(p.watts)]
    inside = [p for p in valid_pts if t_start_ms <= p.aligned_t_ms <= t_end_ms]
    before = [p for p in valid_pts if p.aligned_t_ms < t_start_ms]
    after = [p for p in valid_pts if p.aligned_t_ms > t_end_ms]

    knot_series: List[Tuple[float, float, Optional[float]]] = []
    if inside:
        if (
            before
            and (t_start_ms - before[-1].aligned_t_ms) <= BOUNDARY_INTERP_MAX_GAP_MS
            and (inside[0].aligned_t_ms - before[-1].aligned_t_ms) <= max_gap_ms
        ):
            p0, p1 = before[-1], inside[0]
            assert p0.watts is not None and p1.watts is not None
            w = _interp_val(p0.aligned_t_ms, p0.watts, p1.aligned_t_ms, p1.watts, t_start_ms)
            dw = (
                _interp_val(p0.aligned_t_ms, p0.delta_w, p1.aligned_t_ms, p1.delta_w, t_start_ms)
                if (has_baseline and p0.delta_w is not None and p1.delta_w is not None)
                else None
            )
            knot_series.append((t_start_ms, w, dw))
        for p in inside:
            assert p.watts is not None
            knot_series.append((p.aligned_t_ms, p.watts, p.delta_w if has_baseline else None))
        if (
            after
            and (after[0].aligned_t_ms - t_end_ms) <= BOUNDARY_INTERP_MAX_GAP_MS
            and (after[0].aligned_t_ms - inside[-1].aligned_t_ms) <= max_gap_ms
        ):
            p0, p1 = inside[-1], after[0]
            assert p0.watts is not None and p1.watts is not None
            w = _interp_val(p0.aligned_t_ms, p0.watts, p1.aligned_t_ms, p1.watts, t_end_ms)
            dw = (
                _interp_val(p0.aligned_t_ms, p0.delta_w, p1.aligned_t_ms, p1.delta_w, t_end_ms)
                if (has_baseline and p0.delta_w is not None and p1.delta_w is not None)
                else None
            )
            knot_series.append((t_end_ms, w, dw))
    elif before and after and (after[0].aligned_t_ms - before[-1].aligned_t_ms) <= max_gap_ms:
        p0, p1 = before[-1], after[0]
        assert p0.watts is not None and p1.watts is not None
        w0 = _interp_val(p0.aligned_t_ms, p0.watts, p1.aligned_t_ms, p1.watts, t_start_ms)
        w1 = _interp_val(p0.aligned_t_ms, p0.watts, p1.aligned_t_ms, p1.watts, t_end_ms)
        if has_baseline and p0.delta_w is not None and p1.delta_w is not None:
            dw0: Optional[float] = _interp_val(p0.aligned_t_ms, p0.delta_w, p1.aligned_t_ms, p1.delta_w, t_start_ms)
            dw1: Optional[float] = _interp_val(p0.aligned_t_ms, p0.delta_w, p1.aligned_t_ms, p1.delta_w, t_end_ms)
        else:
            dw0 = dw1 = None
        knot_series = [(t_start_ms, w0, dw0), (t_end_ms, w1, dw1)]

    # Never extrapolate a single sample across a window.
    if len(knot_series) < 2:
        return EnergyStats(
            duration_s=target_s,
            avg_w=None,
            peak_w=None,
            avg_net_w=None,
            total_j=None,
            net_j=None,
            sample_count=len(inside),
            coverage=0.0,
            power_valid=False,
            skin_c_max=skin_max,
            bat_c_max=bat_max,
            mem_mb_peak=mem_peak,
        )

    total_j = 0.0
    net_j = 0.0
    covered_s = 0.0
    net_covered_s = 0.0
    peak_w = 0.0
    for (t0, w0, dw0), (t1, w1, dw1) in zip(knot_series, knot_series[1:]):
        dt_ms = t1 - t0
        if dt_ms <= 0.0 or dt_ms > max_gap_ms:
            continue
        dt_s = dt_ms / 1000.0
        total_j += 0.5 * (w0 + w1) * dt_s
        covered_s += dt_s
        peak_w = max(peak_w, w0, w1)
        if has_baseline and dw0 is not None and dw1 is not None:
            net_j += 0.5 * (dw0 + dw1) * dt_s
            net_covered_s += dt_s

    coverage = min(1.0, covered_s / target_s) if target_s > 0.0 else 0.0
    if coverage < min_coverage or covered_s <= 0.0:
        return EnergyStats(
            duration_s=covered_s,
            avg_w=None,
            peak_w=None,
            avg_net_w=None,
            total_j=None,
            net_j=None,
            sample_count=len(inside),
            coverage=coverage,
            power_valid=False,
            skin_c_max=skin_max,
            bat_c_max=bat_max,
            mem_mb_peak=mem_peak,
        )

    avg_w = total_j / covered_s
    if has_baseline and net_covered_s > 0.0:
        avg_net_w: Optional[float] = net_j / net_covered_s
        out_net_j: Optional[float] = net_j
    else:
        avg_net_w = None
        out_net_j = None

    return EnergyStats(
        duration_s=covered_s,
        avg_w=avg_w,
        peak_w=peak_w,
        avg_net_w=avg_net_w,
        total_j=total_j,
        net_j=out_net_j,
        sample_count=len(inside),
        coverage=coverage,
        power_valid=True,
        skin_c_max=skin_max,
        bat_c_max=bat_max,
        mem_mb_peak=mem_peak,
    )
