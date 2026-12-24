"""Cross-version / cross-model / cross-device A/B regression & subgraph diff."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from .parser import safe_float


def _delta_pct(base: Optional[float], cand: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    b = safe_float(base)
    c = safe_float(cand)
    if b is None or c is None:
        return (None, None)
    diff = c - b
    pct = (100.0 * diff / b) if b != 0 else None
    return (round(diff, 3), round(pct, 1) if pct is not None else None)


def _fmt_delta(base: Any, cand: Any, unit: str = "", prec: int = 2) -> str:
    b = safe_float(base)
    c = safe_float(cand)
    if b is None or c is None:
        return f"{b if b is not None else '-'} → {c if c is not None else '-'}"
    diff = c - b
    pct = f" ({diff / b * 100:+.1f}%)" if b != 0 else ""
    return f"{b:.{prec}f}{unit} → {c:.{prec}f}{unit} [{diff:+.{prec}f}{unit}{pct}]"


def load_summary_input(path: str, analyzer_fn: Any) -> Dict[str, Any]:
    """Accept either an existing `summary.json` or any raw profiler input."""
    if os.path.isfile(path) and path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "kpis" in data and "qnn_subgraphs" in data:
            return data
    return analyzer_fn(path)


def compare_summaries(base: Dict[str, Any], cand: Dict[str, Any]) -> Dict[str, Any]:
    """Compute structured A/B diff across KPIs, rules, stages, and `(sg, role)` QNN subgraphs."""
    kpi_keys = [
        "ttfa_ms",
        "first_chunk_ms",
        "rtf",
        "total_wall_ms",
        "avg_w",
        "peak_w",
        "avg_net_w",
        "net_j",
        "total_j",
        "skin_c_max",
        "bat_c_max",
        "gaps",
        "underruns",
    ]
    kpi_diff: Dict[str, Any] = {}
    for k in kpi_keys:
        bv = base.get("kpis", {}).get(k)
        cv = cand.get("kpis", {}).get(k)
        d, pct = _delta_pct(bv, cv)
        kpi_diff[k] = {"base": bv, "cand": cv, "delta": d, "pct": pct}

    base_rules = {f["id"] for f in base.get("findings", []) if "id" in f}
    cand_rules = {f["id"] for f in cand.get("findings", []) if "id" in f}
    removed = base_rules - cand_rules
    cand_obs_raw = cand.get("observable_rules")
    if isinstance(cand_obs_raw, list):
        cand_obs = set(cand_obs_raw)
        fixed_rules = sorted(removed & cand_obs)
        unobserved_rules = sorted(removed - cand_obs)
    else:
        # Missing observable_rules is treated conservatively: never claim unverified fixes.
        fixed_rules = []
        unobserved_rules = sorted(removed)

    # Stages diff.
    all_stages = sorted(set(base.get("stages", {})) | set(cand.get("stages", {})))
    stage_diff: List[Dict[str, Any]] = []
    for st in all_stages:
        b_st = base.get("stages", {}).get(st, {})
        c_st = cand.get("stages", {}).get(st, {})
        bw = b_st.get("wall_ms")
        cw = c_st.get("wall_ms")
        bj = b_st.get("net_j")
        cj = c_st.get("net_j")
        dw, pw = _delta_pct(bw, cw)
        dj, pj = _delta_pct(bj, cj)
        stage_diff.append(
            {
                "stage": st,
                "base_wall_ms": bw,
                "cand_wall_ms": cw,
                "delta_wall_ms": dw,
                "pct_wall": pw,
                "base_net_j": bj,
                "cand_net_j": cj,
                "delta_net_j": dj,
                "pct_net_j": pj,
            }
        )

    # QNN subgraphs diff keyed strictly by (sg, role).
    b_qnn = {(r.get("sg", "?"), r.get("role", "-")): r for r in base.get("qnn_subgraphs", [])}
    c_qnn = {(r.get("sg", "?"), r.get("role", "-")): r for r in cand.get("qnn_subgraphs", [])}
    qnn_diff: List[Dict[str, Any]] = []
    for sg, role in sorted(set(b_qnn) | set(c_qnn)):
        br = b_qnn.get((sg, role), {})
        cr = c_qnn.get((sg, role), {})
        b_avg = br.get("avg_ms_per_call")
        c_avg = cr.get("avg_ms_per_call")
        d_avg, p_avg = _delta_pct(b_avg, c_avg)
        regression = bool(p_avg is not None and p_avg > 10.0)
        qnn_diff.append(
            {
                "sg": sg,
                "role": role,
                "base_avg_ms": b_avg,
                "cand_avg_ms": c_avg,
                "delta_avg_ms": d_avg,
                "pct_avg": p_avg,
                "base_bnd_pct": br.get("bnd_pct"),
                "cand_bnd_pct": cr.get("bnd_pct"),
                "base_ovr": br.get("ovr"),
                "cand_ovr": cr.get("ovr"),
                "base_vtcm_mb": br.get("vtcm_mb"),
                "cand_vtcm_mb": cr.get("vtcm_mb"),
                "base_htp_shared": br.get("htp_shared"),
                "cand_htp_shared": cr.get("htp_shared"),
                "regression": regression,
            }
        )

    return {
        "base_label": base.get("input_label", "base"),
        "cand_label": cand.get("input_label", "cand"),
        "base_soc": base.get("device_meta", {}).get("soc", "unknown"),
        "cand_soc": cand.get("device_meta", {}).get("soc", "unknown"),
        "kpis": kpi_diff,
        "findings": {
            "fixed": fixed_rules,
            "unobserved": unobserved_rules,
            "new": sorted(cand_rules - base_rules),
            "persisting": sorted(base_rules & cand_rules),
        },
        "stages": stage_diff,
        "qnn_subgraphs": qnn_diff,
    }


def render_compare_markdown(diff: Dict[str, Any]) -> str:
    lines = [
        "# Bellbird Profile A/B Comparison Report",
        "",
        f"- **Base**: `{diff['base_label']}` (SoC: `{diff['base_soc']}`)",
        f"- **Cand**: `{diff['cand_label']}` (SoC: `{diff['cand_soc']}`)",
        "",
        "## 1. Headline KPIs",
        "",
        "| Metric | Base → Cand [Delta] |",
        "| :--- | :--- |",
    ]
    units = {
        "ttfa_ms": (" ms", 0),
        "first_chunk_ms": (" ms", 0),
        "rtf": ("", 3),
        "total_wall_ms": (" ms", 0),
        "avg_w": (" W", 2),
        "peak_w": (" W", 2),
        "avg_net_w": (" W", 2),
        "net_j": (" J", 1),
        "total_j": (" J", 1),
        "skin_c_max": (" °C", 1),
        "bat_c_max": (" °C", 1),
        "gaps": ("", 0),
        "underruns": ("", 0),
    }
    for k, entry in diff["kpis"].items():
        u, p = units.get(k, ("", 2))
        lines.append(f"| `{k}` | {_fmt_delta(entry['base'], entry['cand'], u, p)} |")

    lines.extend(
        [
            "",
            "## 2. Diagnostic Rules Diff",
            "",
            f"- **Fixed** ({len(diff['findings']['fixed'])}): {', '.join(diff['findings']['fixed']) or 'none'}",
            f"- **Unobserved** ({len(diff['findings'].get('unobserved', []))}): {', '.join(diff['findings'].get('unobserved', [])) or 'none'}",
            f"- **New** ({len(diff['findings']['new'])}): {', '.join(diff['findings']['new']) or 'none'}",
            f"- **Persisting** ({len(diff['findings']['persisting'])}): {', '.join(diff['findings']['persisting']) or 'none'}",
            "",
            "## 3. Pipeline Stages Diff",
            "",
            "| Stage | Wall ms (Base → Cand) | Net J (Base → Cand) |",
            "| :--- | :--- | :--- |",
        ]
    )
    for row in diff["stages"]:
        lines.append(
            f"| `{row['stage']}` | {_fmt_delta(row['base_wall_ms'], row['cand_wall_ms'], ' ms', 1)} | "
            f"{_fmt_delta(row['base_net_j'], row['cand_net_j'], ' J', 1)} |"
        )

    lines.extend(
        [
            "",
            "## 4. QNN Subgraphs Diff",
            "",
            "| Subgraph | Role | avg ms/call | bnd % | ovr | vtcm | shared | flag |",
            "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in diff["qnn_subgraphs"]:
        flag = "REGRESSION" if row["regression"] else ""
        lines.append(
            f"| `{row['sg']}` | {row.get('role', '-')} | {_fmt_delta(row['base_avg_ms'], row['cand_avg_ms'], ' ms', 2)} | "
            f"{row['base_bnd_pct']}→{row['cand_bnd_pct']} | {row['base_ovr']}→{row['cand_ovr']} | "
            f"{row['base_vtcm_mb']}→{row['cand_vtcm_mb']} | {row['base_htp_shared']}→{row['cand_htp_shared']} | {flag} |"
        )
    return "\n".join(lines) + "\n"
