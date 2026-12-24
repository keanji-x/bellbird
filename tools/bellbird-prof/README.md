# `tools/bellbird-prof/` — Bellbird Unified Observability & Profiler

Pure Python 3 stdlib host CLI for capturing, analyzing, visualizing, and comparing Bellbird end-to-end performance and hardware power/thermal telemetry across **all three input modes**:

1. **ADB capture directory** (`logcat.txt` + optional `sys_samples.log` + optional `device_meta.json`)
2. **Pasted `## Bellbird diagnostics v2` text** (zero-ADB report containing `[PERF_TRACE]` and `ev=hw_sample`)
3. **Standalone `logcat` or `VOICE_PROFILE=1` CLI stderr log**

Zero third-party Python packages; visualizes timelines natively via Perfetto (`ui.perfetto.dev`).

## Commands

### 1. Live ADB Capture (non-root, adaptive)
```bash
./tools/bellbird-prof/bellbird-prof capture --out /path/to/run_dir
```
- Dynamically enables `setprop log.tag.BellbirdPerf DEBUG` (no app restart/rebuild required).
- Collects a strictly **Zero-PII** `device_meta.json` (never reads IMEI, Android ID, `ro.serialno`, MAC addresses, or host username paths).
- Runs a 10 s idle baseline (`--baseline-s 10`, or `--no-baseline`), then polls a single batched `adb shell` sample every 500 ms (`batteryproperties` Parcel / sysfs `current_now`, `dumpsys battery`, `dumpsys thermalservice`, `cpufreq/policy*`, Adreno kgsl / Mali devfreq, `ps -T`).
- Always restores `log.tag.BellbirdPerf INFO`, stops logcat, and runs `adb kill-server` on exit (use `--keep-adb` to keep ADB running).

### 2. Analyze (ADB dir, `diagnostics v2` text, or CLI log)
```bash
./tools/bellbird-prof/bellbird-prof analyze <input> --out <out_dir>
```
Produces:
- `profile_report.md` — KPI summary, automated bottleneck findings, segment energy table, QNN & Vulkan tables.
- `trace.json` — Chrome Trace / Perfetto JSON (drag directly into `https://ui.perfetto.dev`) with 4 swimlanes (`L3: Android Playback`, `L2: Pipeline`, `L1: QNN Subgraphs`, `L1: Vulkan Layers`) + `L0: Hardware Telemetry` counters.
- `summary.json` — Structured metrics for A/B comparison.

### 3. Compare (Cross-version / Cross-model / Cross-device)
```bash
./tools/bellbird-prof/bellbird-prof compare <base> <cand> --out <diff_dir>
```
Accepts any mix of ADB dirs, `diagnostics v2` text files, raw logs, or previously generated `summary.json` files (e.g., Xiaomi 15 V79 vs Xiaomi 18 SM8950 V85). Outputs `compare_report.md` and `compare_summary.json`.

### Relationship to `tools/resident/summarize.py`
`bellbird-prof` is 100% backward-compatible with legacy `BellbirdPerf` stage/TTS logs consumed by `tools/resident/summarize.py` and supersedes it for full-stack profiling, power/thermal attribution, Perfetto traces, and cross-device comparison. `tools/resident/summarize.py` remains only as a legacy resident soak-script helper until soak scripts migrate to `bellbird-prof analyze`.

## Tests

```bash
pytest -q tools/bellbird-prof/bellbird_prof/tests
```
