"""L0 ADB hardware telemetry capture (non-root adaptive, zero-PII, clean teardown)."""
from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .parser import sanitize_comm, sanitize_logcat_line, sanitize_metadata, sanitize_text_pii


CANDIDATE_PACKAGES = ("io.bellbird.tts.fm", "io.bellbird.tts")
DEFAULT_FALLBACK_TMP = "/mnt/data2/kenji/tmp/bellbird-prof"
_PKG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z0-9_]+)+$")
_DEVICE_TIME_RE = re.compile(r"^\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d{3}$")
_PS_BRACKET_RE = re.compile(r"^(\s*\d+\s+\d+\s+\d+\s+\d+(?:\.\d+)?\s+)\[([^\]]+)\]\s*$")
_PS_PLAIN_RE = re.compile(r"^(\s*\d+\s+\d+\s+\d+\s+\d+(?:\.\d+)?\s+)(.+?)\s*$")
_ALLOWED_SAMPLE_PREFIXES = (
    "=== SAMPLE ",
    "BATPROP ",
    "CURRENT_NOW=",
    "VOLTAGE_NOW=",
    "  status:",
    "  level:",
    "  voltage:",
    "  temperature:",
    "Thermal Status:",
    "Cached temperatures:",
    "Current temperatures:",
    "CPUFREQ ",
    "GPU_KGSL_BUSY=",
    "GPU_KGSL_CLK=",
    "GPU_MALI_UTIL=",
    "GPU_MALI_FREQ=",
    "APP_PID=",
)

# Strictly allowlisted non-PII getprop keys. Never read serialno/IMEI/android_id/MAC!
SAFE_GETPROPS = (
    "ro.product.manufacturer",
    "ro.product.model",
    "ro.board.platform",
    "ro.soc.manufacturer",
    "ro.soc.model",
    "ro.build.version.release",
    "ro.build.version.sdk",
    "ro.build.version.incremental",
)


def validate_package_name(pkg: str) -> str:
    """Strictly validate Android package name before passing to any ADB shell command."""
    s = pkg.strip()
    if not s or len(s) > 128 or not _PKG_RE.fullmatch(s):
        raise ValueError(f"Invalid Android package name: {sanitize_text_pii(s, 64)!r}")
    return s


def resolve_default_out_dir(prefix: str = "capture") -> str:
    """Resolve output directory respecting TMPDIR and avoiding `/tmp`."""
    base = os.environ.get("TMPDIR", "").strip()
    if not base or base == "/tmp" or base.startswith("/tmp/"):
        base = DEFAULT_FALLBACK_TMP
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    return os.path.join(base, f"bellbird_{prefix}_{stamp}")


def build_adb_cmd(serial: Optional[str], *args: str) -> List[str]:
    cmd = ["adb"]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(args)
    return cmd


def build_batched_sample_cmd(pkg: str) -> str:
    """Single batched `adb shell` command collecting all L0 metrics in one round trip."""
    safe_pkg = shlex.quote(validate_package_name(pkg))
    return (
        "t_ep=$(date +%s%3N 2>/dev/null || echo 0); "
        "up=$(cut -d' ' -f1 /proc/uptime 2>/dev/null || echo 0); "
        "t_up=$(awk -v u=\"$up\" 'BEGIN{printf \"%.0f\", u*1000}'); "
        "echo \"=== SAMPLE t_up_ms=${t_up} t_epoch_ms=${t_ep} ===\"; "
        "echo -n 'BATPROP '; service call batteryproperties 1 i32 2 2>/dev/null | tr '\\n' ' '; echo ''; "
        "cn=$(cat /sys/class/power_supply/battery/current_now 2>/dev/null); "
        "[ -n \"$cn\" ] && echo \"CURRENT_NOW=$cn\"; "
        "vn=$(cat /sys/class/power_supply/battery/voltage_now 2>/dev/null); "
        "[ -n \"$vn\" ] && echo \"VOLTAGE_NOW=$vn\"; "
        "dumpsys battery 2>/dev/null | grep -E '^  (status|level|voltage|temperature):'; "
        "dumpsys thermalservice 2>/dev/null | sed -n '/Thermal Status:/,/CoolingDevice/p' | head -n 48; "
        "for p in /sys/devices/system/cpu/cpufreq/policy*; do "
        "  [ -r \"$p/scaling_cur_freq\" ] && echo \"CPUFREQ $(basename \"$p\")=$(cat \"$p/scaling_cur_freq\" 2>/dev/null)\"; "
        "done; "
        "if [ -r /sys/class/kgsl/kgsl-3d0/gpu_busy_percentage ]; then "
        "  echo \"GPU_KGSL_BUSY=$(cat /sys/class/kgsl/kgsl-3d0/gpu_busy_percentage 2>/dev/null)\"; "
        "elif [ -r /sys/class/kgsl/kgsl-3d0/gpubusy ]; then "
        "  echo \"GPU_KGSL_BUSY=$(cat /sys/class/kgsl/kgsl-3d0/gpubusy 2>/dev/null)\"; "
        "fi; "
        "[ -r /sys/class/kgsl/kgsl-3d0/gpuclk ] && echo \"GPU_KGSL_CLK=$(cat /sys/class/kgsl/kgsl-3d0/gpuclk 2>/dev/null)\"; "
        "for m in /sys/class/misc/mali*/device/utilization /sys/class/devfreq/*mali*/load; do "
        "  [ -r \"$m\" ] && echo \"GPU_MALI_UTIL=$(cat \"$m\" 2>/dev/null)\" && break; "
        "done; "
        "for mf in /sys/class/devfreq/*mali*/cur_freq /sys/class/devfreq/*gpu*/cur_freq; do "
        "  [ -r \"$mf\" ] && echo \"GPU_MALI_FREQ=$(cat \"$mf\" 2>/dev/null)\" && break; "
        "done; "
        f"pid=$(pidof {safe_pkg} 2>/dev/null | awk '{{print $1}}'); "
        "if [ -n \"$pid\" ]; then "
        "  echo \"APP_PID=$pid\"; "
        "  ps -T -p \"$pid\" -o PID,TID,PSR,PCPU,COMM 2>/dev/null; "
        "fi"
    )


def sanitize_sample_output(raw: str) -> str:
    """Strictly allowlist known sample records and sanitize `ps -T` thread COMM tokens."""
    out_lines: List[str] = []
    for line in raw.splitlines():
        m_b = _PS_BRACKET_RE.match(line)
        if m_b:
            out_lines.append(f"{m_b.group(1)}[{sanitize_comm(m_b.group(2))}]")
            continue
        m_p = _PS_PLAIN_RE.match(line)
        if m_p:
            comm_raw = m_p.group(2).strip()
            if comm_raw in ("COMM", "NAME"):
                out_lines.append(f"{m_p.group(1)}{comm_raw}")
            else:
                out_lines.append(f"{m_p.group(1)}{sanitize_comm(comm_raw)}")
            continue
        stripped = line.strip()
        if line.startswith(_ALLOWED_SAMPLE_PREFIXES) or stripped.startswith(
            ("Temperature{", "CoolingDevice{", "PID ")
        ):
            out_lines.append(sanitize_text_pii(line, 400))
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def _scrub_adb_stderr(stderr: str, serial: Optional[str]) -> str:
    text = stderr or ""
    if serial:
        text = text.replace(serial, "<device>")
    text = re.sub(r"device\s+'[^']+'", "device '<device>'", text)
    text = re.sub(r"serial(?:no)?[=:\s]+\S+", "serial=<device>", text, flags=re.I)
    return sanitize_text_pii(text, 200)


def _run_adb(
    serial: Optional[str], *args: str, timeout: float = 15.0
) -> Tuple[str, str, int]:
    res = subprocess.run(
        build_adb_cmd(serial, *args),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return (res.stdout or "", _scrub_adb_stderr(res.stderr or "", serial), int(res.returncode))


def detect_gpu_type(probe_text: str) -> str:
    low = probe_text.lower()
    if "kgsl" in low or "adreno" in low:
        return "adreno"
    if "mali" in low:
        return "mali"
    return "unknown"


def collect_device_meta(serial: Optional[str], pkg: str) -> Dict[str, Any]:
    """Collect strictly non-PII device metadata (`device_meta.json`)."""
    safe_pkg = validate_package_name(pkg)
    meta: Dict[str, Any] = {"package": safe_pkg}
    for prop in SAFE_GETPROPS:
        stdout, stderr, rc = _run_adb(serial, "shell", "getprop", prop)
        if rc != 0 and stderr:
            print(f"[bellbird-prof] WARN getprop {prop} rc={rc}: {stderr}", file=sys.stderr)
            continue
        val = stdout.strip()
        if val:
            meta[prop] = val
    meta["manufacturer"] = meta.get("ro.product.manufacturer", "unknown")
    meta["model"] = meta.get("ro.product.model", "unknown")
    meta["soc"] = meta.get("ro.soc.model") or meta.get("ro.board.platform") or "unknown"
    meta["android_sdk"] = meta.get("ro.build.version.sdk", "unknown")

    topo, stderr, rc = _run_adb(
        serial,
        "shell",
        "for p in /sys/devices/system/cpu/cpufreq/policy*; do "
        "cpus=$(cat $p/related_cpus 2>/dev/null | tr ' ' ','); "
        "echo \"$(basename $p) max=$(cat $p/cpuinfo_max_freq 2>/dev/null) cpus=$cpus\"; done; "
        "ls /sys/class/kgsl/kgsl-3d0/gpuclk /sys/class/devfreq/*mali*/cur_freq 2>/dev/null",
    )
    if rc != 0 and stderr:
        print(f"[bellbird-prof] WARN topology probe rc={rc}: {stderr}", file=sys.stderr)
    clusters: Dict[str, Dict[str, str]] = {}
    for line in topo.splitlines():
        if line.startswith("policy"):
            m_pol = re.match(r"^(policy\d+)\s+(.*)$", line.strip())
            if not m_pol:
                continue
            pol, rest = m_pol.group(1), m_pol.group(2)
            info: Dict[str, str] = {}
            m_max = re.search(r"\bmax=(\d+)", rest)
            if m_max:
                info["max"] = m_max.group(1)
            m_cpus = re.search(r"\bcpus=([0-9,\s]+)$", rest)
            if m_cpus:
                cpu_list = [tok for tok in re.split(r"[,\s]+", m_cpus.group(1).strip()) if tok.isdigit()]
                if cpu_list:
                    info["cpus"] = ",".join(cpu_list)
            clusters[pol] = info
    meta["cpu_clusters"] = clusters
    meta["gpu_type"] = detect_gpu_type(topo)
    return sanitize_metadata(meta)


def detect_target_package(serial: Optional[str], override: Optional[str]) -> str:
    if override:
        return validate_package_name(override)
    pkgs, stderr, rc = _run_adb(serial, "shell", "pm", "list", "packages", shlex.quote("io.bellbird"))
    if rc != 0 and stderr:
        print(f"[bellbird-prof] WARN package probe rc={rc}: {stderr}", file=sys.stderr)
    for cand in CANDIDATE_PACKAGES:
        if f"package:{cand}" in pkgs:
            return cand
    return CANDIDATE_PACKAGES[0]


def _get_device_logcat_start_time(serial: Optional[str]) -> Optional[str]:
    """Fetch device wall-clock timestamp for non-destructive `adb logcat -T <time>`."""
    out, stderr, rc = _run_adb(
        serial, "shell", "date '+%m-%d %H:%M:%S.000'", timeout=5.0
    )
    if rc != 0:
        print(f"[bellbird-prof] WARN device date rc={rc}: {stderr or 'no stderr'}", file=sys.stderr)
        return None
    val = out.strip()
    return val if _DEVICE_TIME_RE.fullmatch(val) else None


def build_logcat_cmd(serial: Optional[str], start_time: Optional[str]) -> List[str]:
    args: List[str] = ["logcat", "-v", "epoch"]
    if start_time and _DEVICE_TIME_RE.fullmatch(start_time):
        args.extend(["-T", start_time])
    else:
        # Prevent unrestricted backlog replay when timestamp is unavailable.
        args.extend(["-T", "1"])
    args.extend(
        [
            "-s",
            "BellbirdPerf:D",
            "BellbirdQnn:D",
            "BellbirdMusic:D",
            "AudioFlinger:W",
        ]
    )
    return build_adb_cmd(serial, *args)


def _drain_filtered_logcat(proc: subprocess.Popen[str], out_file: Any) -> None:
    if proc.stdout is None:
        return
    for raw in proc.stdout:
        clean = sanitize_logcat_line(raw)
        if clean is not None:
            out_file.write(clean + "\n")
            out_file.flush()


def teardown_adb(
    *,
    serial: Optional[str],
    logcat_proc: Optional[subprocess.Popen[str]],
    keep_adb: bool,
) -> bool:
    """Isolated teardown: each step runs in its own try/except; returns True iff setprop INFO succeeded."""
    restored_info = False
    if logcat_proc is not None:
        try:
            if logcat_proc.poll() is None:
                logcat_proc.terminate()
                try:
                    logcat_proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    logcat_proc.kill()
                    logcat_proc.wait(timeout=2.0)
        except Exception as exc:
            print(f"[bellbird-prof] WARN logcat terminate failed: {_scrub_adb_stderr(str(exc), serial)}", file=sys.stderr)

    try:
        res = subprocess.run(
            build_adb_cmd(serial, "shell", "setprop", "log.tag.BellbirdPerf", "INFO"),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res.returncode == 0:
            restored_info = True
        else:
            err = _scrub_adb_stderr(res.stderr or "", serial)
            print(
                f"[bellbird-prof] WARN failed to restore log.tag.BellbirdPerf=INFO (rc={res.returncode}): {err or 'no stderr'}",
                file=sys.stderr,
            )
    except Exception as exc:
        print(f"[bellbird-prof] WARN setprop restore failed: {_scrub_adb_stderr(str(exc), serial)}", file=sys.stderr)

    if not keep_adb:
        try:
            res = subprocess.run(
                ["adb", "kill-server"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if res.returncode != 0:
                err = _scrub_adb_stderr(res.stderr or "", serial)
                print(
                    f"[bellbird-prof] WARN adb kill-server rc={res.returncode}: {err or 'no stderr'}",
                    file=sys.stderr,
                )
        except Exception as exc:
            print(f"[bellbird-prof] WARN adb kill-server failed: {_scrub_adb_stderr(str(exc), serial)}", file=sys.stderr)
    return restored_info


def run_capture(
    *,
    serial: Optional[str] = None,
    pkg: Optional[str] = None,
    out_dir: Optional[str] = None,
    duration_s: float = 0.0,
    baseline_s: float = 10.0,
    interval_ms: int = 500,
    keep_adb: bool = False,
) -> str:
    """Run live ADB profiling capture and return output directory path."""
    if pkg is not None:
        validate_package_name(pkg)
    target_dir = out_dir or resolve_default_out_dir("capture")
    os.makedirs(target_dir, exist_ok=True)
    target_pkg = detect_target_package(serial, pkg)
    meta = collect_device_meta(serial, target_pkg)
    with open(os.path.join(target_dir, "device_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)

    stop_flag = {"stop": False}

    def _on_signal(_sig: int, _frame: Any) -> None:
        stop_flag["stop"] = True

    prev_int = signal.signal(signal.SIGINT, _on_signal)
    prev_term = signal.signal(signal.SIGTERM, _on_signal)

    logcat_proc: Optional[subprocess.Popen[str]] = None
    reader_thread: Optional[threading.Thread] = None
    logcat_path = os.path.join(target_dir, "logcat.txt")
    sys_path = os.path.join(target_dir, "sys_samples.log")
    sample_cmd = build_batched_sample_cmd(target_pkg)
    interval_s = max(0.1, interval_ms / 1000.0)

    try:
        # Enable DEBUG-gated BellbirdPerf telemetry dynamically (no app restart needed).
        _, stderr, rc = _run_adb(serial, "shell", "setprop", "log.tag.BellbirdPerf", "DEBUG", timeout=5.0)
        if rc != 0:
            raise RuntimeError(f"Failed to set log.tag.BellbirdPerf=DEBUG (rc={rc}): {stderr}")

        # Non-destructive logcat start using device wall clock `-T <start_time>`.
        start_time = _get_device_logcat_start_time(serial)

        with open(logcat_path, "w", encoding="utf-8") as lf, open(
            sys_path, "w", encoding="utf-8"
        ) as sf:
            logcat_proc = subprocess.Popen(
                build_logcat_cmd(serial, start_time),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
            )
            # Quick check if device rejected `-T <timestamp>`; fall back cleanly to `-T 1` (never full backlog).
            time.sleep(0.2)
            if logcat_proc.poll() is not None and start_time is not None:
                err_txt = _scrub_adb_stderr(logcat_proc.stderr.read() if logcat_proc.stderr else "", serial)
                print(
                    f"[bellbird-prof] WARN logcat -T timestamp failed ({err_txt or 'no stderr'}); retrying with -T 1.",
                    file=sys.stderr,
                )
                logcat_proc = subprocess.Popen(
                    build_logcat_cmd(serial, None),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    errors="replace",
                )
                time.sleep(0.2)

            if logcat_proc.poll() is not None:
                err_txt = _scrub_adb_stderr(logcat_proc.stderr.read() if logcat_proc.stderr else "", serial)
                raise RuntimeError(
                    f"adb logcat exited immediately (rc={logcat_proc.returncode}): {err_txt or 'no stderr'}"
                )

            reader_thread = threading.Thread(
                target=_drain_filtered_logcat, args=(logcat_proc, lf), daemon=True
            )
            reader_thread.start()

            if baseline_s > 0:
                print(f"[bellbird-prof] Collecting {baseline_s:.0f}s idle baseline -> {target_dir}")
            else:
                print(f"[bellbird-prof] Capturing {target_pkg} -> {target_dir}")
            print("[bellbird-prof] Press Ctrl+C to stop early.")

            t_start = time.monotonic()
            total_limit = (baseline_s + duration_s) if duration_s > 0 else 0.0
            while not stop_flag["stop"]:
                t_tick = time.monotonic()
                if total_limit > 0 and (t_tick - t_start) >= total_limit:
                    break
                if logcat_proc.poll() is not None:
                    err_txt = _scrub_adb_stderr(logcat_proc.stderr.read() if logcat_proc.stderr else "", serial)
                    raise RuntimeError(
                        f"adb logcat exited mid-capture (rc={logcat_proc.returncode}): {err_txt or 'no stderr'}"
                    )
                out, s_err, s_rc = _run_adb(serial, "shell", sample_cmd, timeout=10.0)
                if s_rc != 0:
                    print(
                        f"[bellbird-prof] WARN sample rc={s_rc}: {s_err or 'no stderr'}",
                        file=sys.stderr,
                    )
                if out:
                    sf.write(sanitize_sample_output(out))
                    sf.flush()
                elapsed = time.monotonic() - t_tick
                wait = interval_s - elapsed
                if wait > 0:
                    time.sleep(wait)

            if logcat_proc is not None and logcat_proc.poll() is None:
                logcat_proc.terminate()
                try:
                    logcat_proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    logcat_proc.kill()
            if reader_thread is not None:
                reader_thread.join(timeout=2.0)
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        restored = teardown_adb(serial=serial, logcat_proc=logcat_proc, keep_adb=keep_adb)
        if restored:
            print(f"[bellbird-prof] Capture finalized at {target_dir} (log.tag.BellbirdPerf restored to INFO).")
        else:
            print(
                f"[bellbird-prof] Capture finalized at {target_dir} (WARN: failed to confirm log.tag.BellbirdPerf=INFO).",
                file=sys.stderr,
            )

    return target_dir
