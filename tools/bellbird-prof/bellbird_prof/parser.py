"""Universal ("一鱼三吃") parser for Bellbird Unified Profiler.

Accepts:
1. ADB capture directory (`logcat.txt` + optional `sys_samples.log` + optional `device_meta.json`).
2. `## Bellbird diagnostics v2` text report (with `[PERF_TRACE]` and `ev=hw_sample`).
3. Raw `logcat` or `VOICE_PROFILE=1` stderr log file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .power import unpack_batprop_parcel


# PII keys strictly forbidden in persisted metadata or reports.
_FORBIDDEN_META_KEYS = frozenset(
    {
        "serial",
        "serialno",
        "ro.serialno",
        "ro.boot.serialno",
        "imei",
        "meid",
        "android_id",
        "mac",
        "mac_address",
        "wifi_mac",
        "bt_mac",
        "hostname",
        "username",
        "home",
        "user",
        "host_path",
    }
)
_MAC_RE = re.compile(
    r"(?:[0-9a-fA-F]{2}(?:[:_-][0-9a-fA-F]{2}){5}|[0-9a-fA-F]{4}\.[0-9a-fA-F]{4}\.[0-9a-fA-F]{4})"
)
_HEX_DEVICE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?=[0-9a-fA-F]{12,}(?![A-Za-z0-9]))(?=[0-9]*[a-fA-F])(?=[a-fA-F]*[0-9])[0-9a-fA-F]{12,}"
)
_HOME_PATH_RE = re.compile(
    r"(?:/home/[^/\s]+|/Users/[^/\s]+|/data/user/\d+/[^/\s]+|[A-Za-z]:\\Users\\[^\\\s]+)"
)

_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")
_LOGCAT_EPOCH_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s+(\d+)\s+(\d+)\s+([VDIWEFA])\s+([^:\s]+)\s*:\s*(.*)$"
)
_LOGCAT_THREADTIME_RE = re.compile(
    r"^\s*\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+\s+(\d+)\s+(\d+)\s+([VDIWEFA])\s+([^:\s]+)\s*:\s*(.*)$"
)
_CLI_PERF_RE = re.compile(r"^\s*(?:BellbirdPerf:\s*)(.*)$")
_SAMPLE_HDR_RE = re.compile(
    r"^===\s*SAMPLE\s+t_up_ms=(\d+)(?:\s+t_epoch_ms=(\d+))?\s*===\s*$"
)
_PS_BRACKET_RE = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+(?:\.\d+)?)\s+\[([^\]]+)\]\s*$"
)
_PS_PLAIN_RE = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+(?:\.\d+)?)\s+(.+?)\s*$"
)
# Strict allowlist of non-PII device metadata keys permitted in summary.json & trace.json.
_ALLOWED_META_KEYS = frozenset(
    {
        "package",
        "manufacturer",
        "model",
        "soc",
        "target",
        "vendor",
        "android_sdk",
        "gpu_type",
        "cpu_clusters",
        "active_backend",
        "model_family",
        "cdsp_visible",
        "apusys_visible",
        "adpf_headroom",
        "battery_c",
        "battery_ua",
        "battery_mv",
        "battery_chg",
        "verdict",
        "ro.product.manufacturer",
        "ro.product.model",
        "ro.board.platform",
        "ro.soc.manufacturer",
        "ro.soc.model",
        "ro.build.version.release",
        "ro.build.version.sdk",
        "ro.build.version.incremental",
    }
)
_ALLOWED_CLUSTER_SUBKEYS = frozenset({"max", "cpus"})
_MAX_FINITE_MAGNITUDE = 1e15
_THERMAL_TEMP_RE = re.compile(
    r"Temperature\{mValue=([+-]?\d+(?:\.\d+)?),\s*mType=(\d+),\s*mName=([^,}]+),\s*mStatus=(\d+)\}"
)
_THERMAL_STATUS_RE = re.compile(r"Thermal Status:\s*(\d+)")
_BAT_STATUS_RE = re.compile(r"^\s*status:\s*(\d+)")
_BAT_LEVEL_RE = re.compile(r"^\s*level:\s*(\d+)")
_BAT_VOLTAGE_RE = re.compile(r"^\s*voltage:\s*(\d+)")
_BAT_TEMP_RE = re.compile(r"^\s*temperature:\s*(-?\d+)")
_CPUFREQ_RE = re.compile(r"^CPUFREQ\s+(policy\d+)=(\d+)\s*$")
_QNN_OPEN_LEGACY_RE = re.compile(
    r"opened\s+([A-Za-z0-9_.\-]+)\s+on\s+([A-Za-z0-9_.\-:]+)\s*\(([^)]*)\)"
)
_MUSIC_EARLY_RELEASE_RE = re.compile(r"\bnpu_early_release\b(.*)$")
_DIAG_V2_RE = re.compile(r"^\s*(?:#{1,3}\s*)?Bellbird diagnostics v2\b", re.M)
_SECTION_HDR_RE = re.compile(r"^\[([^\]]+)\]")
_SEG_NUM_RE = re.compile(r"^(?:seg_)?(\d+)$")
_LABEL_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_SG_RE = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")
_TARGET_RE = re.compile(r"^[A-Za-z0-9_]+[:\-][A-Za-z0-9_:\-]{1,28}$")
_SAFE_COMM_RE = re.compile(r"[^A-Za-z0-9_.\-\[\] ]+")
_CROSS_DOMAIN_ERR_RE = re.compile(r"domain\s*3.*domain\s*11|domain\s*11.*domain\s*3", re.I)
_QNN_SHARED_8003_RE = re.compile(r"QnnHtpShared.*8003", re.I)
_COUNT_RE = re.compile(r"\b(?:count|frames|underruns?)[=: ]+(\d+)\b", re.I)
_BAD_SG_EXTS = frozenset(
    {
        "mp3", "wav", "flac", "ogg", "m4a", "aac", "mp4", "txt", "md", "pdf",
        "doc", "docx", "json", "log", "csv", "zip", "apk", "jpg", "png",
        "onnx", "qtts", "so", "bin", "mlmodelc", "mlpackage", "tflite",
    }
)

# Closed-set BellbirdPerf v2 event names (mirrors crates/voice-runtime/src/diagnostics.rs).
ALLOWED_EVENTS = frozenset(
    {
        "stage",
        "span",
        "fallback",
        "qnn_open",
        "qnn_stat",
        "coreml_open",
        "coreml_stat",
        "vk_open",
        "vk_blk",
        "litert_stat",
        "accel_err",
        "pcm_anomaly",
        "hw_sample",
        "trace_truncated",
        "seg_start",
        "lm_prefill",
        "lm_win",
        "dit_win",
        "npu_dec_push",
        "npu_dec_sum",
        "gpu_blk",
        "npu_release",
        "seg_end",
        "tts_req",
        "ming_stream",
        "vox_ar",
        "play_state",
        "thermal",
        "prebuf_req",
        "npu_permit",
        "warmup_done",
    }
)

_OPEN_LABEL_KEYS = frozenset({"stage", "name", "backend", "fn"})

_ENUM_ALLOWLIST: Dict[str, frozenset] = {
    "cat": frozenset({"npu", "gpu", "cpu", "io", "sched"}),
    "lm_backend": frozenset({"npu", "gpu", "cpu"}),
    "dec_backend": frozenset({"npu", "gpu", "cpu", "sync_ext"}),
    "role": frozenset({"fg", "bg", "buf", "tts", "pri", "pf16", "voc", "aux"}),
    "cu": frozenset({"ane", "gpu", "cpu"}),
    "delegate": frozenset({"npu", "gpu", "cpu"}),
    "htp_shared": frozenset({"ok", "off", "part", "fallback"}),
    "component": frozenset({"prefill", "decode", "lm", "dit", "vocoder", "audio"}),
    "anomaly": frozenset({"silent_output", "waveform_explosion", "none"}),
    "op": frozenset({"open", "run", "other"}),
    "kind": frozenset(
        {
            "none",
            "plugin_runtime",
            "plugin_io",
            "plugin_unsup",
            "plugin_invalid",
            "non_finite",
            "backend_poisoned",
            "recovery_exhausted",
            "npu_ssr",
            "open_failed",
            "internal",
            "silent_output",
            "waveform_explosion",
        }
    ),
    "decode_hint": frozenset(
        {"Burst", "Sustained", "Balanced", "Eco", "burst", "sustained", "balanced", "eco"}
    ),
    "state": frozenset(
        {"start", "first_chunk", "gate_open", "promote", "eof", "gap", "underrun", "cancel"}
    ),
    "reason": frozenset(
        {
            "ok",
            "stopped",
            "error",
            "thermal_critical",
            "cooldown",
            "none",
            "timeout",
            "busy",
            "non_finite",
            "silent_output",
            "waveform_explosion",
            "unknown",
        }
    ),
    "outcome": frozenset({"done", "ok", "cancel", "rejected", "incomplete", "error"}),
    "model": frozenset({"ace", "voxcpm", "voxcpm2", "ming", "tts", "music", "unknown"}),
    "action": frozenset({"acquire", "early_release", "release", "retry_cpu_only"}),
    "eff": frozenset(
        {"normal", "warm", "hot", "critical", "burst", "sustained", "balanced", "eco", "0", "1", "2", "3"}
    ),
}

_INT_KEYS = frozenset(
    {
        "run", "win", "blk", "push", "final", "avail", "calls", "ovr", "init_perf", "perf",
        "rpc_lat_ok", "share_ctx", "vtcm_mb", "fault", "rc", "vendor", "pos", "piece", "frames", "eos",
        "peak_abs", "hard_jumps", "fallback", "fallback_triggered", "early_wave", "lm_cpu",
        "bg", "thermal", "lm_perf", "dit_perf", "dec_perf", "cached", "tokens", "rounds",
        "shards", "pre_n", "front_n", "tail_n", "pcm_samples", "mode", "ts_ok", "ts_period_ns",
        "chg", "therm_os", "underruns", "os", "reused", "chars", "rate", "bytes",
        "allow_prebuf", "ticket", "ok", "dropped", "aggregate",
    }
)

_FLOAT_KEYS = frozenset(
    {
        "t_ms", "dur_us", "wall_ms", "total_us", "max_us", "run_ms", "bnd_ms", "setup_ms", "copy_ms", "open_ms",
        "ttfa_ms", "audio_ms", "rtf", "rms_dbfs", "avg_commit", "draft_ms", "markov_ms",
        "verify_npu_ms", "verify_cpu_ms", "accept_ms", "rollback_ms", "append_ms",
        "wait_rb_ms", "cond_ms", "dit0_ms", "dit1_ms", "dit2_ms", "tail_ms", "cpu_ms",
        "pre_npu_ms", "pre_ver_ms", "pre_ring_ms", "front_npu_ms", "front_slice_ms",
        "front_ver_ms", "front_ring_ms", "tail_npu_ms", "tail_slice_ms", "tail_ver_ms",
        "tail_drain_ms", "tail_alloc_ms", "istft_ms", "cb_ms", "t_start_ms", "gate_wait_ms",
        "vk_ms", "send_wait_ms", "prefill_ms", "lm_ms", "dit_ms", "dec_ms", "lat_ms",
        "rec_ms", "gpu_wait_ms", "memcpy_ms", "bn_ms", "b0_ms", "b1_ms", "b2_ms", "b3_ms",
        "b4_ms", "b5_ms", "b6_ms", "b7_ms", "out7_ms", "i_ua", "v_mv", "bat_c", "therm_hr",
        "gap_ms", "buf_ms", "hr", "open_us", "read1_us", "accepted1_us", "callback_us",
        "max_callback_us", "wait_ms", "elapsed_ms",
        "mem_mb", "soc_w", "ane_w", "cpu_w", "gpu_w",
    }
)

_BOOL_KEYS = frozenset({"eos_stopped", "max_len_hit", "anchor_healthy", "anchor_failed"})

# Exported for perfetto.py so both modules share one closed-set field allowlist.
ALLOWED_TRACE_ARG_KEYS = (
    frozenset(_ENUM_ALLOWLIST.keys())
    | _OPEN_LABEL_KEYS
    | _INT_KEYS
    | _FLOAT_KEYS
    | _BOOL_KEYS
    | frozenset({"seg", "sg", "target"})
)


def safe_float(val: Any) -> Optional[float]:
    """Convert to a bounded finite float or return None (never raises, rejects NaN/Inf/overflow)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and abs(f) <= _MAX_FINITE_MAGNITUDE) else None


def safe_int(val: Any) -> Optional[int]:
    """Convert to an int or return None (never raises, rejects booleans/NaN/Inf)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if math.isfinite(val) and val.is_integer() else None
    s = str(val).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        pass
    f = safe_float(s)
    if f is not None and f.is_integer():
        return int(f)
    return None


def sanitize_text_pii(text: str, max_len: int = 240) -> str:
    """Scrub MAC addresses, home/user paths, and control characters from free text."""
    out = _MAC_RE.sub("<mac>", text)
    out = _HOME_PATH_RE.sub("<path>", out)
    out = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", out).strip()
    return out[:max_len]


def sanitize_comm(comm: str) -> str:
    """Sanitize `ps -T` thread COMM to safe short ASCII `[A-Za-z0-9_.-[] ]{1,32}`."""
    s = _HOME_PATH_RE.sub("", comm)
    s = _MAC_RE.sub("", s)
    # Strip path prefixes if any leaked into COMM.
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    s = _SAFE_COMM_RE.sub("", s).strip()
    return (s[:32] or "thread")


def _is_valid_subgraph(raw: str) -> bool:
    if not raw or len(raw) > 32 or raw.startswith(".") or raw.endswith(".") or ".." in raw:
        return False
    if (
        _MAC_RE.search(raw)
        or _HEX_DEVICE_ID_RE.search(raw)
        or _HOME_PATH_RE.search(raw)
        or not _SG_RE.fullmatch(raw)
    ):
        return False
    if "." in raw:
        if any(seg.lower() in _BAD_SG_EXTS for seg in raw.split(".")[1:]):
            return False
    return True


def _is_valid_target(raw: str) -> bool:
    return bool(
        raw
        and len(raw) <= 32
        and not _MAC_RE.search(raw)
        and not _HEX_DEVICE_ID_RE.search(raw)
        and not _HOME_PATH_RE.search(raw)
        and _TARGET_RE.fullmatch(raw)
    )


def _is_valid_label(raw: str) -> bool:
    return bool(
        raw
        and not _MAC_RE.search(raw)
        and not _HEX_DEVICE_ID_RE.search(raw)
        and not _HOME_PATH_RE.search(raw)
        and _LABEL_RE.fullmatch(raw)
    )


def sanitize_event_fields(
    ev: str, raw_fields: Dict[str, str]
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Filter event fields strictly through the closed-set Zero-PII schema allowlist."""
    clean: Dict[str, Any] = {}
    clean_raw: Dict[str, str] = {}
    if ev in ALLOWED_EVENTS:
        clean["ev"] = ev
        clean_raw["ev"] = ev
    for key, raw_val in raw_fields.items():
        if key == "ev" or not key or len(key) > 24:
            continue
        val_s = str(raw_val).strip()
        if not val_s or len(val_s) > 48:
            continue
        if key == "seg":
            sid = parse_seg_id(val_s)
            if sid is not None:
                clean["seg"] = sid
                clean_raw["seg"] = val_s if _SEG_NUM_RE.fullmatch(val_s) else str(sid)
            continue
        if key in _ENUM_ALLOWLIST:
            if val_s in _ENUM_ALLOWLIST[key]:
                clean[key] = val_s
                clean_raw[key] = val_s
            continue
        if key in _OPEN_LABEL_KEYS:
            if _is_valid_label(val_s):
                clean[key] = val_s
                clean_raw[key] = val_s
            continue
        if key == "sg":
            if _is_valid_subgraph(val_s):
                clean[key] = val_s
                clean_raw[key] = val_s
            continue
        if key == "target":
            if _is_valid_target(val_s):
                clean[key] = val_s
                clean_raw[key] = val_s
            continue
        if key in _INT_KEYS:
            iv = safe_int(val_s)
            if iv is not None:
                clean[key] = iv
                clean_raw[key] = str(iv)
            else:
                # Allow finite float only when field happens to carry decimal form like `0.0`.
                fv = safe_float(val_s)
                if fv is not None and fv.is_integer():
                    clean[key] = int(fv)
                    clean_raw[key] = str(int(fv))
            continue
        if key in _FLOAT_KEYS:
            fv = safe_float(val_s)
            if fv is not None:
                clean[key] = fv
                clean_raw[key] = val_s
            continue
        if key in _BOOL_KEYS:
            if val_s in ("true", "True", "1"):
                clean[key] = True
                clean_raw[key] = "true"
            elif val_s in ("false", "False", "0"):
                clean[key] = False
                clean_raw[key] = "false"
            continue
    return clean, clean_raw


@dataclass
class PerfEvent:
    ev: str
    t_ms: Optional[float]
    fields: Dict[str, Any]
    raw_fields: Dict[str, str]
    epoch_ms: Optional[float] = None
    pid: Optional[int] = None
    tid: Optional[int] = None
    source: str = "perf"  # perf | diag_trace | legacy_qnn_open | legacy_npu_release


@dataclass
class ThreadSample:
    pid: int
    tid: int
    psr: int
    pcpu: float
    comm: str


@dataclass
class HwSample:
    t_up_ms: float
    t_epoch_ms: Optional[float] = None
    current_raw: Optional[float] = None
    current_unit_hint: Optional[str] = None  # uA | mA | None
    voltage_mv: Optional[float] = None
    battery_status: Optional[int] = None
    battery_level: Optional[int] = None
    charging: Optional[bool] = None
    bat_c: Optional[float] = None
    skin_c: Optional[float] = None
    soc_c: Optional[float] = None
    therm_os: Optional[int] = None
    therm_hr: Optional[float] = None
    cpufreq_khz: Dict[str, int] = field(default_factory=dict)
    gpu_mhz: Optional[float] = None
    gpu_busy_pct: Optional[float] = None
    app_pid: Optional[int] = None
    threads: List[ThreadSample] = field(default_factory=list)
    soc_w: Optional[float] = None
    mem_mb: Optional[float] = None
    ane_w: Optional[float] = None
    cpu_w: Optional[float] = None
    gpu_w: Optional[float] = None


@dataclass
class LogAlert:
    kind: str  # shmem_8003 | audio_underrun | qnn_fallback | thermal_change
    message: str  # Zero-PII structured code/marker only (NEVER raw logcat text)
    epoch_ms: Optional[float] = None
    pid: Optional[int] = None
    tid: Optional[int] = None
    code: str = ""
    count: int = 1


@dataclass
class ParsedRun:
    input_mode: str  # adb_dir | diagnostics_v2 | cli_log
    input_label: str
    device_meta: Dict[str, Any] = field(default_factory=dict)
    events: List[PerfEvent] = field(default_factory=list)
    samples: List[HwSample] = field(default_factory=list)
    alerts: List[LogAlert] = field(default_factory=list)
    aux_tid_times: List[Tuple[int, float]] = field(default_factory=list)
    diagnostics_v2: Dict[str, Any] = field(default_factory=dict)
    active_pid: Optional[int] = None
    available_pids: List[int] = field(default_factory=list)
    sys_samples_mtime_ms: Optional[float] = None


def _sanitize_scalar(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if (math.isfinite(v) and abs(v) <= _MAX_FINITE_MAGNITUDE) else None
    if isinstance(v, str):
        val = _MAC_RE.sub("<mac>", v)
        val = _HEX_DEVICE_ID_RE.sub("<id>", val)
        val = _HOME_PATH_RE.sub("<path>", val)
        val = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", val).strip()
        return val[:128]
    return None


def _sanitize_cpu_clusters(raw: Any) -> Dict[str, Dict[str, str]]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Dict[str, str]] = {}
    for pol, info in raw.items():
        pol_s = str(pol).strip()
        if not re.fullmatch(r"policy\d{1,2}", pol_s) or not isinstance(info, dict):
            continue
        clean_info: Dict[str, str] = {}
        for sk, sv in info.items():
            if sk not in _ALLOWED_CLUSTER_SUBKEYS:
                continue
            sv_s = str(sv).strip()
            if sk == "max" and sv_s.isdigit():
                clean_info[sk] = sv_s
            elif sk == "cpus":
                toks = [t for t in re.split(r"[,\s]+", sv_s) if t.isdigit()]
                if toks:
                    clean_info[sk] = ",".join(toks)
        if clean_info:
            out[pol_s] = clean_info
    return out


def sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Strictly allowlist non-PII device metadata keys and scrub values (Zero-PII)."""
    if not isinstance(meta, dict):
        return {}
    clean: Dict[str, Any] = {}
    for k, v in meta.items():
        ks = str(k).strip()
        norm = re.sub(r"[^a-z0-9]", "", ks.lower())
        if any(bad in norm for bad in ("imei", "serial", "androidid", "macaddr", "wifimac", "btmac", "meid")):
            continue
        if ks not in _ALLOWED_META_KEYS:
            continue
        if ks == "cpu_clusters":
            clean[ks] = _sanitize_cpu_clusters(v)
        else:
            sv = _sanitize_scalar(v)
            if sv is not None:
                clean[ks] = sv
    return clean


def parse_seg_id(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    m = _SEG_NUM_RE.match(str(raw).strip())
    return int(m.group(1)) if m else None


def _coerce_value(val: str) -> Any:
    if val in ("true", "True"):
        return True
    if val in ("false", "False"):
        return False
    iv = safe_int(val)
    if iv is not None and "." not in val and "e" not in val.lower():
        return iv
    fv = safe_float(val)
    if fv is not None:
        return fv
    return val


def _parse_kv(line: str) -> Dict[str, str]:
    return {m.group(1): m.group(2) for m in _KV_RE.finditer(line)}


def _detect_shmem_8003_code(msg: str) -> Optional[str]:
    if "QNN error handle: 8003" in msg or "code=QNN_8003" in msg:
        return "QNN_8003"
    if "QNN_MEM_ERROR_MAPPING" in msg or "code=QNN_MEM_ERROR_MAPPING" in msg:
        return "QNN_MEM_ERROR_MAPPING"
    if "code=QNN_HTP_SHARED_8003" in msg or _QNN_SHARED_8003_RE.search(msg):
        return "QNN_HTP_SHARED_8003"
    if "code=QNN_CROSS_DOMAIN_MAP" in msg or (
        _CROSS_DOMAIN_ERR_RE.search(msg)
        and ("map" in msg.lower() or "8003" in msg or "mem" in msg.lower())
    ):
        return "QNN_CROSS_DOMAIN_MAP"
    return None


def _parse_perf_payload(
    payload: str,
    *,
    epoch_ms: Optional[float] = None,
    pid: Optional[int] = None,
    tid: Optional[int] = None,
    source: str = "perf",
) -> Optional[PerfEvent]:
    raw_fields = _parse_kv(payload)
    if not raw_fields:
        return None
    ev = raw_fields.get("ev")
    if not ev:
        # Backward-compat with legacy summarize.py lines that lack `ev=`.
        if "stage" in raw_fields:
            ev = "stage"
        elif "outcome" in raw_fields and "open_us" in raw_fields:
            ev = "tts_req"
        else:
            return None
    if ev not in ALLOWED_EVENTS:
        return None
    fields, clean_raw = sanitize_event_fields(ev, raw_fields)
    t_ms = safe_float(fields.get("t_ms"))
    return PerfEvent(
        ev=ev,
        t_ms=t_ms,
        fields=fields,
        raw_fields=clean_raw,
        epoch_ms=epoch_ms,
        pid=pid,
        tid=tid,
        source=source,
    )


def _nonneg_float(val: Any) -> Optional[float]:
    fv = safe_float(val)
    if fv is None or fv < 0.0:
        return None
    return fv


def _hw_sample_from_event(ev: PerfEvent) -> Optional[HwSample]:
    if ev.t_ms is None:
        return None
    f = ev.fields
    chg_raw = f.get("chg")
    charging: Optional[bool] = None
    if chg_raw in (1, True, "1"):
        charging = True
    elif chg_raw in (0, False, "0"):
        charging = False
    i_ua = safe_float(f.get("i_ua"))
    return HwSample(
        t_up_ms=float(ev.t_ms),
        t_epoch_ms=ev.epoch_ms,
        current_raw=i_ua,
        current_unit_hint="uA" if i_ua is not None else None,
        voltage_mv=safe_float(f.get("v_mv")),
        charging=charging,
        bat_c=safe_float(f.get("bat_c")),
        therm_os=safe_int(f.get("therm_os")),
        therm_hr=safe_float(f.get("therm_hr")),
        soc_w=_nonneg_float(f.get("soc_w")),
        mem_mb=_nonneg_float(f.get("mem_mb")),
        ane_w=_nonneg_float(f.get("ane_w")),
        cpu_w=_nonneg_float(f.get("cpu_w")),
        gpu_w=_nonneg_float(f.get("gpu_w")),
    )


def _parse_legacy_qnn_open(
    msg: str,
    *,
    epoch_ms: Optional[float],
    pid: Optional[int],
    tid: Optional[int],
    last_t_ms: Optional[float],
) -> Optional[PerfEvent]:
    m = _QNN_OPEN_LEGACY_RE.search(msg)
    if not m:
        return None
    sg, target, inner = m.group(1), m.group(2), m.group(3)
    kv = {k: v.rstrip(",;") for k, v in _parse_kv(inner).items()}
    htp_shared = kv.get("htp_shared", "ok")
    if "/" in htp_shared:
        htp_shared = htp_shared.split("/", 1)[0]
    rpc_lat_str = kv.get("rpc_lat")
    rpc_lat_ok = 1
    if rpc_lat_str is not None and rpc_lat_str in ("0", "off", "fail", "err"):
        rpc_lat_ok = 0
    raw_fields: Dict[str, str] = {
        "ev": "qnn_open",
        "sg": sg,
        "target": target,
        "htp_shared": htp_shared,
        "rpc_lat_ok": str(rpc_lat_ok),
    }
    if "vtcm_mb" in kv:
        raw_fields["vtcm_mb"] = kv["vtcm_mb"]
    if "share_ctx" in kv:
        raw_fields["share_ctx"] = kv["share_ctx"]
    if last_t_ms is not None and math.isfinite(last_t_ms):
        raw_fields["t_ms"] = f"{last_t_ms:.1f}"
    fields, clean_raw = sanitize_event_fields("qnn_open", raw_fields)
    if "sg" not in fields:
        return None
    return PerfEvent(
        ev="qnn_open",
        t_ms=safe_float(fields.get("t_ms")),
        fields=fields,
        raw_fields=clean_raw,
        epoch_ms=epoch_ms,
        pid=pid,
        tid=tid,
        source="legacy_qnn_open",
    )


def _parse_legacy_npu_early_release(
    msg: str,
    *,
    epoch_ms: Optional[float],
    pid: Optional[int],
    tid: Optional[int],
    last_t_ms: Optional[float],
) -> Optional[PerfEvent]:
    m = _MUSIC_EARLY_RELEASE_RE.search(msg)
    if not m:
        return None
    kv = _parse_kv(m.group(1))
    raw_fields: Dict[str, str] = {"ev": "npu_release", "action": "early_release"}
    if "role" in kv:
        raw_fields["role"] = kv["role"]
    if "elapsed_ms" in kv:
        raw_fields["elapsed_ms"] = kv["elapsed_ms"]
    if last_t_ms is not None and math.isfinite(last_t_ms):
        raw_fields["t_ms"] = f"{last_t_ms:.1f}"
    fields, clean_raw = sanitize_event_fields("npu_release", raw_fields)
    return PerfEvent(
        ev="npu_release",
        t_ms=safe_float(fields.get("t_ms")),
        fields=fields,
        raw_fields=clean_raw,
        epoch_ms=epoch_ms,
        pid=pid,
        tid=tid,
        source="legacy_npu_release",
    )


def sanitize_logcat_line(line: str) -> Optional[str]:
    """Filter and sanitize a single logcat line BEFORE persisting to disk (Zero-PII)."""
    s = line.rstrip("\r\n")
    if not s or s.startswith("--------- beginning of"):
        return None
    m_ep = _LOGCAT_EPOCH_RE.match(s)
    if m_ep:
        prefix = f"{m_ep.group(1)} {m_ep.group(2)} {m_ep.group(3)} {m_ep.group(4)} "
        tag = m_ep.group(5)
        msg = m_ep.group(6)
    else:
        m_tt = _LOGCAT_THREADTIME_RE.match(s)
        if not m_tt:
            return None
        prefix = f"{m_tt.group(1)} {m_tt.group(2)} {m_tt.group(3)} "
        tag = m_tt.group(4)
        msg = m_tt.group(5)

    if tag == "BellbirdPerf":
        ev = _parse_perf_payload(msg)
        if ev is None:
            return None
        body = " ".join(f"{k}={v}" for k, v in ev.raw_fields.items())
        return f"{prefix}BellbirdPerf: {body}"

    if tag == "BellbirdQnn":
        legacy = _parse_legacy_qnn_open(msg, epoch_ms=None, pid=None, tid=None, last_t_ms=None)
        if legacy is not None:
            parts = []
            if "htp_shared" in legacy.raw_fields:
                parts.append(f"htp_shared={legacy.raw_fields['htp_shared']}")
            if "rpc_lat_ok" in legacy.raw_fields:
                parts.append(f"rpc_lat={'1' if legacy.raw_fields['rpc_lat_ok'] == '1' else '0'}")
            if "vtcm_mb" in legacy.raw_fields:
                parts.append(f"vtcm_mb={legacy.raw_fields['vtcm_mb']}")
            if "share_ctx" in legacy.raw_fields:
                parts.append(f"share_ctx={legacy.raw_fields['share_ctx']}")
            sg = legacy.raw_fields.get("sg", "")
            tgt = legacy.raw_fields.get("target", "qnn:unknown")
            return f"{prefix}BellbirdQnn: opened {sg} on {tgt} ({', '.join(parts)})"
        code = _detect_shmem_8003_code(msg)
        if code:
            return f"{prefix}BellbirdQnn: QNN_ERROR code={code}"
        return None

    if tag == "BellbirdMusic":
        rel = _parse_legacy_npu_early_release(msg, epoch_ms=None, pid=None, tid=None, last_t_ms=None)
        if rel is not None:
            parts = ["npu_early_release"]
            if "role" in rel.raw_fields:
                parts.append(f"role={rel.raw_fields['role']}")
            if "elapsed_ms" in rel.raw_fields:
                parts.append(f"elapsed_ms={rel.raw_fields['elapsed_ms']}")
            return f"{prefix}BellbirdMusic: {' '.join(parts)}"
        code = _detect_shmem_8003_code(msg)
        if code:
            return f"{prefix}BellbirdMusic: QNN_ERROR code={code}"
        return None

    if tag == "AudioFlinger" and "UNDERRUN" in msg.upper():
        m_cnt = _COUNT_RE.search(msg)
        cnt = int(m_cnt.group(1)) if m_cnt else 1
        return f"{prefix}AudioFlinger: AUDIO_UNDERRUN count={cnt}"

    code = _detect_shmem_8003_code(msg)
    if code:
        return f"{prefix}{sanitize_comm(tag)}: QNN_ERROR code={code}"
    return None


def _parse_log_lines(
    lines: Sequence[str],
    *,
    default_source: str = "perf",
) -> Tuple[List[PerfEvent], List[LogAlert], List[Tuple[int, float]]]:
    events: List[PerfEvent] = []
    alerts: List[LogAlert] = []
    aux_tid_epoch: List[Tuple[int, float]] = []
    pid_epoch_to_mono: Dict[int, float] = {}
    last_t_ms_by_pid: Dict[int, float] = {}

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line or line.startswith("--------- beginning of"):
            continue

        epoch_ms: Optional[float] = None
        pid: Optional[int] = None
        tid: Optional[int] = None
        tag = ""
        msg = line

        m_ep = _LOGCAT_EPOCH_RE.match(line)
        if m_ep:
            ep_s = safe_float(m_ep.group(1))
            epoch_ms = ep_s * 1000.0 if ep_s is not None else None
            pid = safe_int(m_ep.group(2))
            tid = safe_int(m_ep.group(3))
            tag = m_ep.group(5)
            msg = m_ep.group(6)
        else:
            m_tt = _LOGCAT_THREADTIME_RE.match(line)
            if m_tt:
                pid = safe_int(m_tt.group(1))
                tid = safe_int(m_tt.group(2))
                tag = m_tt.group(4)
                msg = m_tt.group(5)
            else:
                m_cli = _CLI_PERF_RE.match(line)
                if m_cli:
                    tag = "BellbirdPerf"
                    msg = m_cli.group(1)
                elif line.startswith("ev="):
                    tag = "BellbirdPerf"
                    msg = line

        # High-signal alerts (ZERO raw logcat text stored).
        err_code = _detect_shmem_8003_code(msg)
        if err_code:
            alerts.append(
                LogAlert(
                    kind="shmem_8003",
                    message=f"code={err_code}",
                    code=err_code,
                    epoch_ms=epoch_ms,
                    pid=pid,
                    tid=tid,
                )
            )
        if tag == "AudioFlinger" and ("UNDERRUN" in msg.upper() or "AUDIO_UNDERRUN" in msg):
            m_cnt = _COUNT_RE.search(msg)
            cnt = int(m_cnt.group(1)) if m_cnt else 1
            alerts.append(
                LogAlert(
                    kind="audio_underrun",
                    message=f"code=AUDIO_UNDERRUN count={cnt}",
                    code="AUDIO_UNDERRUN",
                    count=max(1, cnt),
                    epoch_ms=epoch_ms,
                    pid=pid,
                    tid=tid,
                )
            )

        if tag == "BellbirdPerf":
            ev = _parse_perf_payload(
                msg, epoch_ms=epoch_ms, pid=pid, tid=tid, source=default_source
            )
            if ev is not None:
                events.append(ev)
                if ev.t_ms is not None and pid is not None:
                    last_t_ms_by_pid[pid] = ev.t_ms
                    if epoch_ms is not None:
                        pid_epoch_to_mono[pid] = epoch_ms - ev.t_ms
            continue

        if tag == "BellbirdQnn":
            last_t = last_t_ms_by_pid.get(pid) if pid is not None else None
            if epoch_ms is not None and pid is not None and pid in pid_epoch_to_mono:
                last_t = epoch_ms - pid_epoch_to_mono[pid]
            legacy = _parse_legacy_qnn_open(
                msg, epoch_ms=epoch_ms, pid=pid, tid=tid, last_t_ms=last_t
            )
            if legacy is not None:
                events.append(legacy)
            continue

        if tag == "BellbirdMusic":
            last_t = last_t_ms_by_pid.get(pid) if pid is not None else None
            if epoch_ms is not None and pid is not None and pid in pid_epoch_to_mono:
                last_t = epoch_ms - pid_epoch_to_mono[pid]
            rel = _parse_legacy_npu_early_release(
                msg, epoch_ms=epoch_ms, pid=pid, tid=tid, last_t_ms=last_t
            )
            if rel is not None:
                events.append(rel)
            continue

    return events, alerts, aux_tid_epoch


def parse_sys_samples(text: str) -> List[HwSample]:
    """Parse `sys_samples.log` handling Xiaomi 15 quirks and multi-vendor GPU/battery formats."""
    samples: List[HwSample] = []
    cur: Optional[HwSample] = None
    in_current_temps = False
    current_temps: Dict[str, float] = {}
    last_temps: Dict[str, float] = {}
    dumpsys_bat_temp_c: Optional[float] = None
    batprop_current: Optional[float] = None
    sysfs_current: Optional[float] = None

    def _flush() -> None:
        nonlocal cur, in_current_temps, current_temps, last_temps
        nonlocal dumpsys_bat_temp_c, batprop_current, sysfs_current
        if cur is None:
            return
        # Current: prefer batteryproperties Parcel (always uA), fallback to sysfs current_now.
        if batprop_current is not None:
            cur.current_raw = batprop_current
            cur.current_unit_hint = "uA"
        elif sysfs_current is not None:
            cur.current_raw = sysfs_current
            cur.current_unit_hint = None  # infer with physical sanity guard
        # Anchor duplicate thermalservice names to `Current temperatures:`, else LAST occurrence!
        temps = current_temps if current_temps else last_temps
        if "skin" in temps:
            cur.skin_c = temps["skin"]
        if "socd" in temps:
            cur.soc_c = temps["socd"]
        elif "soc" in temps:
            cur.soc_c = temps["soc"]
        # Battery temperature: prefer `dumpsys battery` temperature/10 over thermalservice.
        if dumpsys_bat_temp_c is not None:
            cur.bat_c = dumpsys_bat_temp_c
        elif "battery" in temps:
            cur.bat_c = temps["battery"]
        samples.append(cur)
        cur = None
        in_current_temps = False
        current_temps = {}
        last_temps = {}
        dumpsys_bat_temp_c = None
        batprop_current = None
        sysfs_current = None

    for raw in text.splitlines():
        line = raw.rstrip("\r\n")
        m_hdr = _SAMPLE_HDR_RE.match(line)
        if m_hdr:
            _flush()
            t_up = safe_float(m_hdr.group(1))
            if t_up is None:
                continue
            cur = HwSample(
                t_up_ms=t_up,
                t_epoch_ms=safe_float(m_hdr.group(2)) if m_hdr.group(2) else None,
            )
            continue
        if cur is None:
            continue

        if line.startswith("BATPROP "):
            val = unpack_batprop_parcel(line)
            if val is not None:
                batprop_current = float(val)
            continue
        if line.startswith("CURRENT_NOW="):
            fv = safe_float(line.split("=", 1)[1].strip())
            if fv is not None:
                sysfs_current = fv
            continue
        if line.startswith("VOLTAGE_NOW="):
            v_val = safe_float(line.split("=", 1)[1].strip())
            if v_val is not None and v_val > 0:
                cur.voltage_mv = v_val / 1000.0 if v_val > 10_000 else v_val
            continue
        if line.startswith("APP_PID="):
            pid_v = safe_int(line.split("=", 1)[1].strip())
            if pid_v is not None and pid_v > 0:
                cur.app_pid = pid_v
            continue
        if line.startswith("ADPF_HEADROOM="):
            hr = safe_float(line.split("=", 1)[1].strip())
            if hr is not None and hr >= 0.0:
                cur.therm_hr = hr
            continue
        if line.startswith("GPU_KGSL_BUSY="):
            raw_s = line.split("=", 1)[1].strip().replace("%", "")
            parts = raw_s.split()
            if len(parts) == 2:
                busy = safe_float(parts[0])
                total = safe_float(parts[1])
                if busy is not None and total is not None and total > 0:
                    cur.gpu_busy_pct = 100.0 * busy / total
            elif parts:
                pct = safe_float(parts[0])
                if pct is not None:
                    cur.gpu_busy_pct = pct
            continue
        if line.startswith("GPU_KGSL_CLK="):
            hz = safe_float(line.split("=", 1)[1].strip())
            if hz is not None and hz >= 0:
                cur.gpu_mhz = hz / 1_000_000.0 if hz > 10_000 else hz
            continue
        if line.startswith("GPU_MALI_UTIL="):
            raw_s = line.split("=", 1)[1].strip().replace("%", "")
            parts = raw_s.split()
            if parts:
                pct = safe_float(parts[0])
                if pct is not None:
                    cur.gpu_busy_pct = pct
            continue
        if line.startswith("GPU_MALI_FREQ=") or line.startswith("GPU_FREQ="):
            hz = safe_float(line.split("=", 1)[1].strip())
            if hz is not None and hz >= 0:
                cur.gpu_mhz = hz / 1_000_000.0 if hz > 10_000 else hz
            continue

        m_cpu = _CPUFREQ_RE.match(line)
        if m_cpu:
            khz = safe_int(m_cpu.group(2))
            if khz is not None and khz >= 0:
                cur.cpufreq_khz[m_cpu.group(1)] = khz
            continue

        if "Current temperatures:" in line:
            in_current_temps = True
            continue
        if "Cached temperatures:" in line:
            in_current_temps = False
            continue
        if "TemperatureThreshold{" in line or "CoolingDevice{" in line:
            continue

        m_ts = _THERMAL_STATUS_RE.search(line)
        if m_ts:
            st = safe_int(m_ts.group(1))
            if st is not None:
                cur.therm_os = st
            continue

        m_ttemp = _THERMAL_TEMP_RE.search(line)
        if m_ttemp:
            t_val = safe_float(m_ttemp.group(1))
            t_name = m_ttemp.group(3).strip().lower()
            if t_val is not None:
                last_temps[t_name] = t_val
                if in_current_temps:
                    current_temps[t_name] = t_val
            continue

        m_st = _BAT_STATUS_RE.match(line)
        if m_st:
            st = safe_int(m_st.group(1))
            if st is not None:
                cur.battery_status = st
                cur.charging = st in (2, 5)
            continue
        m_lv = _BAT_LEVEL_RE.match(line)
        if m_lv:
            lv = safe_int(m_lv.group(1))
            if lv is not None:
                cur.battery_level = lv
            continue
        m_v = _BAT_VOLTAGE_RE.match(line)
        if m_v:
            mv = safe_float(m_v.group(1))
            if mv is not None and mv > 0:
                cur.voltage_mv = mv
            continue
        m_bt = _BAT_TEMP_RE.match(line)
        if m_bt:
            bt = safe_float(m_bt.group(1))
            if bt is not None:
                dumpsys_bat_temp_c = bt / 10.0
            continue

        m_ps = _PS_BRACKET_RE.match(line)
        if m_ps:
            p_pid = safe_int(m_ps.group(1))
            p_tid = safe_int(m_ps.group(2))
            p_psr = safe_int(m_ps.group(3))
            p_cpu = safe_float(m_ps.group(4))
            if None not in (p_pid, p_tid, p_psr, p_cpu):
                cur.threads.append(
                    ThreadSample(
                        pid=int(p_pid),  # type: ignore[arg-type]
                        tid=int(p_tid),  # type: ignore[arg-type]
                        psr=int(p_psr),  # type: ignore[arg-type]
                        pcpu=float(p_cpu),  # type: ignore[arg-type]
                        comm=sanitize_comm(m_ps.group(5)),
                    )
                )
            continue
        m_psp = _PS_PLAIN_RE.match(line)
        if m_psp and m_psp.group(5) not in ("COMM", "NAME"):
            p_pid = safe_int(m_psp.group(1))
            p_tid = safe_int(m_psp.group(2))
            p_psr = safe_int(m_psp.group(3))
            p_cpu = safe_float(m_psp.group(4))
            if None not in (p_pid, p_tid, p_psr, p_cpu):
                cur.threads.append(
                    ThreadSample(
                        pid=int(p_pid),  # type: ignore[arg-type]
                        tid=int(p_tid),  # type: ignore[arg-type]
                        psr=int(p_psr),  # type: ignore[arg-type]
                        pcpu=float(p_cpu),  # type: ignore[arg-type]
                        comm=sanitize_comm(m_psp.group(5)),
                    )
                )

    _flush()
    return samples


def parse_diagnostics_v2_text(text: str, label: str = "diagnostics_v2.txt") -> ParsedRun:
    """Parse a pasted `## Bellbird diagnostics v2` report including `[PERF_TRACE]`."""
    section = "header"
    header_kv: Dict[str, Any] = {}
    self_check_kv: Dict[str, Any] = {}
    perf_trace_lines: List[str] = []
    exit_history: List[str] = []
    native_crash: List[str] = []
    inventory: List[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        # Match ANY `[...]` section header including `[1] PREVIEW DONE` so it cleanly exits `[SELF_CHECK]`.
        m_sec = _SECTION_HDR_RE.match(line)
        if m_sec:
            sec_name = m_sec.group(1).strip().upper()
            rest = line[m_sec.end():].strip()
            if not rest and sec_name == "PERF_TRACE":
                section = "perf_trace"
            elif not rest and sec_name == "SELF_CHECK":
                section = "self_check"
            elif not rest and sec_name == "EXIT_HISTORY":
                section = "exit_history"
            elif not rest and sec_name == "NATIVE_CRASH":
                section = "native_crash"
            elif not rest and sec_name == "INVENTORY":
                section = "inventory"
            else:
                section = "other"
            continue
        if section == "perf_trace":
            perf_trace_lines.append(line)
        elif section == "exit_history":
            exit_history.append(line)
        elif section == "native_crash":
            native_crash.append(line)
        elif section == "inventory":
            inventory.append(line)
        elif section == "self_check":
            for k, v in _parse_kv(line).items():
                self_check_kv[k] = _coerce_value(v)
        elif section == "header":
            for k, v in _parse_kv(line).items():
                header_kv[k] = _coerce_value(v)

    events, alerts, _ = _parse_log_lines(perf_trace_lines, default_source="diag_trace")
    samples: List[HwSample] = []
    for ev in events:
        if ev.ev == "hw_sample":
            sp = _hw_sample_from_event(ev)
            if sp is not None:
                samples.append(sp)

    # Fallback single HwSample from header battery_* if no hw_sample events exist.
    if not samples and any(
        k in header_kv and header_kv[k] != "unknown"
        for k in ("battery_ua", "battery_mv", "battery_c", "adpf_headroom")
    ):
        t0 = next((ev.t_ms for ev in events if ev.t_ms is not None), 0.0)
        b_ua = safe_float(header_kv.get("battery_ua"))
        b_mv = safe_float(header_kv.get("battery_mv"))
        b_c = safe_float(header_kv.get("battery_c"))
        b_chg = header_kv.get("battery_chg")
        hr = safe_float(header_kv.get("adpf_headroom"))
        samples.append(
            HwSample(
                t_up_ms=float(t0),
                current_raw=b_ua,
                current_unit_hint="uA" if b_ua is not None else None,
                voltage_mv=b_mv,
                bat_c=b_c,
                charging=True if b_chg in (True, 1, "1", "true") else (False if b_chg in (False, 0, "0", "false") else None),
                therm_hr=hr,
            )
        )

    device_meta = sanitize_metadata(
        {
            "soc": header_kv.get("soc", "unknown"),
            "soc_vendor": header_kv.get("soc_vendor", "unknown"),
            "soc_match": header_kv.get("soc_match", "unknown"),
            "model_family": header_kv.get("model_family", "unknown"),
            "active_backend": header_kv.get("active_backend", "unknown"),
            "active_accel": header_kv.get("active_accel", "unknown"),
            "active_vendor": header_kv.get("active_vendor", "unknown"),
            "fully_delegated": header_kv.get("fully_delegated", "unknown"),
            "adpf_headroom": safe_float(header_kv.get("adpf_headroom")),
            "thermal": header_kv.get("thermal", "unknown"),
            "htp_active": header_kv.get("htp_active", "unknown"),
            "batch4": header_kv.get("batch4", "unknown"),
            "cdsp_visible": header_kv.get("cdsp_visible", "unknown"),
            "apusys_visible": header_kv.get("apusys_visible", "unknown"),
            "mem_total_mb": safe_float(header_kv.get("mem_total_mb")),
            "mem_avail_mb": safe_float(header_kv.get("mem_avail_mb")),
            "battery_c": safe_float(header_kv.get("battery_c")),
            "battery_ua": safe_float(header_kv.get("battery_ua")),
            "battery_mv": safe_float(header_kv.get("battery_mv")),
            "battery_chg": header_kv.get("battery_chg"),
            "qnn_plugin": header_kv.get("qnn_plugin", "unknown"),
            "litert_plugin": header_kv.get("litert_plugin", "unknown"),
        }
    )

    clean_header_kv = {k: _sanitize_scalar(v) for k, v in header_kv.items()}
    clean_self_check_kv = {k: _sanitize_scalar(v) for k, v in self_check_kv.items()}

    return ParsedRun(
        input_mode="diagnostics_v2",
        input_label=label,
        device_meta=device_meta,
        events=events,
        samples=samples,
        alerts=alerts,
        diagnostics_v2={
            "header": clean_header_kv,
            "self_check": clean_self_check_kv,
            "verdict": clean_self_check_kv.get("verdict"),
            "first_pcm_ms": safe_float(self_check_kv.get("first_pcm_ms")),
            "total_ms": safe_float(self_check_kv.get("total_ms")),
            "audio_ms": safe_float(self_check_kv.get("audio_ms")),
            "rtf": safe_float(self_check_kv.get("rtf")),
            "underruns": safe_int(self_check_kv.get("underruns")),
            "exit_history": exit_history,
            "native_crash": native_crash,
            "inventory": inventory,
        },
    )


def _select_active_pid(
    events: Sequence[PerfEvent],
    samples: Sequence[HwSample],
    requested_pid: Optional[int],
) -> Tuple[Optional[int], List[int]]:
    pids = sorted({ev.pid for ev in events if ev.pid is not None})
    if requested_pid is not None:
        return requested_pid, pids
    sample_pids = [sp.app_pid for sp in samples if sp.app_pid is not None]
    if sample_pids:
        counts: Dict[int, int] = {}
        for p in sample_pids:
            counts[p] = counts.get(p, 0) + 1
        top_pid = max(counts.items(), key=lambda kv: kv[1])[0]
        if not pids or top_pid in pids:
            return top_pid, pids
    if len(pids) == 1:
        return pids[0], pids
    if pids:
        ev_counts: Dict[int, int] = {}
        for ev in events:
            if ev.pid is not None:
                ev_counts[ev.pid] = ev_counts.get(ev.pid, 0) + 1
        return max(ev_counts.items(), key=lambda kv: kv[1])[0], pids
    return None, pids


def parse_input(path: str, *, requested_pid: Optional[int] = None) -> ParsedRun:
    """Universal entry point: auto-detect ADB dir, `diagnostics v2` text, or raw log file."""
    label = os.path.basename(os.path.abspath(path))
    if os.path.isdir(path):
        meta: Dict[str, Any] = {}
        meta_path = os.path.join(path, "device_meta.json")
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8", errors="replace") as f:
                try:
                    raw_meta = json.load(f)
                    if isinstance(raw_meta, dict):
                        meta = sanitize_metadata(raw_meta)
                except json.JSONDecodeError:
                    meta = {}

        samples: List[HwSample] = []
        sys_mtime_ms: Optional[float] = None
        sys_path = os.path.join(path, "sys_samples.log")
        if os.path.isfile(sys_path):
            try:
                sys_mtime_ms = os.path.getmtime(sys_path) * 1000.0
            except OSError:
                sys_mtime_ms = None
            with open(sys_path, "r", encoding="utf-8", errors="replace") as f:
                samples = parse_sys_samples(f.read())

        log_path = os.path.join(path, "logcat.txt")
        if not os.path.isfile(log_path):
            candidates = sorted(
                fn for fn in os.listdir(path) if fn.endswith((".txt", ".log")) and fn != "sys_samples.log"
            )
            if candidates:
                log_path = os.path.join(path, candidates[0])

        events: List[PerfEvent] = []
        alerts: List[LogAlert] = []
        aux_tid_times: List[Tuple[int, float]] = []
        if os.path.isfile(log_path):
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                events, alerts, aux_tid_times = _parse_log_lines(f.readlines(), default_source="perf")

        active_pid, available_pids = _select_active_pid(events, samples, requested_pid)
        return ParsedRun(
            input_mode="adb_dir",
            input_label=label,
            device_meta=meta,
            events=events,
            samples=samples,
            alerts=alerts,
            aux_tid_times=aux_tid_times,
            active_pid=active_pid,
            available_pids=available_pids,
            sys_samples_mtime_ms=sys_mtime_ms,
        )

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    if _DIAG_V2_RE.search(text) or "[PERF_TRACE]" in text:
        return parse_diagnostics_v2_text(text, label=label)

    events, alerts, aux_tid_times = _parse_log_lines(text.splitlines(), default_source="perf")
    samples_inline = [
        sp for ev in events if ev.ev == "hw_sample" and (sp := _hw_sample_from_event(ev)) is not None
    ]
    active_pid, available_pids = _select_active_pid(events, samples_inline, requested_pid)
    return ParsedRun(
        input_mode="cli_log",
        input_label=label,
        device_meta={},
        events=events,
        samples=samples_inline,
        alerts=alerts,
        aux_tid_times=aux_tid_times,
        active_pid=active_pid,
        available_pids=available_pids,
    )
